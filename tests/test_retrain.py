"""POST /retrain, its job polling and status endpoints, and the pipeline's guards."""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

import main
from services import retrain_service


def tickets(count: int) -> pd.DataFrame:
    return pd.DataFrame({"text": ["Jalan rusak"] * count})


def job_from(response) -> str:
    return response.json()["job_id"]


@pytest.fixture
def no_retrain_running(monkeypatch):
    monkeypatch.setattr(retrain_service, "is_running", lambda: False)


@pytest.fixture
def lock():
    """The real retrain lock, always left released."""
    yield retrain_service._retrain_lock
    if retrain_service._retrain_lock.locked():
        retrain_service._retrain_lock.release()


@pytest.fixture
def pipeline(monkeypatch):
    """Fakes every expensive pipeline step; records the order they ran in."""
    calls = []

    def step(name, result=None):
        def run(*args, **kwargs):
            calls.append(name if not args else (name, args[0]))
            return result
        return run

    monkeypatch.setattr(retrain_service, "export_real_tickets", lambda url: tickets(50))
    monkeypatch.setattr(retrain_service.ml_service, "reset_models", step("reset_models"))
    monkeypatch.setattr(retrain_service, "build_datasets", lambda df, target: {"target": target})
    monkeypatch.setattr(retrain_service, "finetune_model", step("finetune", "challenger"))
    monkeypatch.setattr(retrain_service, "evaluate_champion", step("evaluate", "champion"))
    monkeypatch.setattr(retrain_service, "champion_challenger",
                        lambda target, challenger, champion: {"promoted": True, "target": target})
    monkeypatch.setattr(retrain_service, "_append_log", step("append_log"))
    return calls


# ── POST /retrain ───────────────────────────────────────

def test_starts_a_background_job_and_returns_immediately(client, threads, no_retrain_running):
    response = client.post("/retrain")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "started"
    assert len(body["job_id"]) == 8

    assert len(threads.created) == 1
    thread = threads.created[0]
    assert thread.started
    assert thread.daemon is True
    assert thread.target is main._run_retrain_background
    assert thread.args == (body["job_id"],)


def test_new_job_is_registered_as_started(client, no_retrain_running):
    job_id = job_from(client.post("/retrain"))

    job = main._retrain_jobs[job_id]
    assert job["job_id"] == job_id
    assert job["status"] == "started"
    assert "started_at" in job
    assert "completed_at" not in job


def test_each_request_gets_its_own_job(client, no_retrain_running):
    first = job_from(client.post("/retrain"))
    second = job_from(client.post("/retrain"))

    assert first != second


@pytest.mark.parametrize("db_url", ["", None], ids=["empty", "not set"])
def test_refuses_without_a_database_url(client, threads, monkeypatch, db_url):
    if db_url is None:
        monkeypatch.delenv("SUPABASE_DB_URL")
    else:
        monkeypatch.setenv("SUPABASE_DB_URL", db_url)

    body = client.post("/retrain").json()

    assert body["status"] == "error"
    assert "SUPABASE_DB_URL" in body["error"]
    assert threads.created == []
    assert main._retrain_jobs == {}


def test_refuses_while_another_retrain_is_running(client, threads, lock):
    lock.acquire()

    body = client.post("/retrain").json()

    assert body["status"] == "already_running"
    assert threads.created == []
    assert main._retrain_jobs == {}


def test_get_is_not_allowed(client):
    assert client.get("/retrain").status_code == 405


# ── GET /retrain/job/{job_id} ───────────────────────────

def test_unknown_job_is_reported_as_not_found(client):
    response = client.get("/retrain/job/nope1234")

    assert response.status_code == 200
    assert response.json() == {"status": "not_found", "job_id": "nope1234"}


def test_polling_a_job_returns_its_current_state(client, no_retrain_running):
    job_id = job_from(client.post("/retrain"))

    body = client.get(f"/retrain/job/{job_id}").json()

    assert body["job_id"] == job_id
    assert body["status"] == "started"


# ── Background job (run inline, what the thread would do) ───

def test_background_job_passes_the_database_url_and_records_the_result(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://example/db")
    result = {"status": "complete", "real_tickets_used": 60}
    run = MagicMock(return_value=result)
    monkeypatch.setattr(retrain_service, "run_retraining", run)
    main._retrain_jobs["job1"] = {"job_id": "job1", "status": "started"}

    main._run_retrain_background("job1")

    assert run.call_args.args == ("postgresql://example/db",)
    job = main._retrain_jobs["job1"]
    assert job["status"] == "complete"
    assert job["result"] == result
    assert "completed_at" in job


def test_background_job_shows_progress_while_it_runs(monkeypatch):
    seen = []

    def fake_run(db_url, progress):
        progress("exporting")
        seen.append(main._retrain_jobs["job1"]["status"])
        progress("training_category")
        seen.append(main._retrain_jobs["job1"]["status"])
        return {"status": "complete"}

    monkeypatch.setattr(retrain_service, "run_retraining", fake_run)
    main._retrain_jobs["job1"] = {"job_id": "job1", "status": "started"}

    main._run_retrain_background("job1")

    assert seen == ["exporting", "training_category"]


@pytest.mark.parametrize("status", ["skipped", "error", "already_running"])
def test_background_job_finishes_with_the_pipelines_status(monkeypatch, status):
    monkeypatch.setattr(retrain_service, "run_retraining",
                        lambda db_url, progress: {"status": status})
    main._retrain_jobs["job1"] = {"job_id": "job1", "status": "started"}

    main._run_retrain_background("job1")

    assert main._retrain_jobs["job1"]["status"] == status
    assert "completed_at" in main._retrain_jobs["job1"]


def test_result_without_a_status_counts_as_an_error(monkeypatch):
    monkeypatch.setattr(retrain_service, "run_retraining", lambda db_url, progress: {})
    main._retrain_jobs["job1"] = {"job_id": "job1", "status": "started"}

    main._run_retrain_background("job1")

    assert main._retrain_jobs["job1"]["status"] == "error"


def test_finished_job_can_be_polled(client, monkeypatch, no_retrain_running):
    monkeypatch.setattr(retrain_service, "run_retraining",
                        lambda db_url, progress: {"status": "skipped", "reason": "Only 3"})
    job_id = job_from(client.post("/retrain"))
    main._run_retrain_background(job_id)

    body = client.get(f"/retrain/job/{job_id}").json()

    assert body["status"] == "skipped"
    assert body["result"]["reason"] == "Only 3"


# ── retrain_service.run_retraining (the real pipeline's guards) ──

def test_too_few_tickets_skips_training(monkeypatch, pipeline):
    monkeypatch.setattr(retrain_service, "export_real_tickets", lambda url: tickets(49))

    result = retrain_service.run_retraining("db")

    assert result["status"] == "skipped"
    assert result["real_tickets"] == 49
    assert "49" in result["reason"]
    assert pipeline == []


def test_exactly_the_minimum_number_of_tickets_trains(pipeline):
    result = retrain_service.run_retraining("db")

    assert result["status"] == "complete"
    assert result["real_tickets_used"] == retrain_service.MIN_REAL_TICKETS == 50


def test_trains_category_then_priority_and_reports_each_stage(pipeline):
    stages = []

    result = retrain_service.run_retraining("db", progress=stages.append)

    assert stages == [
        "exporting",
        "training_category", "evaluating_category",
        "training_priority", "evaluating_priority",
    ]
    assert result["category"] == {"promoted": True, "target": "category"}
    assert result["priority"] == {"promoted": True, "target": "priority"}


def test_serving_models_are_unloaded_before_and_after_training(pipeline):
    retrain_service.run_retraining("db")

    assert pipeline[0] == "reset_models"
    assert pipeline.count("reset_models") == 2
    last_training_step = max(i for i, call in enumerate(pipeline) if call != "reset_models"
                             and call[0] in ("finetune", "evaluate"))
    assert pipeline.index("reset_models", 1) > last_training_step


def test_only_a_completed_run_is_written_to_the_history(monkeypatch, pipeline):
    retrain_service.run_retraining("db")
    assert any(call == "append_log" or call[0] == "append_log" for call in pipeline)

    pipeline.clear()
    monkeypatch.setattr(retrain_service, "export_real_tickets", lambda url: tickets(1))
    retrain_service.run_retraining("db")
    assert pipeline == []


def test_a_failure_is_returned_as_an_error_status(monkeypatch, pipeline):
    def broken(url):
        raise ConnectionError("database unreachable")

    monkeypatch.setattr(retrain_service, "export_real_tickets", broken)

    result = retrain_service.run_retraining("db")

    assert result == {"status": "error", "error": "database unreachable"}


@pytest.mark.parametrize("outcome", ["complete", "skipped", "error"])
def test_the_lock_is_released_however_the_run_ends(monkeypatch, pipeline, outcome):
    if outcome == "skipped":
        monkeypatch.setattr(retrain_service, "export_real_tickets", lambda url: tickets(1))
    elif outcome == "error":
        monkeypatch.setattr(retrain_service, "export_real_tickets",
                            MagicMock(side_effect=ConnectionError("down")))

    result = retrain_service.run_retraining("db")

    assert result["status"] == outcome
    assert not retrain_service.is_running()


def test_second_run_does_not_start_or_steal_the_lock(pipeline, lock):
    lock.acquire()

    result = retrain_service.run_retraining("db")

    assert result == {"status": "already_running"}
    assert pipeline == []
    assert retrain_service.is_running()


def test_is_running_follows_the_lock(lock):
    assert not retrain_service.is_running()
    lock.acquire()
    assert retrain_service.is_running()


# ── GET /retrain/status ─────────────────────────────────

@pytest.fixture
def champions(monkeypatch):
    def read(json_path):
        return {
            "run_name": f"run_{json_path.stem}",
            "model_path": Path("models") / f"{json_path.stem}.pt",
            "test_f1": 0.783249,
        }

    monkeypatch.setattr(main, "read_champion", read)
    monkeypatch.setattr(retrain_service, "get_history", lambda: [{"status": "complete"}])
    monkeypatch.setattr(retrain_service, "count_labelled_tickets", lambda url: {"total": 12})


def test_status_reports_champions_and_labelled_tickets(client, champions):
    body = client.get("/retrain/status").json()

    assert body["status"] == "ready"
    assert set(body["current_champions"]) == {"category", "priority"}
    category = body["current_champions"]["category"]
    assert category["f1"] == 0.7832
    assert category["file"].endswith(".pt")
    assert category["trained_at"] == "initial"
    assert body["labelled_tickets"] == {"total": 12}
    assert body["min_tickets_required"] == 50
    assert body["retrain_history"] == [{"status": "complete"}]


def test_status_shows_running_during_a_retrain(client, champions, lock):
    lock.acquire()

    assert client.get("/retrain/status").json()["status"] == "running"


def test_status_lists_only_the_three_latest_jobs(client, champions):
    for number in range(5):
        main._retrain_jobs[f"job{number}"] = {"job_id": f"job{number}", "status": "complete"}

    recent = client.get("/retrain/status").json()["recent_jobs"]

    assert [job["job_id"] for job in recent] == ["job2", "job3", "job4"]


def test_status_survives_a_database_failure(client, champions, monkeypatch):
    monkeypatch.setattr(retrain_service, "count_labelled_tickets",
                        MagicMock(side_effect=ConnectionError("database unreachable")))

    body = client.get("/retrain/status").json()

    assert body["status"] == "ready"
    assert body["labelled_tickets"] == {"error": "database unreachable"}


def test_status_reports_a_missing_champion_file_as_an_error(client, monkeypatch):
    monkeypatch.setattr(main, "read_champion", MagicMock(side_effect=FileNotFoundError("no champion")))

    body = client.get("/retrain/status").json()

    assert body["status"] == "error"
    assert "no champion" in body["error"]
