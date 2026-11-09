"""
Endpoint wiring for the routes Laravel calls besides /predict and /retrain:
/query (Sari), /summarise, /ai-reply, /resolve-sync, /ingest, /sync-drive,
/predict/health and /. The services behind them are replaced per test (their
own logic is tested in test_rag_service.py and test_resolution_service.py),
so these check request validation, what is passed through, and the response
shape Laravel relies on when a service works or fails.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import main
from services import db_service

ANSWER = {
    "answer": "Kantor desa buka Senin–Jumat pukul 08.00–15.00.",
    "confidence": 0.82,
    "suggest_ticket": False,
    "clarification": None,
    "attempt": 1,
    "sources": ["jam-layanan.pdf"],
}

RESOLUTION = {
    "ticket_id": "12",
    "subject": "Lampu jalan mati",
    "description": "Lampu jalan di Banjar Punggul mati.",
    "category": "Infrastruktur dan Inovasi Desa",
    "priority": "sedang",
    "pic": "Kasi Pelayanan",
    "resolution_notes": "Lampu sudah diganti.",
    "resolved_at": "2026-11-09 10:00:00",
    "created_at": "2026-11-07 08:00:00",
    "language": "id",
    "auto_sync": True,
    "existing_file_id": None,
}


@pytest.fixture(autouse=True)
def no_sync_jobs():
    main._sync_jobs.clear()
    yield
    main._sync_jobs.clear()


# ── / ──────────────────────────────────────────────────────────────────────

def test_root_reports_the_service_is_up(client):
    assert client.get("/").json() == {"status": "ok", "service": "AI Helpdesk RAG"}


# ── /query (Sari) ──────────────────────────────────────────────────────────

def test_query_passes_message_session_attempt_and_history(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "query_knowledge_base", lambda *a: calls.append(a) or ANSWER)
    history = [{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "Halo juga"}]

    r = client.post("/query", json={
        "message": "Jam berapa kantor buka?", "session_id": "abc", "attempt": 2,
        "conversation_history": history,
    })

    assert r.status_code == 200
    assert r.json() == ANSWER
    assert calls == [("Jam berapa kantor buka?", "abc", 2, history)]


def test_query_defaults_match_what_laravel_may_leave_out(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "query_knowledge_base", lambda *a: calls.append(a) or ANSWER)

    client.post("/query", json={"message": "Halo"})

    assert calls == [("Halo", "", 1, [])]


@pytest.mark.parametrize("body", [{}, {"message": None}, {"message": "x", "attempt": "dua"}],
                         ids=["no message", "null message", "attempt not a number"])
def test_query_rejects_invalid_requests(client, monkeypatch, body):
    service = MagicMock()
    monkeypatch.setattr(main, "query_knowledge_base", service)

    assert client.post("/query", json=body).status_code == 422
    service.assert_not_called()


def test_query_response_has_every_field_laravel_reads(client, monkeypatch):
    monkeypatch.setattr(main, "query_knowledge_base", lambda *a: ANSWER)

    body = client.post("/query", json={"message": "Halo"}).json()

    # ChatController::send reads these keys
    assert {"answer", "confidence", "suggest_ticket", "clarification", "sources"} <= body.keys()


# ── /summarise ─────────────────────────────────────────────────────────────

def test_summarise_returns_summary_and_subject(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "summarise_conversation",
                        lambda msgs, lang: calls.append((msgs, lang))
                        or {"summary": "Warga melaporkan lampu mati.", "subject": "Lampu jalan mati"})

    r = client.post("/summarise", json={
        "messages": [{"role": "user", "content": "Lampu mati"}, {"role": "assistant", "content": "Baik"}],
        "language": "id",
    })

    assert r.json() == {"status": "success", "summary": "Warga melaporkan lampu mati.", "subject": "Lampu jalan mati"}
    assert calls == [([{"role": "user", "content": "Lampu mati"}, {"role": "assistant", "content": "Baik"}], "id")]


def test_summarise_failure_is_an_error_body_not_a_500(client, monkeypatch):
    def boom(*a):
        raise RuntimeError("Gemini rate-limited after 3 retries")
    monkeypatch.setattr(main, "summarise_conversation", boom)

    r = client.post("/summarise", json={"messages": [{"role": "user", "content": "Lampu mati"}]})

    # TicketController::create falls back to the raw transcript on this
    assert r.status_code == 200
    assert r.json() == {"status": "error", "summary": None, "subject": None,
                        "error": "Gemini rate-limited after 3 retries"}


@pytest.mark.parametrize("body", [{}, {"messages": "teks"}, {"messages": [{"role": "user"}]}],
                         ids=["no messages", "not a list", "message without content"])
def test_summarise_rejects_invalid_requests(client, monkeypatch, body):
    service = MagicMock()
    monkeypatch.setattr(main, "summarise_conversation", service)

    assert client.post("/summarise", json=body).status_code == 422
    service.assert_not_called()


# ── /ai-reply ──────────────────────────────────────────────────────────────

AI_REPLY_BODY = {"ticket_description": "Lampu mati 3 hari!", "category": "Infrastruktur", "priority": "tinggi"}


def test_ai_reply_passes_the_ticket_and_defaults(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "generate_ai_reply", lambda *a: calls.append(a) or {"reply_id": "Mohon maaf."})

    r = client.post("/ai-reply", json=AI_REPLY_BODY)

    assert r.json() == {"reply_id": "Mohon maaf."}
    assert calls == [("Lampu mati 3 hari!", "Infrastruktur", "tinggi", "", "id")]


@pytest.mark.parametrize("sent,expected", [("en", "en"), ("id", "id"), ("fr", "id"), ("EN", "id")])
def test_ai_reply_language_is_only_ever_en_or_id(client, monkeypatch, sent, expected):
    calls = []
    monkeypatch.setattr(main, "generate_ai_reply", lambda *a: calls.append(a) or {})

    client.post("/ai-reply", json={**AI_REPLY_BODY, "language": sent, "resolution_note": "Sudah diganti"})

    assert calls[0][3:] == ("Sudah diganti", expected)


def test_ai_reply_failure_is_a_500_with_the_error(client, monkeypatch):
    def boom(*a):
        raise ValueError("Gemini returned no reply_id")
    monkeypatch.setattr(main, "generate_ai_reply", boom)

    r = client.post("/ai-reply", json=AI_REPLY_BODY)

    # PicTicketController::generateReply turns any non-2xx into "AI unavailable"
    assert r.status_code == 500
    assert r.json() == {"error": "Gemini returned no reply_id"}


def test_ai_reply_needs_description_category_and_priority(client, monkeypatch):
    service = MagicMock()
    monkeypatch.setattr(main, "generate_ai_reply", service)

    for missing in ("ticket_description", "category", "priority"):
        body = {k: v for k, v in AI_REPLY_BODY.items() if k != missing}
        assert client.post("/ai-reply", json=body).status_code == 422
    service.assert_not_called()


# ── /resolve-sync ──────────────────────────────────────────────────────────

@pytest.fixture
def resolution_service(monkeypatch):
    """The module /resolve-sync imports lazily, replaced for these tests."""
    fake = SimpleNamespace(calls=[])

    def process_resolution(ticket_data, auto_sync=True, existing_file_id=None):
        fake.calls.append((ticket_data, auto_sync, existing_file_id))
        return {"status": "success", "drive": "uploaded", "file_id": "f1", "synced": True}

    fake.process_resolution = process_resolution
    monkeypatch.setitem(sys.modules, "services.resolution_service", fake)
    return fake


def test_resolve_sync_hands_the_ticket_to_the_resolution_service(client, resolution_service):
    r = client.post("/resolve-sync", json={**RESOLUTION, "auto_sync": False, "existing_file_id": "old-file"})

    assert r.json()["drive"] == "uploaded"
    ticket_data, auto_sync, existing = resolution_service.calls[0]
    assert auto_sync is False
    assert existing == "old-file"
    # Options are passed separately, not mixed into the document data
    assert "auto_sync" not in ticket_data and "existing_file_id" not in ticket_data
    assert ticket_data["resolution_notes"] == "Lampu sudah diganti."


def test_resolve_sync_failure_is_a_500_with_the_error(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Gemini rate-limited after 3 retries")
    monkeypatch.setitem(sys.modules, "services.resolution_service", SimpleNamespace(process_resolution=boom))

    r = client.post("/resolve-sync", json=RESOLUTION)

    assert r.status_code == 500
    assert r.json() == {"error": "Gemini rate-limited after 3 retries"}


def test_resolve_sync_rejects_a_ticket_without_notes(client, resolution_service):
    body = {k: v for k, v in RESOLUTION.items() if k != "resolution_notes"}

    assert client.post("/resolve-sync", json=body).status_code == 422
    assert resolution_service.calls == []


# ── /ingest ────────────────────────────────────────────────────────────────

def test_ingest_rebuilds_the_keyword_index_afterwards(client, monkeypatch):
    order = []
    monkeypatch.setattr(main, "ingest_documents", lambda: order.append("ingest") or {"stored": 7})
    monkeypatch.setattr(main, "invalidate_bm25_index", lambda: order.append("invalidate"))

    assert client.post("/ingest").json() == {"stored": 7}
    assert order == ["ingest", "invalidate"]


# ── /sync-drive ────────────────────────────────────────────────────────────

def test_sync_drive_starts_a_background_job(client, threads):
    r = client.post("/sync-drive").json()

    assert r["status"] == "started"
    assert main._sync_jobs[r["job_id"]]["status"] == "started"
    assert len(threads.created) == 1 and threads.created[0].started
    assert threads.created[0].args == (r["job_id"],)


def test_sync_job_runs_sync_then_ingest_and_completes(client, threads, monkeypatch):
    order = []
    monkeypatch.setattr(main, "sync_drive_documents", lambda: order.append("sync") or {"downloaded": 2})
    monkeypatch.setattr(main, "ingest_documents", lambda: order.append("ingest") or {"stored": 5})
    monkeypatch.setattr(main, "invalidate_bm25_index", lambda: order.append("invalidate"))
    job_id = client.post("/sync-drive").json()["job_id"]

    threads.created[0].target(*threads.created[0].args)

    job = client.get(f"/sync-drive/job/{job_id}").json()
    assert order == ["sync", "ingest", "invalidate"]
    assert job["status"] == "complete"
    assert job["drive_sync"] == {"downloaded": 2}
    assert job["ingestion"] == {"stored": 5}
    assert "completed_at" in job


def test_sync_job_failure_is_recorded_on_the_job(client, threads, monkeypatch):
    def boom():
        raise RuntimeError("Drive quota exceeded")
    monkeypatch.setattr(main, "sync_drive_documents", boom)
    job_id = client.post("/sync-drive").json()["job_id"]

    threads.created[0].target(*threads.created[0].args)

    job = client.get(f"/sync-drive/job/{job_id}").json()
    assert job["status"] == "error"
    assert job["error"] == "Drive quota exceeded"


def test_unknown_sync_job_is_reported_as_not_found(client):
    assert client.get("/sync-drive/job/nope").json() == {"status": "not_found", "job_id": "nope"}


def test_sync_status_counts_files_chunks_and_active_jobs(client, threads, monkeypatch):
    monkeypatch.setattr(sys.modules["services.drive_service"], "get_local_document_paths",
                        lambda: ["a.pdf", "b.docx"], raising=False)
    monkeypatch.setattr(db_service, "count_chunks", lambda: 42)
    client.post("/sync-drive")

    body = client.get("/sync-drive/status").json()

    assert body["local_cached_files"] == 2
    assert body["indexed_chunks"] == 42
    assert body["active_sync_jobs"] == 1
    assert len(body["recent_jobs"]) == 1


# ── /predict/health ────────────────────────────────────────────────────────

def _model_info(tmp_path: Path, missing: str | None = None) -> dict:
    info = {"device": "cpu"}
    for name in ("category", "priority", "pic"):
        path = tmp_path / f"{name}.bin"
        if name != missing:
            path.write_text("model")
        info[f"{name}_path"] = path
        info[f"{name}_f1"] = 0.8
    return info


def test_health_is_ok_when_all_three_model_files_exist(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_model_info", lambda: _model_info(tmp_path))

    body = client.get("/predict/health").json()

    assert body["status"] == "ok"
    assert body["device"] == "cpu"
    assert {m["file"] for m in body["models"].values()} == {"category.bin", "priority.bin", "pic.bin"}


def test_health_reports_a_missing_model_file(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_model_info", lambda: _model_info(tmp_path, missing="priority"))

    body = client.get("/predict/health").json()

    assert body["status"] == "error"
    assert body["models"]["priority"]["exists"] is False
    assert body["models"]["category"]["exists"] is True


def test_models_are_warmed_up_in_the_background_when_enabled(monkeypatch, threads):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("PRELOAD_MODELS", "1")

    with TestClient(main.app):   # runs the start-up (lifespan)
        pass

    assert len(threads.created) == 1
    assert threads.created[0].target is main._warm_up_models
    assert threads.created[0].started and threads.created[0].daemon


def test_no_warm_up_unless_enabled(monkeypatch, threads):
    from fastapi.testclient import TestClient
    monkeypatch.delenv("PRELOAD_MODELS", raising=False)

    with TestClient(main.app):
        pass

    assert threads.created == []


def test_warm_up_runs_one_prediction_and_never_raises(monkeypatch):
    texts = []
    monkeypatch.setattr(main, "ml_predict", lambda text: texts.append(text) or {})
    main._warm_up_models()
    assert len(texts) == 1

    def boom(text):
        raise FileNotFoundError("model missing")
    monkeypatch.setattr(main, "ml_predict", boom)
    main._warm_up_models()   # must not raise


def test_health_never_crashes(client, monkeypatch):
    def boom():
        raise OSError("models folder missing")
    monkeypatch.setattr(main, "get_model_info", boom)

    assert client.get("/predict/health").json() == {"status": "error", "error": "models folder missing"}
