"""POST /predict: request validation, response contract, ML failure handling."""
from unittest.mock import MagicMock

import numpy as np
import pytest

import main
from services import ml_service

PREDICTION = {
    "predicted_category": "Infrastruktur dan Inovasi Desa",
    "predicted_priority": "tinggi",
    "predicted_pic": "Kasi Pelayanan",
    "confidence_category": 0.9123,
    "confidence_priority": 0.8123,
    "confidence_pic": 0.7123,
}

PREDICTION_FIELDS = set(PREDICTION)

# What Laravel's TicketController reads from the response without a null check
LARAVEL_READS = {
    "predicted_category",
    "predicted_priority",
    "predicted_pic",
    "confidence_category",
    "confidence_priority",
}


@pytest.fixture
def model(monkeypatch):
    """Replaces the whole ML prediction."""
    fake = MagicMock(return_value=dict(PREDICTION))
    monkeypatch.setattr(main, "ml_predict", fake)
    return fake


# ── Success ─────────────────────────────────────────────

def test_returns_success_with_the_prediction(client, model):
    response = client.post("/predict", json={"text": "Jalan rusak", "ticket_id": 7})

    assert response.status_code == 200
    assert response.json() == {"status": "success", **PREDICTION}


def test_passes_the_ticket_text_to_the_model(client, model):
    client.post("/predict", json={"text": "Lampu jalan mati di banjar", "ticket_id": 7})

    model.assert_called_once_with("Lampu jalan mati di banjar")


def test_ticket_id_is_optional(client, model):
    response = client.post("/predict", json={"text": "Jalan rusak"})

    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_response_has_everything_laravel_reads(client, model):
    body = client.post("/predict", json={"text": "Jalan rusak", "ticket_id": 1}).json()

    assert LARAVEL_READS <= body.keys()


# ── Request validation ──────────────────────────────────

@pytest.mark.parametrize("payload", [
    pytest.param({}, id="empty body"),
    pytest.param({"ticket_id": 1}, id="no text"),
    pytest.param({"text": None}, id="null text"),
    pytest.param({"text": ["a", "b"]}, id="text is a list"),
    pytest.param({"text": "ok", "ticket_id": "abc"}, id="ticket_id not a number"),
])
def test_invalid_requests_are_rejected_before_the_model_runs(client, model, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    model.assert_not_called()


def test_get_is_not_allowed(client, model):
    assert client.get("/predict").status_code == 405


# ── ML failure ──────────────────────────────────────────

@pytest.mark.parametrize("error", [
    pytest.param(FileNotFoundError("models/champion_finetune.json"), id="model file missing"),
    pytest.param(RuntimeError("CUDA out of memory"), id="out of GPU memory"),
])
def test_model_failure_returns_an_error_body_not_a_500(client, monkeypatch, error):
    monkeypatch.setattr(main, "ml_predict", MagicMock(side_effect=error))

    response = client.post("/predict", json={"text": "Jalan rusak", "ticket_id": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "error"
    assert str(error) in body["error"]


def test_error_body_keeps_the_same_fields_all_null(client, monkeypatch):
    # Laravel indexes these keys directly, so they must exist even on failure
    monkeypatch.setattr(main, "ml_predict", MagicMock(side_effect=RuntimeError("boom")))

    body = client.post("/predict", json={"text": "Jalan rusak"}).json()

    assert {field: body[field] for field in PREDICTION_FIELDS} == dict.fromkeys(PREDICTION_FIELDS)


# ── Through the real ml_service.predict, models faked ───

@pytest.fixture
def loaded_models(monkeypatch):
    """Everything ml_service.predict needs, without loading real models."""
    category_model, priority_model = object(), object()
    results = {
        category_model: ("Infrastruktur dan Inovasi Desa", 0.912345),
        priority_model: ("darurat", 0.654321),
    }
    pic_clf = MagicMock()
    pic_clf.predict.return_value = np.array(["Kasi Pemerintahan"])
    pic_clf.predict_proba.return_value = np.array([[0.1, 0.777777, 0.122223]])

    monkeypatch.setattr(ml_service, "load_category_model", lambda: (category_model, "category_le"))
    monkeypatch.setattr(ml_service, "load_priority_model", lambda: (priority_model, "priority_le"))
    monkeypatch.setattr(ml_service, "load_pic_model", lambda: {"pic_clf": pic_clf})
    monkeypatch.setattr(ml_service, "get_text_embedding", lambda text: np.zeros((1, 4)))
    monkeypatch.setattr(ml_service, "predict_with_finetuned",
                        lambda text, model, encoder: results[model])
    return pic_clf


def test_each_model_fills_its_own_field_and_confidences_are_rounded(client, loaded_models):
    response = client.post("/predict", json={"text": "Kebakaran di banjar", "ticket_id": 3})

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "predicted_category": "Infrastruktur dan Inovasi Desa",
        "predicted_priority": "darurat",
        "predicted_pic": "Kasi Pemerintahan",
        "confidence_category": 0.9123,
        "confidence_priority": 0.6543,
        "confidence_pic": 0.7778,
    }


def test_numpy_values_from_the_pic_model_are_json_safe(client, loaded_models):
    # A numpy string/float in the result would crash FastAPI's JSON encoder
    body = client.post("/predict", json={"text": "Kebakaran"}).json()

    assert isinstance(body["predicted_pic"], str)
    assert isinstance(body["confidence_pic"], float)


def test_a_model_that_fails_to_load_becomes_an_error_body(client, loaded_models, monkeypatch):
    def missing():
        raise FileNotFoundError("Model not found: models/champion.pt")

    monkeypatch.setattr(ml_service, "load_category_model", missing)

    body = client.post("/predict", json={"text": "Kebakaran"}).json()

    assert body["status"] == "error"
    assert "Model not found" in body["error"]
    assert body["predicted_category"] is None
