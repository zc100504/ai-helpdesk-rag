"""
Lazy model loading in services/ml_service.py is thread-safe: the start-up
warm-up (main._warm_up_models) and the first /predict request can ask for the
same model at the same time, and each model must still load only once.
The real load functions are replaced with slow fakes — no model file is read.
"""
import threading
import time

import pytest

from services import ml_service


@pytest.fixture(autouse=True)
def fresh_singletons(monkeypatch):
    for name in ("_tokenizer", "_pic_bundle", "_frozen_bert", "_category_model",
                 "_category_le", "_priority_model", "_priority_le"):
        monkeypatch.setattr(ml_service, name, None)


def _race(loader, n=4):
    """Call loader from n threads at once; return what each got."""
    results, start = [], threading.Barrier(n)

    def run():
        start.wait()
        results.append(loader())

    workers = [threading.Thread(target=run) for _ in range(n)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(timeout=10)
    return results


def slow(value, calls):
    def load(*args, **kwargs):
        calls.append(1)
        time.sleep(0.2)   # wide window for a second thread to slip in
        return value
    return load


def test_pic_model_loads_once_under_concurrent_requests(monkeypatch, tmp_path):
    calls, bundle = [], {"pic_clf": object()}
    model_file = tmp_path / "triage_model.joblib"
    model_file.write_text("x")
    monkeypatch.setattr(ml_service, "PIC_MODEL_PATH", model_file)
    monkeypatch.setattr(ml_service.joblib, "load", slow(bundle, calls))

    results = _race(ml_service.load_pic_model)

    assert len(calls) == 1
    assert all(r is bundle for r in results)


def test_frozen_bert_loads_once_under_concurrent_requests(monkeypatch):
    calls = []

    class FakeBert:
        def to(self, device): return self
        def eval(self): return self

    bert = FakeBert()
    monkeypatch.setattr(ml_service.AutoModel, "from_pretrained", slow(bert, calls))

    results = _race(ml_service.get_frozen_bert)

    assert len(calls) == 1
    assert all(r is bert for r in results)


def test_tokenizer_loads_once_under_concurrent_requests(monkeypatch):
    calls, tok = [], object()
    monkeypatch.setattr(ml_service.AutoTokenizer, "from_pretrained", slow(tok, calls))

    results = _race(ml_service.get_tokenizer)

    assert len(calls) == 1
    assert all(r is tok for r in results)


def test_category_model_loads_once_under_concurrent_requests(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ml_service, "read_champion", lambda p: {"model_path": tmp_path / "m.pt"})
    monkeypatch.setattr(ml_service, "_load_finetuned", slow(("model", "le"), calls))

    results = _race(ml_service.load_category_model)

    assert len(calls) == 1
    assert all(r == ("model", "le") for r in results)
