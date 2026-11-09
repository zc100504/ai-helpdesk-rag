"""
Shared fixtures for the FastAPI tests.

main.py imports the real ml_service and retrain_service, because their logic is
under test. The modules that talk to Gemini, Supabase pgvector and Google Drive
are replaced before main.py is imported: those endpoints aren't tested here, and
the tests must never reach a real service. No model is ever loaded (ml_service
loads lazily) and no retrain ever runs.
"""
import sys
from unittest.mock import MagicMock

import pytest

for external in ("rag_service", "ingest_service", "drive_service"):
    sys.modules[f"services.{external}"] = MagicMock(name=f"services.{external}")

import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from services import retrain_service  # noqa: E402


class FakeThread:
    """Stands in for threading.Thread in main.py: records it, never runs it."""
    created = []

    def __init__(self, target=None, args=(), daemon=None):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.started = False
        FakeThread.created.append(self)

    def start(self):
        self.started = True


def _no_real_database(*args, **kwargs):
    raise AssertionError("test tried to reach the real database")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """
    Every test starts with no retrain jobs and no way to start a real retrain.
    Only main.threading is replaced: TestClient needs the real threading module.
    """
    main._retrain_jobs.clear()
    FakeThread.created = []
    monkeypatch.setattr(main, "threading", MagicMock(Thread=FakeThread))
    monkeypatch.setattr(retrain_service, "export_real_tickets", _no_real_database)
    monkeypatch.setattr(retrain_service, "count_labelled_tickets", _no_real_database)
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://test:test@localhost/none")
    yield


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def threads():
    """Threads /retrain tried to start during this test."""
    return FakeThread
