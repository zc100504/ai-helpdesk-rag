"""
Drive → knowledge-base mirror (UAT OBS-6 / P5, 2026-11-22): "Perbarui
Referensi Sari" must leave Sari's knowledge equal to the Drive folder —
new documents downloaded, edited ones re-indexed, removed ones forgotten.

conftest.py replaces services.drive_service with a mock for the endpoint
tests, so the real module is loaded here under its own name. Drive and the
database are always faked: no network, no Supabase.
"""
import importlib.util
import os
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "drive_service_real",
    Path(__file__).resolve().parent.parent / "services" / "drive_service.py")
ds = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ds)

PDF = "application/pdf"
MD = "text/markdown"
# Drive-style ids (25+ chars)
KEEP = "1keepKeepKeepKeepKeepKeep01"
EDIT = "1editEditEditEditEditEdit02"
NEW = "1newNewNewNewNewNewNewNew003"
GONE = "1goneGoneGoneGoneGoneGone04"
GONE_NO_CACHE = "1lostLostLostLostLostLost05"


class FakeDb:
    """Knowledge base: source_file → chunk count."""

    def __init__(self, sources):
        self.sources = dict(sources)
        self.deleted = []

    def list_sources(self):
        return list(self.sources)

    def delete(self, source):
        self.deleted.append(source)
        return self.sources.pop(source, 0)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "DOWNLOAD_CACHE_DIR", tmp_path)
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    return tmp_path


@pytest.fixture
def drive(monkeypatch):
    """Fake Drive: set .files to what the folder lists; downloads write 'v2'."""
    class Drive:
        files = []
        downloads = []

    def download(file_id, file_name, mime_type, modified_at=None):
        path = ds.DOWNLOAD_CACHE_DIR / f"{file_id}{ds.SUPPORTED_MIME_TYPES[mime_type]}"
        if path.exists():
            return path, False
        Drive.downloads.append(file_id)
        path.write_text("v2")
        if modified_at:
            os.utime(path, (modified_at, modified_at))
        return path, True

    monkeypatch.setattr(ds, "list_folder_contents", lambda folder_id, name="": Drive.files)
    monkeypatch.setattr(ds, "download_file", download)
    return Drive


@pytest.fixture
def db(monkeypatch):
    fake = FakeDb({})
    monkeypatch.setattr(ds, "_list_sources", fake.list_sources)
    monkeypatch.setattr(ds, "_delete_source", fake.delete)
    return fake


def _cached(cache, name, mtime):
    path = cache / name
    path.write_text("v1")
    os.utime(path, (mtime, mtime))
    return path


def _item(file_id, mime=PDF, modified="2026-11-01T00:00:00.000Z"):
    return {"id": file_id, "name": f"{file_id}-name", "mimeType": mime, "modifiedTime": modified}


NOV_1 = ds._drive_timestamp({"modifiedTime": "2026-11-01T00:00:00.000Z"})
NOV_20 = "2026-11-20T00:00:00.000Z"


def test_new_documents_are_downloaded_and_unchanged_ones_stay_cached(cache, drive, db):
    _cached(cache, f"{KEEP}.pdf", NOV_1 + 3600)   # downloaded after its last edit
    db.sources = {f"{KEEP}.pdf": 4}
    drive.files = [_item(KEEP), _item(NEW, MD)]

    result = ds.sync_drive_documents()

    assert drive.downloads == [NEW]
    assert (result["downloaded"], result["cached"], result["updated"], result["removed"]) == (1, 1, 0, 0)
    assert db.deleted == []
    assert (cache / f"{KEEP}.pdf").read_text() == "v1"


def test_a_document_edited_on_drive_is_re_indexed(cache, drive, db):
    _cached(cache, f"{EDIT}.pdf", NOV_1)
    _cached(cache, f"{EDIT}.txt", NOV_1)           # its OCR text
    db.sources = {f"{EDIT}.pdf": 6}
    drive.files = [_item(EDIT, modified=NOV_20)]

    result = ds.sync_drive_documents()

    assert result["updated"] == 1
    assert db.deleted == [f"{EDIT}.pdf"]             # old chunks gone → ingest adds the new text
    assert (cache / f"{EDIT}.pdf").read_text() == "v2"
    assert not (cache / f"{EDIT}.txt").exists()      # stale OCR text not reused
    assert (cache / f"{EDIT}.pdf").stat().st_mtime == pytest.approx(ds._drive_timestamp({"modifiedTime": NOV_20}))


def test_documents_removed_from_drive_leave_the_knowledge_base(cache, drive, db):
    _cached(cache, f"{KEEP}.pdf", NOV_1 + 3600)
    _cached(cache, f"{GONE}.md", NOV_1)
    _cached(cache, f"{GONE}.txt", NOV_1)
    db.sources = {f"{KEEP}.pdf": 4, f"{GONE}.md": 2, f"{GONE_NO_CACHE}.pdf": 3,
                  "resolution_TICKET-021.md": 5, "Perdes_7_2025.pdf": 9,
                  # long all-lowercase real name — removed by mistake on the live
                  # site 2026-11-22 with the first id pattern
                  "tata-cara-pengaduan-penyalahgunaan-wewenang-pejabat-badan-publik.pdf": 3,
                  "english_faq_summary.txt": 2}
    drive.files = [_item(KEEP)]

    result = ds.sync_drive_documents()

    assert sorted(db.deleted) == sorted([f"{GONE}.md", f"{GONE_NO_CACHE}.pdf"])
    assert result["removed"] == 2
    assert not (cache / f"{GONE}.md").exists() and not (cache / f"{GONE}.txt").exists()
    # Not Drive documents → never touched by the mirror
    for kept in ("resolution_TICKET-021.md", "Perdes_7_2025.pdf", "english_faq_summary.txt",
                 "tata-cara-pengaduan-penyalahgunaan-wewenang-pejabat-badan-publik.pdf"):
        assert kept in db.sources
    assert f"{KEEP}.pdf" in db.sources


def test_an_empty_drive_listing_removes_nothing(cache, drive, db):
    _cached(cache, f"{KEEP}.pdf", NOV_1)
    db.sources = {f"{KEEP}.pdf": 4}
    drive.files = []

    result = ds.sync_drive_documents()

    assert result["removed"] == 0
    assert db.deleted == []
    assert (cache / f"{KEEP}.pdf").exists()


def test_a_drive_error_stops_the_sync_before_anything_is_removed(cache, db, monkeypatch):
    _cached(cache, f"{KEEP}.pdf", NOV_1)
    db.sources = {f"{KEEP}.pdf": 4}

    def broken(folder_id, name=""):
        raise RuntimeError("Drive API unavailable")

    monkeypatch.setattr(ds, "list_folder_contents", broken)

    with pytest.raises(RuntimeError):
        ds.sync_drive_documents()
    assert db.deleted == []
    assert (cache / f"{KEEP}.pdf").exists()


def test_one_failed_download_is_counted_and_the_rest_continues(cache, drive, db, monkeypatch):
    real = ds.download_file

    def flaky(file_id, *args, **kwargs):
        if file_id == EDIT:
            raise OSError("timeout")
        return real(file_id, *args, **kwargs)

    monkeypatch.setattr(ds, "download_file", flaky)
    drive.files = [_item(EDIT), _item(NEW)]

    result = ds.sync_drive_documents()

    assert (result["errors"], result["downloaded"]) == (1, 1)
