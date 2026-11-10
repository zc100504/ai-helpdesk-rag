"""
services/resolution_service.py — what /resolve-sync does when a PIC resolves
a ticket: Gemini writes an anonymised resolution document, it is uploaded to
Drive (when configured) and ingested so Sari can answer similar complaints.
Gemini, Drive, pgvector and the ingest step are replaced per test; files are
written to pytest's temporary folder only.
"""
import pytest

from services import resolution_service as rs

TICKET = {
    "ticket_id": "7",
    "subject": "Lampu jalan mati",
    "description": "Lampu jalan di Banjar Punggul mati, hubungi Wayan 0812345.",
    "category": "Infrastruktur dan Inovasi Desa",
    "priority": "sedang",
    "pic": "Kasi Pelayanan",
    "resolution_notes": "Lampu sudah diganti petugas.",
    "resolved_at": "2026-11-09 10:30:00",
    "created_at": "2026-11-07 08:00:00",
    "language": "id",
}


class FakeResponse:
    def __init__(self, status_code=200, text=""):
        self.status_code = status_code
        self.text = text

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": self.text}]}}]}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Gemini, Drive, pgvector and ingest replaced; records what happened."""
    w = {"prompts": [], "replies": ["# Resolusi: Lampu jalan mati\n\n## Solusi\nLampu diganti."],
         "drive": False, "deleted": [], "ingested": [], "uploads": [], "folders": []}

    def post(url, json=None, timeout=None, headers=None):
        w["prompts"].append(json["contents"][0]["parts"][0]["text"])
        reply = w["replies"].pop(0)
        return reply if isinstance(reply, FakeResponse) else FakeResponse(text=reply)

    drive = rs.drive_service
    monkeypatch.setattr(rs.requests, "post", post)
    monkeypatch.setattr(rs.time, "sleep", lambda s: None)
    monkeypatch.setattr(rs, "LOCAL_RESOLUTIONS_DIR", tmp_path / "resolutions")
    monkeypatch.setattr(drive, "DOWNLOAD_CACHE_DIR", tmp_path / "drive-cache", raising=False)
    monkeypatch.setattr(drive, "ROOT_FOLDER_ID", "root", raising=False)
    monkeypatch.setattr(drive, "drive_write_enabled", lambda: w["drive"], raising=False)
    monkeypatch.setattr(drive, "find_or_create_folder",
                        lambda name, parent: w["folders"].append((name, parent)) or f"id-{name}", raising=False)
    monkeypatch.setattr(drive, "upload_markdown",
                        lambda content, name, folder, existing: w["uploads"].append((name, folder, existing))
                        or {"file_id": "drv-1", "file_name": name, "web_link": "https://drive/x"}, raising=False)
    monkeypatch.setattr(rs, "delete_chunks_by_source", lambda source: w["deleted"].append(source) or 0)
    monkeypatch.setattr(rs, "ingest_single_markdown", lambda path: w["ingested"].append(path) or (4, None))
    monkeypatch.setattr(rs, "invalidate_bm25_index", lambda: w.setdefault("invalidated", True))
    return w


# ── Small helpers ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("created,resolved,expected", [
    ("2026-11-07 08:00:00", "2026-11-09 12:00:00", "2 hari 4 jam"),
    ("2026-11-07 08:00:00", "2026-11-09 08:00:00", "2 hari"),
    ("2026-11-09 08:00:00", "2026-11-09 13:59:00", "5 jam"),
    ("2026-11-09 08:00:00", "2026-11-09 08:40:00", "Kurang dari 1 jam"),
    ("2026-11-09T08:00:00Z", "2026-11-09T10:00:00+00:00", "2 jam"),
    ("2026-11-09 08:00:00", "2026-11-08 08:00:00", "Tidak diketahui"),   # resolved before created
    ("", "2026-11-09 08:00:00", "Tidak diketahui"),
    ("bukan tanggal", "2026-11-09 08:00:00", "Tidak diketahui"),
])
def test_resolution_duration(created, resolved, expected):
    assert rs._resolution_duration(created, resolved) == expected


def test_ticket_label_and_slug():
    assert rs._ticket_label(7) == "TICKET-007"
    assert rs._ticket_label("1234") == "TICKET-1234"
    assert rs._slug("Infrastruktur dan Inovasi Desa") == "Infrastruktur-dan-Inovasi-Desa"
    assert rs._slug("!!!") == "Umum"
    assert len(rs._slug("a" * 100)) == 40


# ── Document generation ────────────────────────────────────────────────────

def test_prompt_asks_for_anonymisation_and_carries_the_ticket(world):
    rs.generate_resolution_document(TICKET)

    prompt = world["prompts"][0]
    assert "JANGAN cantumkan data pribadi" in prompt
    assert "Lampu sudah diganti petugas." in prompt
    assert "2 hari 2 jam" in prompt          # time from report to resolution
    assert "Kasi Pelayanan" in prompt


def test_missing_notes_are_marked_instead_of_left_empty(world):
    rs.generate_resolution_document({**TICKET, "resolution_notes": "  "})

    assert "Catatan resolusi: Tidak ada catatan" in world["prompts"][0]


def test_markdown_fences_are_removed(world):
    world["replies"] = ["```markdown\n# Resolusi: Lampu\n```"]

    assert rs.generate_resolution_document(TICKET) == "# Resolusi: Lampu\n"


def test_empty_document_is_an_error(world):
    world["replies"] = ["```\n```"]

    with pytest.raises(ValueError):
        rs.generate_resolution_document(TICKET)


def test_rate_limited_three_times_is_an_error(world):
    world["replies"] = [FakeResponse(429)] * 3

    with pytest.raises(RuntimeError):
        rs.generate_resolution_document(TICKET)


def test_a_brief_gemini_overload_is_retried(world):
    """DO4: a 503 from Gemini used to fail the resolution document at once."""
    world["replies"] = [FakeResponse(503), "# Resolusi: Lampu jalan mati\n\nLampu diganti."]

    assert rs.generate_resolution_document(TICKET).startswith("# Resolusi: Lampu jalan mati")
    assert len(world["prompts"]) == 2


# ── Whole flow (process_resolution) ────────────────────────────────────────

def test_without_drive_the_document_is_saved_locally_and_still_learned(world, tmp_path):
    r = rs.process_resolution(TICKET)

    assert r["drive"] == "not_configured"
    assert r["file_id"] is None
    assert r["synced"] is True and r["chunks"] == 4
    saved = tmp_path / "resolutions" / "resolution_TICKET-007.md"
    assert saved.read_text(encoding="utf-8").startswith("# Resolusi: Lampu jalan mati")
    assert world["ingested"] == [saved]
    assert world["deleted"] == ["resolution_TICKET-007.md"]   # replaces an older version
    assert world["uploads"] == []


def test_with_drive_it_uploads_to_the_month_folder_and_ingests_the_drive_copy(world, tmp_path):
    world["drive"] = True

    r = rs.process_resolution(TICKET, existing_file_id="old-file")

    assert r["drive"] == "uploaded"
    assert r["file_id"] == "drv-1"
    assert world["folders"] == [("Resolutions", "root"), ("2026-11", "id-Resolutions")]
    name, folder, existing = world["uploads"][0]
    assert name == "TICKET-007_Infrastruktur-dan-Inovasi-Desa_2026-11-09.md"
    assert (folder, existing) == ("id-2026-11", "old-file")
    assert world["ingested"] == [tmp_path / "drive-cache" / "drv-1.md"]
    # Both the Drive copy and any pre-Drive local copy are replaced
    assert world["deleted"] == ["drv-1.md", "resolution_TICKET-007.md"]


def test_drive_failure_is_reported_but_the_chatbot_still_learns(world, monkeypatch):
    world["drive"] = True

    def broken_upload(*a):
        raise RuntimeError("quota exceeded")
    monkeypatch.setattr(rs.drive_service, "upload_markdown", broken_upload, raising=False)

    r = rs.process_resolution(TICKET)

    assert r["status"] == "success"
    assert r["drive"] == "error" and r["drive_error"] == "quota exceeded"
    assert r["synced"] is True


def test_ingest_failure_is_reported_not_raised(world, monkeypatch):
    def broken_ingest(path):
        raise RuntimeError("database down")
    monkeypatch.setattr(rs, "ingest_single_markdown", broken_ingest)

    r = rs.process_resolution(TICKET)

    assert r["status"] == "success"
    assert r["synced"] is False
    assert r["sync_error"] == "database down"


def test_auto_sync_off_skips_ingest_only_when_drive_has_the_file(world):
    world["drive"] = True
    assert rs.process_resolution(TICKET, auto_sync=False)["synced"] is False
    assert world["ingested"] == []

    world["drive"] = False
    world["replies"].append("# Resolusi\nIsi")
    assert rs.process_resolution(TICKET, auto_sync=False)["synced"] is True   # nothing else would ingest it
