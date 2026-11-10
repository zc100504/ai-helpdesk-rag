"""
Resolution knowledge base.

When a PIC resolves a ticket, Laravel calls POST /resolve-sync. This turns
the ticket + resolution notes into an anonymised Markdown summary, uploads
it to Google Drive (Resolutions/{YYYY-MM}/) and ingests it into pgvector so
the chatbot can answer similar complaints straight away.

Drive upload needs the OAuth token from scripts/authorize_drive.py (the
service account is read-only and has no storage quota). Without it the
document is still saved locally and ingested — the chatbot learns either way.
"""

import re
import time
from datetime import datetime
from pathlib import Path

import requests

from services.rag_service import GEMINI_HEADERS, GEMINI_URL, invalidate_bm25_index
from services.db_service import delete_chunks_by_source
from services.ingest_service import ingest_single_markdown
from services import drive_service

RESOLUTIONS_FOLDER = 'Resolutions'
# Local copies when Drive upload isn't configured. Kept out of
# drive_service.DOWNLOAD_CACHE_DIR, which only mirrors Drive.
LOCAL_RESOLUTIONS_DIR = Path('data/resolutions')


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None


def _resolution_duration(created_at: str | None, resolved_at: str) -> str:
    """Human-readable time from report to resolution, e.g. '2 hari 4 jam'."""
    start, end = _parse_dt(created_at), _parse_dt(resolved_at)
    if not start or not end:
        return 'Tidak diketahui'
    # Laravel sends both in app time; drop any tz so they compare cleanly
    start, end = start.replace(tzinfo=None), end.replace(tzinfo=None)
    if end < start:
        return 'Tidak diketahui'
    hours = int((end - start).total_seconds() // 3600)
    days, hours = divmod(hours, 24)
    if days and hours:
        return f'{days} hari {hours} jam'
    if days:
        return f'{days} hari'
    return f'{hours} jam' if hours else 'Kurang dari 1 jam'


def _ticket_label(ticket_id) -> str:
    return f"TICKET-{str(ticket_id).zfill(3)}"


def _slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r'[^A-Za-z0-9]+', '-', text).strip('-')
    return slug[:max_len].rstrip('-') or 'Umum'


def generate_resolution_document(ticket_data: dict) -> str:
    """
    Generate a structured, anonymised resolution document from a resolved
    ticket. Returns Markdown ready for Drive upload / ingestion.

    ticket_data keys:
      ticket_id, subject, description, category, priority, pic,
      resolution_notes, resolved_at, created_at (optional), language
    """
    duration = _resolution_duration(ticket_data.get('created_at'),
                                    ticket_data['resolved_at'])
    notes = (ticket_data.get('resolution_notes') or '').strip() \
        or 'Tidak ada catatan'

    prompt = f"""Buat dokumen ringkasan resolusi untuk knowledge base helpdesk Desa Punggul.
Dokumen ini akan dipakai chatbot untuk menjawab pertanyaan warga lain, jadi
JANGAN cantumkan data pribadi: hapus nama orang, nomor telepon, email, dan
alamat rumah spesifik (nama banjar/dusun atau fasilitas umum boleh tetap).

Tiket yang diselesaikan:
Subjek: {ticket_data['subject']}
Deskripsi: {ticket_data['description']}
Kategori: {ticket_data['category']}
Prioritas: {ticket_data['priority']}
Diselesaikan oleh: {ticket_data['pic']}
Catatan resolusi: {notes}
Diselesaikan pada: {ticket_data['resolved_at']}
Waktu penyelesaian: {duration}

Buat dokumen dalam format berikut:
# Resolusi: {ticket_data['subject']}

## Masalah
[Ringkasan singkat masalah yang dilaporkan]

## Kategori
{ticket_data['category']} | Prioritas: {ticket_data['priority']}

## Solusi
[Langkah-langkah yang diambil untuk menyelesaikan masalah — hanya berdasarkan
catatan resolusi, jangan mengarang tindakan yang tidak disebutkan]

## Waktu Penyelesaian
{duration}

## Unit yang Menangani
{ticket_data['pic']}

## Tips untuk Warga
[Saran praktis jika warga menghadapi masalah serupa, termasuk cara melapor]

## Kata Kunci
[5-8 kata kunci relevan untuk pencarian, dipisahkan koma]

Tulis dalam Bahasa Indonesia yang jelas dan mudah dipahami warga desa.
Fokus pada informasi yang berguna untuk menjawab pertanyaan serupa di masa depan.
Balas HANYA dengan dokumen Markdown, tanpa pembuka atau penutup."""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1200},
    }

    for attempt in range(3):
        r = requests.post(GEMINI_URL, headers=GEMINI_HEADERS, json=payload, timeout=30)
        # 429 = rate-limited, 5xx = Gemini briefly overloaded (DO4): retry both.
        # Runs after the PIC's response, so longer waits are fine here.
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep((attempt + 1) * 10)
            continue
        r.raise_for_status()
        # All text parts, not only parts[0] (a reply can be split — DO6)
        parts = r.json()["candidates"][0]["content"].get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        # Strip ``` fences if the model wrapped the document anyway
        text = re.sub(r'^```(?:markdown|md)?\s*|\s*```$', '', text).strip()
        if not text:
            raise ValueError("Gemini returned an empty document")
        return text + "\n"

    raise RuntimeError("Gemini rate-limited after 3 retries")


def upload_resolution_to_drive(document_content: str, ticket_id: str,
                               category: str, resolved_at: str,
                               existing_file_id: str | None = None) -> dict:
    """
    Upload the document to Resolutions/{YYYY-MM}/ in the knowledge-base
    Drive folder. Returns {file_id, file_name, web_link}, or {} when Drive
    write access isn't configured.
    """
    if not drive_service.drive_write_enabled():
        print("[resolve-sync] Drive upload skipped — no OAuth token "
              f"({drive_service.OAUTH_TOKEN_FILE}); run "
              "scripts/authorize_drive.py")
        return {}

    resolved = _parse_dt(resolved_at) or datetime.now()
    file_name = (f"{_ticket_label(ticket_id)}_{_slug(category)}_"
                 f"{resolved:%Y-%m-%d}.md")

    root_id = drive_service.ROOT_FOLDER_ID
    resolutions_id = drive_service.find_or_create_folder(
        RESOLUTIONS_FOLDER, root_id)
    month_id = drive_service.find_or_create_folder(
        f"{resolved:%Y-%m}", resolutions_id)

    result = drive_service.upload_markdown(
        document_content, file_name, month_id, existing_file_id)
    print(f"[resolve-sync] Uploaded {result['file_name']} "
          f"({result['file_id']})")
    return result


def ingest_resolution(document_content: str, ticket_id: str,
                      drive_file_id: str | None) -> int:
    """
    Ingest the document into pgvector now, replacing any earlier version
    for this ticket.

    With a Drive file the knowledge-base file name is {file_id}.md and the
    text is written into the Drive download cache — exactly what
    /sync-drive would produce — so the next sync sees it as already
    indexed instead of adding a duplicate.
    """
    local_name = f"resolution_{_ticket_label(ticket_id)}.md"

    if drive_file_id:
        path = drive_service.DOWNLOAD_CACHE_DIR / f"{drive_file_id}.md"
        stale = [path.name, local_name]   # incl. a pre-Drive local version
    else:
        path = LOCAL_RESOLUTIONS_DIR / local_name
        stale = [local_name]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document_content, encoding='utf-8')

    for source in stale:
        removed = delete_chunks_by_source(source)
        if removed:
            print(f"[resolve-sync] Replaced {removed} old chunks of {source}")

    stored, _ = ingest_single_markdown(path)
    invalidate_bm25_index()
    return stored


def process_resolution(ticket_data: dict, auto_sync: bool = True,
                       existing_file_id: str | None = None) -> dict:
    """Generate → upload → ingest. Upload/ingest failures are non-fatal."""
    document = generate_resolution_document(ticket_data)

    upload, drive_error = {}, None
    try:
        upload = upload_resolution_to_drive(
            document, ticket_data['ticket_id'], ticket_data['category'],
            ticket_data['resolved_at'], existing_file_id)
    except Exception as e:
        drive_error = str(e)
        print(f"[resolve-sync] Drive upload failed: {e}")

    # Without a Drive file nothing would ever ingest it, so always sync then.
    synced, chunks, sync_error = False, 0, None
    if auto_sync or not upload.get('file_id'):
        try:
            chunks = ingest_resolution(document, ticket_data['ticket_id'],
                                       upload.get('file_id'))
            synced = chunks > 0
        except Exception as e:
            sync_error = str(e)
            print(f"[resolve-sync] Knowledge-base ingest failed: {e}")

    return {
        "status":      "success",
        "file_id":     upload.get('file_id'),
        "file_name":   upload.get('file_name'),
        "web_link":    upload.get('web_link'),
        "drive":       ("uploaded" if upload.get('file_id')
                        else "error" if drive_error else "not_configured"),
        "drive_error": drive_error,
        "synced":      synced,
        "chunks":      chunks,
        "sync_error":  sync_error,
    }
