"""
Google Drive integration service.
Downloads documents from Drive for RAG ingestion.
Replaces local data/kb_documents/ folder.
"""

import os
import io
import re
import time
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials as UserCredentials

load_dotenv()

SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
SERVICE_ACCOUNT_FILE = os.getenv(
    'GOOGLE_SERVICE_ACCOUNT_JSON',
    'service-account.json'
)
ROOT_FOLDER_ID = os.getenv('GOOGLE_DRIVE_FOLDER_ID')
ARCHIVE_FOLDER_NAME = '_Arsip'
DOWNLOAD_CACHE_DIR = Path('data/drive_cache')

# Supported document types
SUPPORTED_MIME_TYPES = {
    'application/pdf': '.pdf',
    'application/vnd.openxmlformats-officedocument'
    '.wordprocessingml.document': '.docx',
    'application/msword': '.doc',
    # Resolution summaries (services/resolution_service.py). Not .txt —
    # the OCR cache writes {file_id}.txt files into the same cache dir.
    'text/markdown': '.md',
}

# ── Write access (resolution uploads) ─────────────────────────────────────────
# The service account above is read-only, and service accounts have no
# storage quota, so they cannot create files in a personal "My Drive"
# folder at all. Uploads therefore run as the folder owner's Google
# account via an OAuth token created once by scripts/authorize_drive.py.
WRITE_SCOPES = ['https://www.googleapis.com/auth/drive']
# Lives beside scripts/authorize_drive.py (which creates it); anchored to the
# repo root so it resolves regardless of the working directory.
OAUTH_TOKEN_FILE = os.getenv(
    'GOOGLE_DRIVE_OAUTH_TOKEN',
    str(Path(__file__).resolve().parent.parent / 'scripts' / 'drive-token.json'))
FOLDER_MIME = 'application/vnd.google-apps.folder'

_service = None
_write_service = None


def get_drive_service():
    """Get authenticated Google Drive service (singleton)."""
    global _service
    if _service is None:
        credentials = service_account.Credentials.from_service_account_file(
            SERVICE_ACCOUNT_FILE,
            scopes=SCOPES
        )
        _service = build('drive', 'v3',
                         credentials=credentials,
                         cache_discovery=False)
        print(f"Google Drive service authenticated")
    return _service


def list_folder_contents(folder_id: str,
                         folder_name: str = "") -> list:
    """
    Recursively list all supported documents
    in a folder, excluding _Arsip folder.
    Returns list of dicts with file metadata.
    """
    service = get_drive_service()
    files = []

    # Skip archive folder
    if ARCHIVE_FOLDER_NAME in folder_name:
        print(f"  Skipping archive folder: {folder_name}")
        return []

    query = (
        f"'{folder_id}' in parents "
        f"and trashed = false"
    )

    page_token = None
    while True:
        response = service.files().list(
            q=query,
            spaces='drive',
            fields='nextPageToken, files('
                   'id, name, mimeType, '
                   'modifiedTime, size)',
            pageToken=page_token,
            pageSize=100
        ).execute()

        for item in response.get('files', []):
            if item['mimeType'] == \
               'application/vnd.google-apps.folder':
                # Recurse into subfolder
                subfolder_files = list_folder_contents(
                    item['id'],
                    item['name']
                )
                files.extend(subfolder_files)
            elif item['mimeType'] in SUPPORTED_MIME_TYPES:
                item['folder_name'] = folder_name
                files.append(item)
            else:
                # Skip unsupported types (README docs etc)
                pass

        page_token = response.get('nextPageToken')
        if not page_token:
            break

    return files


def _drive_timestamp(item: dict) -> float | None:
    """Drive's modifiedTime ('2026-11-22T08:00:00.000Z') as a Unix timestamp."""
    value = item.get('modifiedTime')
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except ValueError:
        return None


def download_file(file_id: str,
                  file_name: str,
                  mime_type: str,
                  modified_at: float | None = None) -> tuple[Path, bool]:
    """
    Download a file from Drive to the local cache as {file_id}{ext}.
    Returns (path, downloaded) — downloaded=False on a cache hit.
    The cache file's mtime is set to Drive's modifiedTime, so the next sync
    can tell whether the document was edited on Drive since.
    """
    service = get_drive_service()
    DOWNLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    extension = SUPPORTED_MIME_TYPES.get(mime_type, '.pdf')
    local_path = DOWNLOAD_CACHE_DIR / f"{file_id}{extension}"

    if local_path.exists():
        print(f"  [CACHE HIT] {file_name}")
        return local_path, False

    print(f"  [DOWNLOAD] {file_name}")
    request = service.files().get_media(fileId=file_id)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)

    done = False
    while not done:
        status, done = downloader.next_chunk()

    buffer.seek(0)
    local_path.write_bytes(buffer.read())
    if modified_at:
        os.utime(local_path, (modified_at, modified_at))
    print(f"  [SAVED] {local_path.name} "
          f"({local_path.stat().st_size:,} bytes)")
    return local_path, True


# ── Keeping the knowledge base equal to Drive (UAT OBS-6 / rag P5) ───────────
# Knowledge-base chunks of a Drive document carry its cache file name
# ({file_id}.pdf / .md / …) as source_file. A Drive file id is 25–60
# letters, digits, "-" or "_" and mixes digits with capitals
# ("1MeMgpdJOIWTjEsQt9DYMOn5gczvX8yg0"). Other sources — local
# resolution_TICKET-021.md, the hand-made english_faq_summary.txt, old
# manual uploads under their real name — never match and are never pruned.
# (A long all-lowercase name like "tata-cara-pengaduan-…-publik.pdf" DID
# match the first version of this pattern on 2026-11-22: harmless that
# time, the same document is on Drive under its id, but not by design.)
_DRIVE_SOURCE = re.compile(r'^(?=[^.]*\d)(?=[^.]*[A-Z])[A-Za-z0-9_-]{25,60}\.(pdf|docx|doc|md)$')
_CACHE_SUFFIXES = sorted(set(SUPPORTED_MIME_TYPES.values())) + ['.txt']  # .txt = OCR cache


def _delete_source(source_file: str) -> int:
    from services.db_service import delete_chunks_by_source
    return delete_chunks_by_source(source_file)


def _list_sources() -> list[str]:
    from services.db_service import list_sources
    return list_sources()


def _forget_cached(file_id: str) -> None:
    """Remove every cached copy of one Drive file (document + OCR text)."""
    for suffix in _CACHE_SUFFIXES:
        path = DOWNLOAD_CACHE_DIR / f"{file_id}{suffix}"
        if path.exists():
            path.unlink()


def _prune_removed(drive_ids: set[str]) -> int:
    """
    Forget documents that are no longer in the Drive folder (deleted,
    trashed or moved to _Arsip): their knowledge-base chunks and cache
    files. Returns how many documents were removed.
    """
    removed = set()

    for source in _list_sources():
        if _DRIVE_SOURCE.match(source) and Path(source).stem not in drive_ids:
            chunks = _delete_source(source)
            print(f"  [REMOVED] {source} — no longer on Drive ({chunks} chunks)")
            removed.add(Path(source).stem)

    if DOWNLOAD_CACHE_DIR.exists():
        for path in DOWNLOAD_CACHE_DIR.iterdir():
            if path.suffix in _CACHE_SUFFIXES and path.stem not in drive_ids:
                path.unlink()
                removed.add(path.stem)

    return len(removed)


def sync_drive_documents() -> dict:
    """
    Make the local cache — and so the knowledge base — equal to the Drive
    folder: download new documents, re-download documents edited on Drive
    (their old chunks are deleted so ingest_documents() indexes the new
    text), and forget documents no longer on Drive.
    Returns a summary of what changed.
    """
    print(f"\nSyncing from Google Drive...")
    print(f"Root folder: {ROOT_FOLDER_ID}")

    # Raises on a Drive API error → the job fails and nothing is removed
    files = list_folder_contents(
        ROOT_FOLDER_ID,
        "root"
    )
    print(f"Found {len(files)} supported documents")

    downloaded = updated = cached = errors = 0

    for file in files:
        try:
            extension = SUPPORTED_MIME_TYPES.get(file['mimeType'], '.pdf')
            cached_path = DOWNLOAD_CACHE_DIR / f"{file['id']}{extension}"
            modified_at = _drive_timestamp(file)

            # Edited on Drive since we downloaded it → index it again
            edited = (cached_path.exists() and modified_at is not None
                      and modified_at > cached_path.stat().st_mtime + 1)
            if edited:
                chunks = _delete_source(cached_path.name)
                _forget_cached(file['id'])
                print(f"  [CHANGED] {file['name']} — re-indexing ({chunks} old chunks)")

            _, was_downloaded = download_file(
                file['id'],
                file['name'],
                file['mimeType'],
                modified_at,
            )
            if edited:
                updated += 1
            elif was_downloaded:
                downloaded += 1
            else:
                cached += 1
        except Exception as e:
            print(f"  [ERROR] {file['name']}: {e}")
            errors += 1
        time.sleep(0.1)  # Rate limit

    # An empty listing is far more likely a wrong folder id or lost access
    # than an empty knowledge base — never wipe everything because of it
    if files:
        removed = _prune_removed({f['id'] for f in files})
    else:
        removed = 0
        print("  [SKIP] Drive folder looks empty — nothing removed")

    return {
        'total_files': len(files),
        'downloaded': downloaded,
        'updated': updated,
        'removed': removed,
        'cached': cached,
        'errors': errors,
        'cache_dir': str(DOWNLOAD_CACHE_DIR),
    }


def get_local_document_paths() -> list[Path]:
    """
    Get paths of all downloaded documents
    in the cache directory.
    Used by ingest_service.py to find files.
    """
    if not DOWNLOAD_CACHE_DIR.exists():
        return []

    paths = []
    for ext in ['.pdf', '.docx', '.doc', '.md']:
        paths.extend(DOWNLOAD_CACHE_DIR.glob(f'*{ext}'))
    return sorted(paths)



def drive_write_enabled() -> bool:
    """True once scripts/authorize_drive.py has created the OAuth token."""
    return Path(OAUTH_TOKEN_FILE).exists()


def get_drive_write_service():
    """Drive service authenticated as the folder owner (singleton)."""
    global _write_service
    if _write_service is None:
        credentials = UserCredentials.from_authorized_user_file(
            OAUTH_TOKEN_FILE, WRITE_SCOPES)
        _write_service = build('drive', 'v3',
                               credentials=credentials,
                               cache_discovery=False)
    return _write_service


def _escape_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def find_or_create_folder(name: str, parent_id: str) -> str:
    """Return the id of folder `name` under `parent_id`, creating it if needed."""
    service = get_drive_write_service()
    found = service.files().list(
        q=(f"'{parent_id}' in parents and name = '{_escape_q(name)}' "
           f"and mimeType = '{FOLDER_MIME}' and trashed = false"),
        fields='files(id)',
        pageSize=1,
    ).execute().get('files', [])
    if found:
        return found[0]['id']

    folder = service.files().create(
        body={'name': name, 'mimeType': FOLDER_MIME,
              'parents': [parent_id]},
        fields='id',
    ).execute()
    print(f"  [DRIVE] Created folder {name}")
    return folder['id']


def upload_markdown(content: str, file_name: str, folder_id: str,
                    existing_file_id: str | None = None) -> dict:
    """
    Upload `content` as a .md file into `folder_id`. If `existing_file_id`
    is given (ticket re-resolved) that file is overwritten in place, so the
    Drive link and the knowledge-base file name stay the same.
    Returns {file_id, file_name, web_link}.
    """
    service = get_drive_write_service()
    media = MediaIoBaseUpload(io.BytesIO(content.encode('utf-8')),
                              mimetype='text/markdown', resumable=False)
    fields = 'id, name, webViewLink'

    result = None
    if existing_file_id:
        try:
            result = service.files().update(
                fileId=existing_file_id,
                body={'name': file_name},
                media_body=media,
                fields=fields,
            ).execute()
        except Exception as e:
            # Deleted/trashed on Drive → fall through and create a new one
            print(f"  [DRIVE] Update of {existing_file_id} failed ({e}) "
                  f"— creating a new file")
            media = MediaIoBaseUpload(
                io.BytesIO(content.encode('utf-8')),
                mimetype='text/markdown', resumable=False)

    if result is None:
        result = service.files().create(
            body={'name': file_name, 'parents': [folder_id],
                  'mimeType': 'text/markdown'},
            media_body=media,
            fields=fields,
        ).execute()

    return {
        'file_id':   result['id'],
        'file_name': result['name'],
        'web_link':  result.get('webViewLink'),
    }


if __name__ == "__main__":
    result = sync_drive_documents()
    print(f"\nSync complete: {result}")
    paths = get_local_document_paths()
    print(f"Local cache has {len(paths)} files")
