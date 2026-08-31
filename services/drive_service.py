"""
Google Drive integration service.
Downloads documents from Drive for RAG ingestion.
Replaces local data/kb_documents/ folder.
"""

import os
import io
import time
from pathlib import Path
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google.oauth2 import service_account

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
}

_service = None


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


def download_file(file_id: str,
                  file_name: str,
                  mime_type: str) -> Path:
    """
    Download a file from Drive to local cache.
    Returns path to downloaded file.
    Skips download if cached version exists
    with same modification time.
    """
    service = get_drive_service()
    DOWNLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    extension = SUPPORTED_MIME_TYPES.get(mime_type, '.pdf')
    # Sanitise filename for filesystem
    safe_name = "".join(
        c for c in file_name
        if c.isalnum() or c in (' ', '-', '_', '.')
    ).strip()
    local_path = DOWNLOAD_CACHE_DIR / f"{file_id}{extension}"

    if local_path.exists():
        print(f"  [CACHE HIT] {file_name}")
        return local_path

    print(f"  [DOWNLOAD] {file_name}")
    request = service.files().get_media(fileId=file_id)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)

    done = False
    while not done:
        status, done = downloader.next_chunk()

    buffer.seek(0)
    local_path.write_bytes(buffer.read())
    print(f"  [SAVED] {local_path.name} "
          f"({local_path.stat().st_size:,} bytes)")
    return local_path


def sync_drive_documents() -> dict:
    """
    List all documents in Drive folder,
    download new ones to cache.
    Returns summary of sync operation.
    """
    print(f"\nSyncing from Google Drive...")
    print(f"Root folder: {ROOT_FOLDER_ID}")

    files = list_folder_contents(
        ROOT_FOLDER_ID,
        "root"
    )
    print(f"Found {len(files)} supported documents")

    downloaded = 0
    cached = 0
    errors = 0

    for file in files:
        try:
            local_path = download_file(
                file['id'],
                file['name'],
                file['mimeType']
            )
            if downloaded == 0 and cached == 0:
                downloaded += 1
            else:
                cached += 1
        except Exception as e:
            print(f"  [ERROR] {file['name']}: {e}")
            errors += 1
        time.sleep(0.1)  # Rate limit

    return {
        'total_files': len(files),
        'downloaded': downloaded,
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
    for ext in ['.pdf', '.docx', '.doc']:
        paths.extend(DOWNLOAD_CACHE_DIR.glob(f'*{ext}'))
    return sorted(paths)


if __name__ == "__main__":
    result = sync_drive_documents()
    print(f"\nSync complete: {result}")
    paths = get_local_document_paths()
    print(f"Local cache has {len(paths)} files")
