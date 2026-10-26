r"""
One-time setup: let the RAG service upload resolution documents to Drive.

Why: the service account (service-account.json) only has read access, and
service accounts have no storage quota, so they cannot create files in a
personal "My Drive" folder. Uploads instead run as the folder owner
(helpdesk.desapunggul@gmail.com) using an OAuth refresh token.

Steps:
  1. Google Cloud Console (project desa-punggul-helpdesk) → APIs & Services
     → OAuth consent screen: External, add helpdesk.desapunggul@gmail.com
     as a test user, then PUBLISH the app ("In production"). In "Testing"
     mode refresh tokens expire after 7 days.
  2. Credentials → Create credentials → OAuth client ID → Desktop app →
     download JSON as scripts/client_secret.json.
  3. venv\Scripts\activate
     pip install google-auth-oauthlib
     python scripts/authorize_drive.py
  4. A browser opens — sign in as helpdesk.desapunggul@gmail.com and allow.
     scripts/drive-token.json is written (gitignored). Restart uvicorn.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Both files live in scripts/ (this folder), whatever the working directory.
SCRIPTS_DIR = Path(__file__).resolve().parent
CLIENT_SECRET = Path(os.getenv('GOOGLE_OAUTH_CLIENT_SECRET',
                               SCRIPTS_DIR / 'client_secret.json'))
TOKEN_FILE = Path(os.getenv('GOOGLE_DRIVE_OAUTH_TOKEN',
                            SCRIPTS_DIR / 'drive-token.json'))
SCOPES = ['https://www.googleapis.com/auth/drive']


def main():
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        sys.exit("Missing package — run: pip install google-auth-oauthlib")

    if not CLIENT_SECRET.exists():
        sys.exit(f"{CLIENT_SECRET} not found — see step 2 in this file.")

    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET),
                                                     SCOPES)
    creds = flow.run_local_server(port=0, access_type='offline',
                                  prompt='consent')
    TOKEN_FILE.write_text(creds.to_json(), encoding='utf-8')
    print(f"Saved {TOKEN_FILE} — restart uvicorn to enable Drive uploads.")

    # Sanity check: can we see the knowledge-base folder?
    from googleapiclient.discovery import build
    folder_id = os.getenv('GOOGLE_DRIVE_FOLDER_ID')
    if folder_id:
        meta = build('drive', 'v3', credentials=creds,
                     cache_discovery=False).files().get(
            fileId=folder_id,
            fields='name, capabilities(canAddChildren)').execute()
        ok = meta['capabilities']['canAddChildren']
        print(f"Folder '{meta['name']}': "
              f"{'writable ✓' if ok else 'NOT writable — wrong account?'}")


if __name__ == '__main__':
    main()
