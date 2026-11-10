"""
DO5 (2026-11-10): the Gemini API key used to be part of the request URL
(...:generateContent?key=...). When Gemini failed, requests put the full URL
in the exception, so the key was written to the container log. The key now
goes in the x-goog-api-key header. This guard fails if any code puts a key
back into a URL.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CODE = sorted(p for folder in ("services", "data", "evaluate") for p in (ROOT / folder).rglob("*.py"))
KEY_IN_URL = re.compile(r"[?&]key=")


def test_the_scan_finds_the_service_code():
    names = {p.name for p in CODE}
    assert {"rag_service.py", "ingest_service.py", "resolution_service.py"} <= names


@pytest.mark.parametrize("path", CODE, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_api_key_in_a_url(path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    hits = [n for n, line in enumerate(text.splitlines(), 1) if KEY_IN_URL.search(line)]
    assert not hits, f"API key in a URL at line(s) {hits} — use the x-goog-api-key header"
