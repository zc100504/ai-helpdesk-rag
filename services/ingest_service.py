import os
import re
import platform
import requests
import time
import pdfplumber
import pytesseract
from PIL import Image
from pathlib import Path
from dotenv import load_dotenv
from services.db_service import (
    setup_pgvector_table, add_chunk,
    count_chunks, chunk_exists
)

load_dotenv()

GEMINI_KEY  = os.getenv("GEMINI_API_KEY")
# KB_PATH kept for backward compatibility
# Documents now sourced from Google Drive
KB_PATH     = "data/kb_documents"
# Key in a header, not the URL (URLs end up in error messages / logs — DO5)
GEMINI_HEADERS = {"x-goog-api-key": GEMINI_KEY or ""}
EMBED_URL   = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2-preview:embedContent"
# Poppler (pdf2image, for scanned PDFs): on Windows it lives in a folder next to
# the project; on Linux (Docker / AWS) poppler-utils is on PATH, so None.
POPPLER_PATH = os.getenv("POPPLER_PATH") or (
    r"C:\Users\zc\Final Year Project\poppler-25.12.0\Library\bin"
    if platform.system() == "Windows" else None
)

# Indonesian document heading keywords used as semantic split anchors
HEADING_PATTERN = re.compile(
    r'(?=\n(?:BAB |PASAL |Pasal |Ayat |Bagian |Lampiran |LAMPIRAN)\b)'
)

OVERLAP_RATIO = 0.12   # 12% overlap — middle of the 10-15% target range

# Set Tesseract binary path on Windows; Linux/Mac find it automatically via PATH.
if platform.system() == "Windows":
    tesseract_path = os.getenv(
        "TESSERACT_PATH",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    pytesseract.pytesseract.tesseract_cmd = tesseract_path


# ── Embedding ────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list:
    payload = {
        "model": "models/gemini-embedding-2-preview",
        "content": {"parts": [{"text": text[:2000]}]}
    }
    r = requests.post(EMBED_URL, headers=GEMINI_HEADERS, json=payload)
    r.raise_for_status()
    return r.json()["embedding"]["values"]


# ── PDF text extraction ──────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n\n"
    return text.strip()


# ── Tesseract OCR ────────────────────────────────────────────────────────────

def extract_text_via_ocr(pdf_path: Path) -> tuple[str, str]:
    """
    Try to OCR a scanned PDF using Tesseract.

    Returns (text, source) where source is one of:
        "cache"   — loaded from an existing .txt file beside the PDF
        "new"     — freshly OCR-ed and cached to disk
        "failed"  — could not extract usable text
    """
    cache_path = pdf_path.with_suffix(".txt")

    # ── 1. Cache hit ──────────────────────────────────────────────────────────
    if cache_path.exists():
        text = cache_path.read_text(encoding="utf-8").strip()
        print(f"  [OCR-CACHE] {pdf_path.name} — loaded from cache ({len(text)} chars)")
        return text, "cache"

    # ── 2. Convert PDF pages to images ───────────────────────────────────────
    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(str(pdf_path), dpi=300, poppler_path=POPPLER_PATH)
    except Exception as e:
        print(f"  [OCR-FAILED] {pdf_path.name} — pdf2image error: {e}")
        return "", "failed"

    # ── 3. Smoke-test Tesseract on page 1 before processing all pages ─────────
    try:
        first_page = pages[0].convert("RGB")
        pytesseract.image_to_string(first_page, lang="ind", config="--psm 3")
    except Exception as e:
        print(f"  [OCR-FAILED] {pdf_path.name} — Tesseract unavailable: {e}")
        return "", "failed"

    # ── 4. Tesseract OCR each page ────────────────────────────────────────────
    page_texts = []
    total_pages = len(pages)
    for idx, page_img in enumerate(pages, start=1):
        try:
            image = page_img.convert("RGB")
            page_text = pytesseract.image_to_string(image, lang="ind", config="--psm 3")
            page_texts.append(page_text)
            print(f"    [OCR] Page {idx}/{total_pages} extracted {len(page_text)} chars")
        except Exception as e:
            print(f"    [OCR] Page {idx}/{total_pages} error: {e}")

    combined = "\n\n".join(page_texts).strip()

    if len(combined) < 100:
        print(f"  [OCR-FAILED] {pdf_path.name} — could not extract text, skipping")
        return "", "failed"

    # Save cache so re-runs skip Tesseract entirely
    cache_path.write_text(combined, encoding="utf-8")
    print(
        f"  [OCR-NEW] {pdf_path.name} — extracted {len(combined)} chars "
        f"across {total_pages} page(s) → cached to {cache_path.name}"
    )
    return combined, "new"


# ── Chunking ─────────────────────────────────────────────────────────────────

def smart_chunk_size(text: str) -> int:
    """Return the target max word count per chunk based on document length."""
    word_count = len(text.split())
    if word_count < 500:
        return 100
    elif word_count < 2000:
        return 200
    elif word_count < 5000:
        return 300
    else:
        return 500


def _split_by_words(text: str, max_words: int) -> list[str]:
    """Split a text block into word-count-bounded pieces, no overlap."""
    words = text.split()
    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
        if len(" ".join(words[i:i + max_words]).strip()) > 50
    ]


def _apply_overlap(raw_chunks: list[str], overlap_ratio: float = OVERLAP_RATIO) -> list[str]:
    """
    Recombine a flat list of chunks so each chunk starts with the last
    overlap_words words from the previous chunk.
    """
    if len(raw_chunks) <= 1:
        return raw_chunks

    overlapped = [raw_chunks[0]]
    for i in range(1, len(raw_chunks)):
        prev_words   = raw_chunks[i - 1].split()
        overlap_n    = max(1, int(len(prev_words) * overlap_ratio))
        overlap_text = " ".join(prev_words[-overlap_n:])
        overlapped.append(overlap_text + " " + raw_chunks[i])

    return overlapped


def chunk_text_semantic(text: str, max_words: int) -> list[str]:
    """
    Split digital-PDF text at Indonesian heading boundaries first,
    then further split any oversized section by word count.
    """
    sections = HEADING_PATTERN.split(text)
    raw_chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if len(section.split()) <= max_words:
            if len(section) > 50:
                raw_chunks.append(section)
        else:
            raw_chunks.extend(_split_by_words(section, max_words))

    return _apply_overlap(raw_chunks)


def chunk_text_plain(text: str, max_words: int) -> list[str]:
    """
    Word-count split for OCR output (no headings to detect).
    Applies 12% overlap after splitting.
    """
    raw_chunks = _split_by_words(text, max_words)
    return _apply_overlap(raw_chunks)


def _log_chunk_stats(filename: str, chunks: list[str]) -> None:
    if not chunks:
        return
    avg_words = sum(len(c.split()) for c in chunks) // len(chunks)
    print(
        f"  [CHUNK] {filename} → {len(chunks)} chunks, "
        f"avg size {avg_words} words, 12% overlap"
    )


# ── Single-PDF ingestion ──────────────────────────────────────────────────────

def generate_english_summary(
    text: str,
    filename: str,
    max_chars: int = 3000
) -> str | None:
    """
    Use Gemini to generate an English summary
    of an Indonesian document.
    Called automatically during ingestion.
    Returns English summary text or None if failed.
    """
    # Truncate text to avoid token limits
    text_sample = text[:max_chars]
    if len(text) > max_chars:
        text_sample += "\n[... document continues ...]"

    prompt = f"""You are a multilingual assistant
helping create an English knowledge base for
Desa Punggul village in Bali, Indonesia.

The following is an Indonesian government document
from the village: {filename}

Indonesian document content:
{text_sample}

Task: Write a clear English summary of this
document that covers:
1. What this document is about (1-2 sentences)
2. Key information residents or tourists need to know
3. Any important rules, procedures, or contacts mentioned
4. Any deadlines, amounts, or specific requirements

Write in plain English suitable for international
tourists and English-speaking visitors.
Maximum 400 words. Be specific and factual.
Only include information actually present in
the document above."""

    try:
        gemini_url = (
            f"https://generativelanguage.googleapis.com"
            f"/v1beta/models/{os.getenv('GEMINI_MODEL') or 'gemini-3.5-flash-lite'}"
            f":generateContent"   # same GEMINI_MODEL setting as rag_service
        )
        response = requests.post(
            gemini_url,
            headers=GEMINI_HEADERS,
            json={
                "contents": [{
                    "parts": [{"text": prompt}]
                }],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": 600,
                }
            },
            timeout=30
        )
        if response.status_code == 200:
            summary = (response.json()
                ['candidates'][0]
                ['content']['parts'][0]['text']
                .strip())
            print(f"    [EN-SUMMARY] Generated "
                  f"{len(summary)} chars for {filename}")
            return summary
        else:
            print(f"    [EN-SUMMARY] Gemini error "
                  f"{response.status_code} for {filename}")
            return None
    except Exception as e:
        print(f"    [EN-SUMMARY] Failed for "
              f"{filename}: {e}")
        return None


def _embed_and_store(doc_path: Path, text: str, chunks: list[str]) -> int:
    """
    Embed + store a document's chunks, then its English summary chunks.
    Shared by PDF and Markdown ingestion. Returns chunks stored.
    """
    total_chunks = len(chunks)

    # ── Embed and store ───────────────────────────────────────────────────────
    stored = 0
    for i, chunk in enumerate(chunks):
        try:
            embedding = get_embedding(chunk)
            add_chunk(
                id=f"{doc_path.stem}_{i}",
                document=chunk,
                embedding=embedding,
                metadata={
                    "file_name":     doc_path.name,
                    "chunk_index":   i,
                    "total_chunks":  total_chunks,
                    "is_final_chunk": i == total_chunks - 1,
                    "source_file":   doc_path.name,
                }
            )
            stored += 1
            time.sleep(1)
        except Exception as e:
            print(f"  Skipping chunk {i}: {e}")
            time.sleep(5)

    # ── English summary (skip if already generated for this document) ────────
    en_summary_name = f"{doc_path.stem}_english_summary.txt"
    if chunk_exists(en_summary_name):
        print(f"  [EN-SUMMARY] Already exists, skipping")
    else:
        print(f"  [EN-SUMMARY] Generating English summary for {doc_path.name}...")
        en_summary = generate_english_summary(text, doc_path.name)

        if en_summary:
            time.sleep(2)  # Rate limit buffer

            en_max_words = smart_chunk_size(en_summary)
            en_chunks = chunk_text_plain(en_summary, en_max_words)

            for j, en_chunk in enumerate(en_chunks):
                en_embedding = get_embedding(en_chunk)
                add_chunk(
                    id=f"{doc_path.stem}_en_{j}",
                    document=en_chunk,
                    embedding=en_embedding,
                    metadata={
                        "file_name":     en_summary_name,
                        "chunk_index":   j,
                        "total_chunks":  len(en_chunks),
                        "is_final_chunk": j == len(en_chunks) - 1,
                        "source_file":   doc_path.name,
                        "language":      "en",
                        "is_summary":    True,
                    }
                )
                time.sleep(1)
            print(f"  [EN-SUMMARY] Ingested {len(en_chunks)} English chunks")
        else:
            print(f"  [EN-SUMMARY] Skipped - generation failed")

    return stored


def ingest_single_pdf(pdf_path: Path) -> tuple[int, str]:
    """
    Ingest one PDF.  Returns (chunks_stored, method) where method is one of:
        "already_indexed", "pdfplumber", "ocr_new", "ocr_cache", "skipped"
    """
    if chunk_exists(pdf_path.name):
        print(f"  Already indexed — skipping")
        return 0, "already_indexed"

    # ── Try pdfplumber first ──────────────────────────────────────────────────
    text = extract_text_from_pdf(str(pdf_path))

    is_ocr    = False
    ocr_method = "pdfplumber"

    if len(text) < 100:
        print(f"  pdfplumber extracted only {len(text)} chars — attempting OCR …")
        text, ocr_source = extract_text_via_ocr(pdf_path)

        if not text:
            return 0, "skipped"

        is_ocr     = True
        ocr_method = "ocr_cache" if ocr_source == "cache" else "ocr_new"
    else:
        print(f"  Extracted {len(text)} characters via pdfplumber")

    # ── Chunk ─────────────────────────────────────────────────────────────────
    max_words = smart_chunk_size(text)
    print(f"  Word count: {len(text.split())} → max_words={max_words}")

    if is_ocr:
        # Tesseract output has no structural headings — word-count split only
        chunks = chunk_text_plain(text, max_words)
    else:
        # Digital PDF — split at Pasal/BAB boundaries first, then by word count
        chunks = chunk_text_semantic(text, max_words)

    _log_chunk_stats(pdf_path.name, chunks)

    stored = _embed_and_store(pdf_path, text, chunks)
    print(f"  Stored {stored} chunks  [{ocr_method}]")

    return stored, ocr_method


def ingest_single_markdown(md_path: Path) -> tuple[int, str]:
    """
    Ingest one Markdown document (e.g. a ticket resolution summary).
    Returns (chunks_stored, method) — method is "already_indexed",
    "markdown" or "skipped".
    """
    if chunk_exists(md_path.name):
        print(f"  Already indexed — skipping")
        return 0, "already_indexed"

    text = md_path.read_text(encoding="utf-8").strip()
    if not text:
        return 0, "skipped"

    chunks = chunk_text_plain(text, smart_chunk_size(text))
    _log_chunk_stats(md_path.name, chunks)

    stored = _embed_and_store(md_path, text, chunks)
    print(f"  Stored {stored} chunks  [markdown]")
    return stored, "markdown"


# ── Batch ingestion ───────────────────────────────────────────────────────────

def ingest_documents():
    from services.drive_service import (
        sync_drive_documents,
        get_local_document_paths
    )

    # Sync from Google Drive first
    print("Syncing documents from Google Drive...")
    sync_result = sync_drive_documents()
    print(f"Sync complete: {sync_result}")

    # Get all downloaded files
    all_files = get_local_document_paths()
    pdf_files = [f for f in all_files
                 if f.suffix.lower() == '.pdf']
    print(f"Found {len(pdf_files)} PDF files")
    md_files = [f for f in all_files
                if f.suffix.lower() == '.md']
    print(f"Found {len(md_files)} Markdown files")

    setup_pgvector_table()
    print(f"Existing chunks in DB: {count_chunks()}\n")

    counts = {
        "pdfplumber": 0,
        "ocr_new":    0,
        "ocr_cache":  0,
        "skipped":    0,
        "markdown":   0,
    }
    total_chunks = 0

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        chunks_stored, method = ingest_single_pdf(pdf_path)
        total_chunks += chunks_stored
        if method in counts:
            counts[method] += 1
        # "already_indexed" files are not counted in any category

    for md_path in md_files:
        print(f"Processing: {md_path.name}")
        chunks_stored, method = ingest_single_markdown(md_path)
        total_chunks += chunks_stored
        if method in counts:
            counts[method] += 1

    print(f"\n{'=' * 50}")
    print(f"  {counts['pdfplumber']:>3} file(s) processed via normal pdfplumber")
    print(f"  {counts['ocr_new']:>3} file(s) processed via Tesseract OCR (new)")
    print(f"  {counts['ocr_cache']:>3} file(s) loaded from OCR cache")
    print(f"  {counts['markdown']:>3} Markdown file(s) processed")
    print(f"  {counts['skipped']:>3} file(s) skipped")
    print(f"  Total chunks stored this run: {total_chunks}")
    print(f"  Total chunks in DB:           {count_chunks()}")
    print(f"{'=' * 50}")

    return {
        "status":        "success",
        "new_chunks":    total_chunks,
        "total":         count_chunks(),
        "pdfplumber":    counts["pdfplumber"],
        "ocr_new":       counts["ocr_new"],
        "ocr_cache":     counts["ocr_cache"],
        "skipped":       counts["skipped"],
        "markdown":      counts["markdown"],
    }


if __name__ == "__main__":
    ingest_documents()
