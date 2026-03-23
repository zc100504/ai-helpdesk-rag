import os
import requests
import time
import pdfplumber
from pathlib import Path
from dotenv import load_dotenv
import chromadb

load_dotenv()

GEMINI_KEY  = os.getenv("GEMINI_API_KEY")
KB_PATH     = "data/kb_documents"
CHROMA_PATH = "data/chroma_store"
EMBED_URL   = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GEMINI_KEY}"

def get_embedding(text: str) -> list:
    payload = {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": text[:2000]}]}
    }
    r = requests.post(EMBED_URL, json=payload)
    r.raise_for_status()
    return r.json()["embedding"]["values"]

def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n\n"
    return text.strip()

def chunk_text(text: str, chunk_size: int = 150, overlap: int = 30) -> list:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def smart_chunk_size(text: str) -> tuple:
    word_count = len(text.split())
    if word_count < 500:
        return 100, 20
    elif word_count < 2000:
        return 200, 40
    elif word_count < 5000:
        return 300, 60
    else:
        return 500, 100
    
def ingest_single_pdf(pdf_path: Path, col) -> int:
    existing = col.get(where={"file_name": pdf_path.name})
    if existing and len(existing["ids"]) > 0:
        print(f"  Already indexed ({len(existing['ids'])} chunks) — skipping")
        return 0

    text = extract_text_from_pdf(str(pdf_path))
    if len(text) < 100:
        print(f"  WARNING: very little text extracted ({len(text)} chars)")
        print(f"  This PDF may be scanned/image-based — skipping")
        return 0

    print(f"  Extracted {len(text)} characters")
    chunk_size, overlap = smart_chunk_size(text)
    print(f"  Word count: {len(text.split())} → chunk_size={chunk_size}")
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    print(f"  Split into {len(chunks)} chunks")

    stored = 0
    for i, chunk in enumerate(chunks):
        try:
            embedding = get_embedding(chunk)
            col.add(
                ids=[f"{pdf_path.stem}_{i}"],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"file_name": pdf_path.name}]
            )
            stored += 1
            time.sleep(4)
        except Exception as e:
            print(f"  Skipping chunk {i}: {e}")
            time.sleep(5)

    print(f"  Stored {stored} chunks")
    return stored

def ingest_documents():
    pdf_files = list(Path(KB_PATH).glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files")

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    col = chroma_client.get_or_create_collection(
        "helpdesk_kb",
        metadata={"hnsw:space": "cosine"}
    )
    print(f"Existing chunks in DB: {col.count()}")

    total = 0
    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")
        total += ingest_single_pdf(pdf_path, col)

    print(f"\nDone. Added {total} new chunks. Total in DB: {col.count()}")
    return {"status": "success", "new_chunks": total, "total": col.count()}

if __name__ == "__main__":
    ingest_documents()