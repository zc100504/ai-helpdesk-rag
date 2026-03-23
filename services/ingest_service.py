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

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def ingest_documents():
    pdf_files = list(Path(KB_PATH).glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files")

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        chroma_client.delete_collection("helpdesk_kb")
    except:
        pass
    col = chroma_client.create_collection("helpdesk_kb")

    total_chunks = 0
    errors = 0

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")
        text = extract_text_from_pdf(str(pdf_path))

        if len(text) < 100:
            print(f"  WARNING: very little text extracted ({len(text)} chars)")
            print(f"  This PDF may be scanned/image-based — skipping")
            continue

        print(f"  Extracted {len(text)} characters")
        chunks = chunk_text(text)
        print(f"  Split into {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            try:
                embedding = get_embedding(chunk)
                col.add(
                    ids=[f"{pdf_path.stem}_{i}"],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[{"file_name": pdf_path.name}]
                )
                total_chunks += 1
                time.sleep(4)   # stay under 15 req/min rate limit
            except Exception as e:
                errors += 1
                print(f"  Skipping chunk {i}: {e}")
                time.sleep(5)

        print(f"  Done: {len(chunks)} chunks stored")

    print(f"\nIngestion complete: {total_chunks} chunks total, {errors} errors")
    return {"status": "success", "chunks": total_chunks}

if __name__ == "__main__":
    ingest_documents()