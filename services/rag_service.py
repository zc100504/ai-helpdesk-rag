import os
import requests
import time
from dotenv import load_dotenv
import chromadb

load_dotenv()

GEMINI_KEY  = os.getenv("GEMINI_API_KEY")
CHROMA_PATH = "data/chroma_store"
THRESHOLD   = 0.65

EMBED_URL  = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GEMINI_KEY}"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite-preview:generateContent?key={GEMINI_KEY}"

_col = None

def get_collection():
    global _col
    if _col is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _col = client.get_or_create_collection(
            "helpdesk_kb",
            metadata={"hnsw:space": "cosine"}
        )
    return _col

def get_embedding(text: str) -> list:
    payload = {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": text[:2000]}]}
    }
    r = requests.post(EMBED_URL, json=payload)
    r.raise_for_status()
    return r.json()["embedding"]["values"]

def generate_answer(question: str, context: str) -> str:
    prompt = f"""You are a helpful assistant for Desa Punggul village helpdesk.
Answer the question based only on the context below.
If the context does not contain enough information, say so clearly.
Always answer in the same language as the question.

Context:
{context}

Question: {question}

Answer:"""

    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    for attempt in range(3):
        r = requests.post(GEMINI_URL, json=payload)
        if r.status_code == 429:
            wait = (attempt + 1) * 10
            print(f"Rate limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]

    return "Maaf, sistem sedang sibuk. Silakan coba lagi dalam beberapa detik."

def get_clarification_question(original_question: str, context: str) -> str:
    prompt = f"""You are a helpdesk assistant for Desa Punggul village.
A villager asked: "{original_question}"
The retrieved context was not relevant enough to answer confidently.

Generate ONE short clarifying question in the same language as the original question
to help understand what the villager needs more specifically.
Return only the question, nothing else."""

    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    for attempt in range(3):
        r = requests.post(GEMINI_URL, json=payload)
        if r.status_code == 429:
            time.sleep((attempt + 1) * 10)
            continue
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    return None

def query_knowledge_base(message: str, session_id: str = "", attempt: int = 1):
    col = get_collection()

    query_embedding = get_embedding(message)
    results = col.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    docs      = results["documents"][0]
    distances = results["distances"][0]
    metas     = results["metadatas"][0]

    best_distance  = distances[0] if distances else 1.0
    confidence     = round(max(0.0, 1.0 - best_distance), 4)

    context = "\n\n---\n\n".join(docs)

    # If confidence low and still have attempts left — ask for clarification
    if confidence < THRESHOLD and attempt <= 3:
        clarification = get_clarification_question(message, context)
        return {
            "answer":         None,
            "confidence":     confidence,
            "suggest_ticket": False,
            "clarification":  clarification,
            "attempt":        attempt,
            "sources":        []
        }

    # If confidence still low after 3 attempts — suggest ticket
    if confidence < THRESHOLD and attempt > 3:
        return {
            "answer":         "Maaf, saya tidak dapat menemukan jawaban yang tepat. Silakan ajukan tiket untuk bantuan lebih lanjut.",
            "confidence":     confidence,
            "suggest_ticket": True,
            "clarification":  None,
            "attempt":        attempt,
            "sources":        list(set(m.get("file_name", "unknown") for m in metas))
        }

    # Confidence good — generate answer
    answer = generate_answer(message, context)
    return {
        "answer":         answer,
        "confidence":     confidence,
        "suggest_ticket": False,
        "clarification":  None,
        "attempt":        attempt,
        "sources":        list(set(m.get("file_name", "unknown") for m in metas))
    }