import os
import requests
import time
from dotenv import load_dotenv
import chromadb
from rank_bm25 import BM25Okapi

load_dotenv()

GEMINI_KEY  = os.getenv("GEMINI_API_KEY")
CHROMA_PATH = "data/chroma_store"
THRESHOLD   = 0.65
RRF_K       = 60    # RRF constant — 60 is the standard value
RETRIEVE_N  = 10    # candidates fetched from each retriever before RRF fusion
FINAL_N     = 3     # top chunks passed to the LLM after fusion

EMBED_URL  = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2-preview:embedContent?key={GEMINI_KEY}"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite-preview:generateContent?key={GEMINI_KEY}"

# ── Coreference skip heuristic ────────────────────────────────────────────────
# If none of these signals are present AND the message is long enough, skip the
# Gemini rewrite call entirely (~40% of queries are self-contained).
_COREF_PRONOUNS = {
    "itu", "ini", "tersebut", "nya", "mereka", "dia",
    "bagaimana dengan", "lalu", "terus", "kenapa",
    "mengapa demikian", "maksudnya",
}
_COREF_CONTINUATIONS = {"dan", "tapi", "atau", "jadi", "kalau"}
_COREF_MIN_WORDS = 15   # messages longer than this are checked for pronouns


# ── Singletons ────────────────────────────────────────────────────────────────
_col      = None
_bm25_idx = None
_bm25_ids = None


def get_collection():
    global _col
    if _col is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _col = client.get_or_create_collection(
            "helpdesk_kb",
            metadata={"hnsw:space": "cosine"}
        )
    return _col


def get_bm25_index():
    """
    Build (or return cached) BM25 index from all documents stored in ChromaDB.
    Must be called after the collection is populated — call get_collection() first.
    """
    global _bm25_idx, _bm25_ids
    if _bm25_idx is not None:
        return _bm25_idx, _bm25_ids

    col   = get_collection()
    total = col.count()
    if total == 0:
        _bm25_idx = BM25Okapi([[""]])
        _bm25_ids = []
        return _bm25_idx, _bm25_ids

    all_data  = col.get(limit=total, include=["documents"])
    all_docs  = all_data["documents"]
    all_ids   = all_data["ids"]

    tokenised = [doc.lower().split() for doc in all_docs]
    _bm25_idx = BM25Okapi(tokenised)
    _bm25_ids = all_ids
    print(f"[BM25] Index built — {len(all_ids)} documents")
    return _bm25_idx, _bm25_ids


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list:
    payload = {
        "model": "models/gemini-embedding-2-preview",
        "content": {"parts": [{"text": text[:2000]}]}
    }
    r = requests.post(EMBED_URL, json=payload)
    r.raise_for_status()
    return r.json()["embedding"]["values"]


# ── Coreference resolution ────────────────────────────────────────────────────

def _needs_rewrite(message: str) -> bool:
    """
    Heuristic gate — returns False when the message is clearly self-contained
    so we can skip the Gemini rewrite call entirely.
    """
    words      = message.lower().split()
    word_set   = set(words)
    msg_lower  = message.lower()

    # Short messages are always forwarded to Gemini for safety
    if len(words) < _COREF_MIN_WORDS:
        return True

    # Check for pronoun / referential words (multi-word phrases first)
    for phrase in _COREF_PRONOUNS:
        if " " in phrase and phrase in msg_lower:
            return True
    if word_set & (_COREF_PRONOUNS - {p for p in _COREF_PRONOUNS if " " in p}):
        return True

    # Check for sentence-initial continuation words
    if words[0] in _COREF_CONTINUATIONS:
        return True

    return False


def resolve_coreference(message: str, conversation_history: list) -> str:
    """
    Rewrite `message` into a self-contained question using the last 3
    conversation turns as context.  Returns the original message unchanged
    when the heuristic gate determines no rewrite is needed.

    `conversation_history` is a list of dicts:
        [{"role": "user"|"assistant", "content": "..."},  ...]
    Only the last 3 entries are used.
    """
    if not conversation_history or not _needs_rewrite(message):
        print(f"  [COREF-SKIP] message is self-contained, no rewrite needed")
        return message

    # Build a readable history string from the last 3 turns
    recent = conversation_history[-3:]
    history_text = "\n".join(
        f"{entry['role'].capitalize()}: {entry['content']}"
        for entry in recent
    )

    prompt = f"""Anda adalah asisten yang membantu memperjelas pertanyaan.

Riwayat percakapan terakhir:
{history_text}

Pertanyaan terbaru: {message}

Jika pertanyaan terbaru mengandung kata ganti atau referensi tidak jelas \
(seperti 'itu', 'ini', 'tersebut', 'bagaimana dengan', 'dan juga', 'lalu', 'terus'), \
tulis ulang menjadi pertanyaan lengkap dan mandiri.

Jika pertanyaan sudah jelas dan lengkap, kembalikan pertanyaan tersebut tanpa perubahan.

Kembalikan HANYA pertanyaan yang sudah ditulis ulang, tidak ada penjelasan lain."""

    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    for attempt in range(3):
        r = requests.post(GEMINI_URL, json=payload)
        if r.status_code == 429:
            time.sleep((attempt + 1) * 10)
            continue
        r.raise_for_status()
        rewritten = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

        if rewritten and rewritten != message:
            print(f'  [COREF] original:  "{message}"')
            print(f'  [COREF] rewritten: "{rewritten}"')
            return rewritten

        # Gemini returned the message unchanged — it was already self-contained
        print(f"  [COREF-SKIP] Gemini returned message unchanged")
        return message

    # All retries exhausted — fall back to original
    return message


# ── Hybrid retrieval ──────────────────────────────────────────────────────────

def _rrf_score(rank: int) -> float:
    return 1.0 / (rank + RRF_K)


def hybrid_retrieve(message: str):
    """
    Fetch top-RETRIEVE_N results from both vector search and BM25,
    merge with RRF, return the top-FINAL_N (doc, meta) pairs plus confidence.

    `message` here is already the coreference-resolved query.
    Confidence is derived from the ChromaDB cosine distance of the top-1
    vector result — BM25 does not affect it.
    """
    col = get_collection()

    # ── 1. Vector search ─────────────────────────────────────────────────────
    query_embedding = get_embedding(message)
    vec_results = col.query(
        query_embeddings=[query_embedding],
        n_results=min(RETRIEVE_N, col.count() or 1),
        include=["documents", "distances", "metadatas"]
    )
    vec_docs      = vec_results["documents"][0]
    vec_distances = vec_results["distances"][0]
    vec_metas     = vec_results["metadatas"][0]
    vec_ids       = vec_results["ids"][0]

    best_distance = vec_distances[0] if vec_distances else 1.0
    confidence    = round(max(0.0, 1.0 - best_distance), 4)

    id_to_data = {
        doc_id: (doc, dist, meta)
        for doc_id, doc, dist, meta in zip(vec_ids, vec_docs, vec_distances, vec_metas)
    }

    # ── 2. BM25 search ────────────────────────────────────────────────────────
    bm25, bm25_ids = get_bm25_index()
    bm25_scores    = bm25.get_scores(message.lower().split())

    ranked_bm25  = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)[:RETRIEVE_N]
    bm25_top_ids = [bm25_ids[i] for i, _ in ranked_bm25]

    missing_ids = [i for i in bm25_top_ids if i not in id_to_data]
    if missing_ids:
        fetched = col.get(ids=missing_ids, include=["documents", "metadatas"])
        for fid, fdoc, fmeta in zip(
            fetched["ids"], fetched["documents"], fetched["metadatas"]
        ):
            id_to_data[fid] = (fdoc, 1.0, fmeta)

    # ── 3. RRF fusion ─────────────────────────────────────────────────────────
    vec_rank  = {doc_id: rank + 1 for rank, doc_id in enumerate(vec_ids)}
    bm25_rank = {doc_id: rank + 1 for rank, doc_id in enumerate(bm25_top_ids)}

    all_candidate_ids = set(vec_ids) | set(bm25_top_ids)

    rrf_scores = {
        doc_id: _rrf_score(vec_rank.get(doc_id, RETRIEVE_N + 1))
                + _rrf_score(bm25_rank.get(doc_id, RETRIEVE_N + 1))
        for doc_id in all_candidate_ids
    }

    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:FINAL_N]

    # ── 4. Log retrieval breakdown ────────────────────────────────────────────
    for doc_id in top_ids:
        vr  = vec_rank.get(doc_id, "-")
        br  = bm25_rank.get(doc_id, "-")
        rrf = rrf_scores[doc_id]
        print(f"  [RETRIEVAL] {doc_id}: vector_rank={vr} bm25_rank={br} rrf={rrf:.4f}")

    final_docs  = [id_to_data[i][0] for i in top_ids]
    final_metas = [id_to_data[i][2] for i in top_ids]

    return final_docs, final_metas, confidence


# ── Generation ────────────────────────────────────────────────────────────────

def generate_answer(question: str, context: str) -> str:
    prompt = f"""You are a helpful assistant for Desa Punggul village helpdesk.
Answer the question based only on the context below.
If the context does not contain enough information, say so clearly.
Always answer in the same language as the question.
When listing multiple items or steps, always format them as:

1. [item]
2. [item]

Each numbered point must be on its own line with a blank line between the intro sentence and the list.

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


# ── Query entry point ─────────────────────────────────────────────────────────

# NOTE: Short replies (e.g. "ya", "ok", "betul") are enriched upstream in
# ChatController before reaching here — the `message` parameter already has
# the previous substantive question prepended when the reply is < 15 chars or
# < 3 words. Coreference resolution below handles the longer ambiguous cases
# that Laravel's short-reply enrichment does not cover.
def query_knowledge_base(
    message: str,
    session_id: str = "",
    attempt: int = 1,
    conversation_history: list = None,
):
    # ── 1. Resolve coreference — rewrite query if needed ─────────────────────
    resolved_message = resolve_coreference(message, conversation_history or [])

    # ── 2. Hybrid retrieval on the resolved query ─────────────────────────────
    docs, metas, confidence = hybrid_retrieve(resolved_message)

    context = "\n\n---\n\n".join(docs)

    # ── 3. Route based on confidence + attempt ────────────────────────────────
    # All response dicts use the original `message` so the user sees their
    # own wording, not the internally-rewritten version.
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

    if confidence < THRESHOLD and attempt > 3:
        return {
            "answer":         "Maaf, saya tidak dapat menemukan jawaban yang tepat. Silakan ajukan tiket untuk bantuan lebih lanjut.",
            "confidence":     confidence,
            "suggest_ticket": True,
            "clarification":  None,
            "attempt":        attempt,
            "sources":        list(set(m.get("file_name", "unknown") for m in metas))
        }

    answer = generate_answer(message, context)
    return {
        "answer":         answer,
        "confidence":     confidence,
        "suggest_ticket": False,
        "clarification":  None,
        "attempt":        attempt,
        "sources":        list(set(m.get("file_name", "unknown") for m in metas))
    }
