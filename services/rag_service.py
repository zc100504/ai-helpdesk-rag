import os
import re
import requests
import time
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from services.db_service import (
    query_chunks, get_all_chunks, get_chunks_by_ids, count_chunks
)

load_dotenv()

GEMINI_KEY  = os.getenv("GEMINI_API_KEY")
THRESHOLD   = 0.65
RRF_K       = 60    # RRF constant — 60 is the standard value
RETRIEVE_N  = 10    # candidates fetched from each retriever before RRF fusion
FINAL_N     = 3     # top chunks passed to the LLM after fusion

# The API key travels in a header, never in the URL: request URLs end up in
# exception messages and container logs (a Gemini 503 printed the key —
# test-results DO5, 2026-11-10). Every Gemini call passes GEMINI_HEADERS.
GEMINI_HEADERS = {"x-goog-api-key": GEMINI_KEY or ""}
EMBED_URL  = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2-preview:embedContent"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

# Gemini answers 429 when rate-limited and 500/502/503/504 when it is briefly
# overloaded (a 503 reached a villager on the live VM — test-results DO4).
# Both are worth another try. Overload waits are short: Laravel gives up on
# /query after 30 s.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _gemini_text(body: dict) -> str:
    """All text of Gemini's first candidate. A reply can come in several
    parts; reading only parts[0] could cut a sentence short (DO6)."""
    parts = body["candidates"][0]["content"].get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _retry_later(r, attempt: int, rate_limit_wait: float | None = None) -> bool:
    """Wait and return True when this Gemini response is worth retrying."""
    if r.status_code not in RETRYABLE_STATUS:
        return False
    if r.status_code == 429:
        wait = rate_limit_wait if rate_limit_wait is not None else (attempt + 1) * 10
    else:
        wait = (attempt + 1) * 1.5
    print(f"  [GEMINI] HTTP {r.status_code} — retrying in {wait}s")
    time.sleep(wait)
    return True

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
_bm25_idx = None
_bm25_ids = None


def get_bm25_index():
    """
    Build (or return cached) BM25 index from all documents stored in pgvector.
    """
    global _bm25_idx, _bm25_ids
    if _bm25_idx is not None:
        return _bm25_idx, _bm25_ids

    total = count_chunks()
    if total == 0:
        _bm25_idx = BM25Okapi([[""]])
        _bm25_ids = []
        return _bm25_idx, _bm25_ids

    all_data  = get_all_chunks()
    all_docs  = all_data["documents"]
    all_ids   = all_data["ids"]

    tokenised = [doc.lower().split() for doc in all_docs]
    _bm25_idx = BM25Okapi(tokenised)
    _bm25_ids = all_ids
    print(f"[BM25] Index built — {len(all_ids)} documents")
    return _bm25_idx, _bm25_ids


def invalidate_bm25_index():
    """Drop the cached BM25 index so the next query rebuilds it.
    Call after chunks are added/removed (sync-drive, resolution docs)."""
    global _bm25_idx, _bm25_ids
    _bm25_idx = None
    _bm25_ids = None


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list:
    payload = {
        "model": "models/gemini-embedding-2-preview",
        "content": {"parts": [{"text": text[:2000]}]}
    }
    for attempt in range(3):
        r = requests.post(EMBED_URL, headers=GEMINI_HEADERS, json=payload)
        if attempt < 2 and _retry_later(r, attempt):
            continue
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


def _earlier_turns(message: str, conversation_history: list) -> list:
    """History without the current message. Laravel saves the villager's
    message before it builds the history, so the last entry is usually the
    message itself — on a chat's first message nothing earlier exists (DO6)."""
    turns = list(conversation_history or [])
    if turns and turns[-1].get("role") == "user" and \
            turns[-1].get("content", "").strip() in message.strip():
        turns = turns[:-1]
    return turns


def _looks_cut_off(original: str, rewritten: str) -> bool:
    """A rewrite should make a question MORE complete. One that kept less than
    half of the words (seen live: "Bagaimana aturan pengelolaan sampah di Desa
    Punggul?" → "Bagaimana aturan") is broken — keep the villager's words."""
    return len(rewritten.split()) < max(3, len(original.split()) // 2)


def resolve_coreference(message: str, conversation_history: list) -> str:
    """
    Rewrite `message` into a self-contained question using the last 3
    conversation turns as context.  Returns the original message unchanged
    when the heuristic gate determines no rewrite is needed.

    `conversation_history` is a list of dicts:
        [{"role": "user"|"assistant", "content": "..."},  ...]
    Only the last 3 entries are used.
    """
    if not _earlier_turns(message, conversation_history):
        print(f"  [COREF-SKIP] first message of the chat, nothing to resolve")
        return message
    if not _needs_rewrite(message):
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
        r = requests.post(GEMINI_URL, headers=GEMINI_HEADERS, json=payload)
        if _retry_later(r, attempt):
            continue
        r.raise_for_status()
        rewritten = _gemini_text(r.json()).strip()

        if rewritten and _looks_cut_off(message, rewritten):
            print(f'  [COREF] ignored a broken rewrite: "{rewritten}" (kept "{message}")')
            return message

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

# Common short function / question words of each language. Content words
# (kantor, desa, KTP…) say nothing about the language, so they're not here.
_ID_MARKER_WORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "adalah",
    "ini", "itu", "saya", "anda", "tidak", "atau", "jika", "bagaimana",
    "apa", "apakah", "bisa", "boleh", "akan", "sudah", "belum", "juga",
    "dapat", "cara", "mengapa", "kenapa", "siapa", "kapan", "dimana",
    "berapa", "mana", "mau", "ingin", "ada", "kami", "kita", "aku", "kok",
    "tolong", "mohon", "bapak", "ibu", "pak", "bu", "gimana", "kalau",
    "tapi", "masih", "sedang", "harus", "perlu", "sampai", "jam",
}
_EN_MARKER_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "do", "does", "did",
    "i", "my", "me", "you", "your", "we", "our", "it", "this", "that",
    "what", "how", "when", "where", "why", "who", "which", "can", "could",
    "would", "should", "will", "to", "of", "for", "in", "on", "with",
    "and", "or", "not", "please", "there", "have", "has", "get", "need",
}


def _detect_language(text: str) -> str:
    """
    Cheap heuristic language check, good enough to pick the answer language
    and gate BM25 weighting — not a real language detector.

    Counts English vs Indonesian function words and defaults to Indonesian:
    most villagers write Indonesian and the knowledge base is Indonesian, so
    a question with no clear English words ("Jam berapa kantor desa buka")
    must not be answered in English.
    """
    words = re.findall(r"[a-z']+", text.lower())
    en = sum(w in _EN_MARKER_WORDS for w in words)
    id_ = sum(w in _ID_MARKER_WORDS for w in words)
    return "en" if en > id_ else "id"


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
    # ── 1. Vector search ─────────────────────────────────────────────────────
    query_embedding = get_embedding(message)
    total = count_chunks()
    vec_results = query_chunks(
        query_embedding,
        min(RETRIEVE_N, total or 1)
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
        fetched = get_chunks_by_ids(missing_ids)
        for fid, fdoc, fmeta in zip(
            fetched["ids"], fetched["documents"], fetched["metadatas"]
        ):
            id_to_data[fid] = (fdoc, 1.0, fmeta)

    # ── 3. RRF fusion ─────────────────────────────────────────────────────────
    # The knowledge base is almost entirely Indonesian, so BM25 (lexical) can't
    # match English queries at all — it only contributes noise for them. Down-
    # weight its contribution to RRF when the query isn't Indonesian, so fusion
    # relies mainly on the (language-agnostic) embedding similarity instead.
    query_lang = _detect_language(message)
    bm25_weight = 1.0 if query_lang == "id" else 0.3

    vec_rank  = {doc_id: rank + 1 for rank, doc_id in enumerate(vec_ids)}
    bm25_rank = {doc_id: rank + 1 for rank, doc_id in enumerate(bm25_top_ids)}

    all_candidate_ids = set(vec_ids) | set(bm25_top_ids)

    rrf_scores = {
        doc_id: _rrf_score(vec_rank.get(doc_id, RETRIEVE_N + 1))
                + bm25_weight * _rrf_score(bm25_rank.get(doc_id, RETRIEVE_N + 1))
        for doc_id in all_candidate_ids
    }

    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:FINAL_N]

    # ── 4. Log retrieval breakdown ────────────────────────────────────────────
    print(f"  [RETRIEVAL] query_lang={query_lang} bm25_weight={bm25_weight}")
    for doc_id in top_ids:
        vr  = vec_rank.get(doc_id, "-")
        br  = bm25_rank.get(doc_id, "-")
        rrf = rrf_scores[doc_id]
        print(f"  [RETRIEVAL] {doc_id}: vector_rank={vr} bm25_rank={br} rrf={rrf:.4f}")

    final_docs  = [id_to_data[i][0] for i in top_ids]
    final_metas = [id_to_data[i][2] for i in top_ids]

    return final_docs, final_metas, confidence


# ── Generation ────────────────────────────────────────────────────────────────

# Gemini's reply when the retrieved documents don't hold the answer. Before
# DO3 (2026-11-10) it wrote an apology instead ("Maaf, informasi … tidak
# terdapat dalam konteks"); that counted as a confident answer, reset the
# low-confidence streak, and the villager was never offered a report.
NOT_FOUND = "NOT_FOUND"
# Confidence reported for such a turn: just under THRESHOLD, so Laravel's
# streak (ChatController counts assistant messages < 0.65) keeps counting.
NOT_FOUND_CONFIDENCE = round(THRESHOLD - 0.01, 4)


def _is_not_found(answer) -> bool:
    return isinstance(answer, str) and NOT_FOUND in answer.upper()


def generate_answer(question: str, context: str) -> str:
    """Sari's answer from the context, or NOT_FOUND when the context lacks it."""
    query_lang = _detect_language(question)
    lang_instruction = (
        "You MUST respond in English only. "
        "The user is writing in English. "
        "Even if the context documents are in Indonesian, "
        "translate the relevant information and "
        "respond entirely in English."
        if query_lang == "en"
        else
        "Respond in Bahasa Indonesia."
    )

    prompt = f"""{lang_instruction}

You are a helpful assistant for Desa Punggul village helpdesk.
Answer the question based only on the context below.
If the context contains ANY information that helps answer the question, answer with it, even if
it is only part of the answer, and say clearly what is missing.
Only if nothing in the context helps answer the question, reply with exactly {NOT_FOUND} and
nothing else — never reply with only a greeting, an introduction of yourself or an apology.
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
        r = requests.post(GEMINI_URL, headers=GEMINI_HEADERS, json=payload)
        if _retry_later(r, attempt):
            continue
        r.raise_for_status()
        return _gemini_text(r.json())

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
        r = requests.post(GEMINI_URL, headers=GEMINI_HEADERS, json=payload)
        if _retry_later(r, attempt):
            continue
        r.raise_for_status()
        return _gemini_text(r.json()).strip()
    return None


def summarise_conversation(messages: list, language: str = "id") -> dict:
    """
    Turn a chat conversation into a ticket subject + structured description.
    Called by Laravel (TicketController::create) when a villager opens the
    ticket form, to pre-fill the subject and description fields.

    `messages` is a list of dicts: [{"role": "user"|"assistant", "content": "..."}, ...]
    Returns {"subject": str | None, "summary": str}.
    Raises on failure (including after exhausting the 429-retry budget) — the
    caller decides how to degrade, same contract as every other endpoint here.
    """
    import json

    conversation = "\n".join(
        f"{'Warga' if m['role'] == 'user' else 'Sari'}: {m['content']}"
        for m in messages
    )

    lang_name = "Bahasa Indonesia" if language == "id" else "bahasa Inggris"

    prompt = f"""Anda adalah asisten helpdesk Desa Punggul. Berikut percakapan antara warga dan asisten AI (Sari).

Percakapan:
{conversation}

Berdasarkan percakapan di atas, buatlah:
1. "subject": Judul tiket yang singkat dan spesifik (maksimal 8 kata, dalam {lang_name})
2. "summary": Ringkasan jelas masalah yang dilaporkan (2-4 kalimat, dalam {lang_name})

Ketentuan summary:
- Sertakan masalah utama, lokasi jika disebutkan, dan tanda urgensi
- Tulis dari sudut pandang masalah warga
- Spesifik dan faktual — hanya yang disebutkan dalam percakapan
- Jangan sertakan jawaban chatbot atau penjelasan AI

Contoh subject yang baik: "Jalan rusak di Banjar Punggul", "Lampu jalan padam sejak 3 hari"
Contoh subject yang buruk: "Masalah", "Aduan warga"

Balas dalam format JSON saja: {{"subject": "...", "summary": "..."}}"""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 300,
            "responseMimeType": "application/json",
        },
    }

    for attempt in range(3):
        r = requests.post(GEMINI_URL, headers=GEMINI_HEADERS, json=payload, timeout=15)
        if _retry_later(r, attempt):
            continue
        r.raise_for_status()
        text = _gemini_text(r.json()).strip()
        # Strip ``` fences in case the model adds them anyway
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        data = json.loads(text)
        break
    else:
        raise RuntimeError("Gemini rate-limited after 3 retries")

    summary = (data.get("summary") or "").strip()
    if not summary:
        raise ValueError("Gemini returned no summary")

    # Subject is optional — Laravel falls back to the last user message
    subject = (data.get("subject") or "").strip().strip('"') or None

    return {"subject": subject, "summary": summary}


# ── AI reply generator (PIC) ──────────────────────────────────────────────────
SENTIMENTS = {
    # key: (English label, emoji)
    "sangat_marah": ("Very Angry",   "😠"),
    "kecewa":       ("Disappointed", "😟"),
    "netral":       ("Neutral",      "😐"),
    "sopan":        ("Polite",       "🙂"),
    "sangat_sopan": ("Very Polite",  "😊"),
}


def generate_ai_reply(ticket_description: str, category: str, priority: str,
                      resolution_note: str = "", language: str = "id") -> dict:
    """
    One Gemini call → sentiment of the villager's complaint + a reply draft
    for the PIC, tone-matched to that sentiment. Called by Laravel
    (PicTicketController::generateReply). Raises on failure.
    """
    import json

    if resolution_note.strip():
        resolution_note_section = (
            f"Catatan tindakan dari perangkat desa: {resolution_note.strip()}")
    else:
        resolution_note_section = (
            "Belum ada catatan tindakan — jelaskan bahwa pengaduan sedang "
            "ditindaklanjuti, tanpa mengarang tindakan yang spesifik.")

    if language == "en":
        en_instruction = ("3. Terjemahkan balasan ke Bahasa Inggris dan isi "
                          "field reply_en.")
    else:
        en_instruction = "3. Isi field reply_en dengan null."

    prompt = f"""Kamu adalah asisten helpdesk Desa Punggul yang membantu perangkat desa membalas pengaduan warga.

Analisis pengaduan berikut dan hasilkan balasan yang sesuai.

Pengaduan warga:
{ticket_description}

Kategori: {category}
Prioritas: {priority}
{resolution_note_section}

Tugas kamu:
1. Analisis sentimen/emosi warga:
   pilih salah satu: sangat_marah | kecewa | netral | sopan | sangat_sopan

2. Buat balasan profesional dalam Bahasa Indonesia yang:
   - Mengakui keluhan warga
   - Menjelaskan tindakan yang akan/sudah diambil
   - Disesuaikan dengan emosi warga:
     sangat_marah/kecewa → sangat empatik, gunakan kata-kata menenangkan
     netral → profesional dan informatif
     sopan/sangat_sopan → formal dan menghargai
   - Panjang: 3-5 kalimat
   - Gunakan bahasa Indonesia formal tapi hangat

{en_instruction}

Balas HANYA dalam format JSON ini:
{{
  "sentiment": "kecewa",
  "sentiment_label": "Disappointed",
  "sentiment_emoji": "😟",
  "reply_id": "<balasan dalam Bahasa Indonesia>",
  "reply_en": "<balasan dalam Bahasa Inggris atau null>",
  "tone_note": "Reply adjusted for disappointed tone"
}}"""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.6,
            "maxOutputTokens": 800,
            "responseMimeType": "application/json",
        },
    }

    # Short retry budget: Laravel gives up after 30s.
    for attempt in range(2):
        r = requests.post(GEMINI_URL, headers=GEMINI_HEADERS, json=payload, timeout=20)
        if _retry_later(r, attempt, rate_limit_wait=5):
            continue
        r.raise_for_status()
        text = _gemini_text(r.json()).strip()
        # Strip ``` fences in case the model adds them anyway
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        data = json.loads(text)
        break
    else:
        raise RuntimeError("Gemini rate-limited after 2 retries")

    if not data.get("reply_id"):
        raise ValueError("Gemini returned no reply_id")

    # Normalise sentiment so the frontend CSS class is always valid
    sentiment = data.get("sentiment")
    if sentiment not in SENTIMENTS:
        sentiment = "netral"
    label, emoji = SENTIMENTS[sentiment]

    return {
        "sentiment":       sentiment,
        "sentiment_label": label,
        "sentiment_emoji": emoji,
        "reply_id":        data["reply_id"].strip(),
        "reply_en":        (data.get("reply_en") or None) if language == "en" else None,
        "tone_note":       data.get("tone_note")
                           or f"Reply adjusted for {label.lower()} tone",
    }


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
    low = confidence < THRESHOLD
    answer = None
    if not low:
        answer = generate_answer(message, context)
        if _is_not_found(answer):
            # The documents looked relevant but don't hold the answer:
            # handle it like a low-confidence turn (DO3)
            print(f"  [ANSWER] not in the documents (retrieval {confidence}) → clarify / suggest report")
            confidence = min(confidence, NOT_FOUND_CONFIDENCE)
            low = True

    if low and attempt <= 3:
        clarification = get_clarification_question(message, context)
        return {
            "answer":         None,
            "confidence":     confidence,
            "suggest_ticket": False,
            "clarification":  clarification,
            "attempt":        attempt,
            "sources":        []
        }

    if low:   # 4th low-confidence turn in a row
        return {
            "answer":         "Maaf, saya tidak dapat menemukan jawaban yang tepat. Silakan ajukan tiket untuk bantuan lebih lanjut.",
            "confidence":     confidence,
            "suggest_ticket": True,
            "clarification":  None,
            "attempt":        attempt,
            "sources":        list(set(m.get("file_name", "unknown") for m in metas))
        }

    return {
        "answer":         answer,
        "confidence":     confidence,
        "suggest_ticket": False,
        "clarification":  None,
        "attempt":        attempt,
        "sources":        list(set(m.get("file_name", "unknown") for m in metas))
    }
