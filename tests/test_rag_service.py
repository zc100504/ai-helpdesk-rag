"""
Logic of services/rag_service.py — Sari's answers (coreference rewrite,
hybrid retrieval, confidence routing), the ticket summary and the PIC reply
draft. conftest.py swaps this module for a mock so main.py can be imported;
here the REAL file is loaded under another name, with Gemini (requests.post)
and the pgvector database functions replaced per test. Nothing reaches the
network or the database: an unexpected Gemini call fails the test.
"""
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "rag_service_under_test", Path(__file__).resolve().parent.parent / "services" / "rag_service.py")
rag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rag)


class FakeResponse:
    def __init__(self, status_code=200, text=None, body=None):
        self.status_code = status_code
        self._body = body if body is not None else {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class Gemini:
    """Queue of replies for requests.post; records every prompt it got."""
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []
        self.payloads = []
        self.urls = []
        self.headers = []

    def __call__(self, url, json=None, timeout=None, headers=None):
        assert self.replies, "unexpected Gemini call"
        self.urls.append(url)
        self.headers.append(headers)
        self.payloads.append(json)
        self.prompts.append(json["contents"][0]["parts"][0]["text"])
        reply = self.replies.pop(0)
        return reply if isinstance(reply, FakeResponse) else FakeResponse(text=reply)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Default: any Gemini call or retry sleep fails / is instant."""
    monkeypatch.setattr(rag.requests, "post", Gemini())
    monkeypatch.setattr(rag.time, "sleep", lambda s: None)
    rag.invalidate_bm25_index()
    yield
    rag.invalidate_bm25_index()


def gemini(monkeypatch, *replies) -> Gemini:
    fake = Gemini(*replies)
    monkeypatch.setattr(rag.requests, "post", fake)
    return fake


LONG = "saya ingin bertanya mengenai prosedur lengkap pembuatan kartu keluarga baru untuk keluarga yang baru menikah di desa punggul"


# ── Coreference gate (_needs_rewrite) ──────────────────────────────────────

@pytest.mark.parametrize("message,expected", [
    ("syaratnya apa saja?", True),                                   # short: always checked
    (LONG, False),                                                   # long and self-contained
    (LONG + " itu", True),                                           # pronoun
    (LONG.replace("saya ingin", "bagaimana dengan"), True),          # multi-word phrase
    ("dan " + LONG, True),                                           # starts with a continuation
], ids=["short", "self-contained", "pronoun", "phrase", "continuation"])
def test_rewrite_gate(message, expected):
    assert rag._needs_rewrite(message) is expected


def test_no_history_means_no_rewrite_call():
    assert rag.resolve_coreference("syaratnya apa saja?", []) == "syaratnya apa saja?"


def test_follow_up_question_is_rewritten_with_the_last_three_turns(monkeypatch):
    fake = gemini(monkeypatch, "Apa saja syarat membuat KTP?")
    history = [
        {"role": "user", "content": "turn lama yang tidak dipakai"},
        {"role": "user", "content": "Saya mau buat KTP"},
        {"role": "assistant", "content": "Bisa di kantor desa"},
        {"role": "user", "content": "Kapan buka?"},
    ]

    assert rag.resolve_coreference("syaratnya apa saja?", history) == "Apa saja syarat membuat KTP?"
    assert "Saya mau buat KTP" in fake.prompts[0]
    assert "turn lama" not in fake.prompts[0]


def test_rewrite_retries_after_rate_limit_and_falls_back_to_the_original(monkeypatch):
    history = [{"role": "user", "content": "Saya mau buat KTP"}]

    gemini(monkeypatch, FakeResponse(429), "Apa syarat KTP?")
    assert rag.resolve_coreference("syaratnya?", history) == "Apa syarat KTP?"

    gemini(monkeypatch, FakeResponse(429), FakeResponse(429), FakeResponse(429))
    assert rag.resolve_coreference("syaratnya?", history) == "syaratnya?"


# DO6 (live, 2026-11-11): the first message of a chat was "rewritten" by
# Gemini although there was nothing to resolve, and the rewrite came back
# cut off: "Bagaimana aturan pengelolaan sampah di Desa Punggul?" →
# "Bagaimana aturan" (score 0.795 → 0.478, so Sari didn't answer).

def test_first_message_of_a_chat_is_never_rewritten():
    # Laravel saves the message first, so the history holds only that message
    msg = "Bagaimana aturan pengelolaan sampah di Desa Punggul?"   # offline: a Gemini call would fail
    assert rag.resolve_coreference(msg, [{"role": "user", "content": msg}]) == msg


def test_a_cut_off_rewrite_is_ignored(monkeypatch):
    gemini(monkeypatch, "Bagaimana aturan")
    history = [{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "Halo, ada yang bisa dibantu?"},
               {"role": "user", "content": "Bagaimana aturan pengelolaan sampah di Desa Punggul?"}]

    assert rag.resolve_coreference("Bagaimana aturan pengelolaan sampah di Desa Punggul?", history) \
        == "Bagaimana aturan pengelolaan sampah di Desa Punggul?"


def test_a_short_reply_can_still_be_expanded(monkeypatch):
    gemini(monkeypatch, "Tolong cek got yang tersumbat di Banjar Tengah")
    history = [{"role": "user", "content": "Got di depan rumah saya tersumbat"},
               {"role": "assistant", "content": "Di mana lokasinya?"},
               {"role": "user", "content": "Banjar Tengah"}]

    assert rag.resolve_coreference("Got di depan rumah saya tersumbat Banjar Tengah", history) \
        == "Tolong cek got yang tersumbat di Banjar Tengah"


def test_gemini_text_split_over_several_parts_is_read_whole():
    body = {"candidates": [{"content": {"parts": [
        {"text": "Bagaimana aturan "}, {"text": "pengelolaan sampah?"}, {"thought": True, "text": "(thinking)"}]}}]}

    assert rag._gemini_text(body) == "Bagaimana aturan pengelolaan sampah?"


# ── Language + RRF helpers ─────────────────────────────────────────────────

@pytest.mark.parametrize("text,lang", [
    ("Bagaimana cara membuat KTP?", "id"),
    ("Jam berapa kantor desa buka", "id"),          # was "en" before the fix (P1)
    ("Kantor desa buka hari Sabtu?", "id"),         # no marker words at all → default id
    ("KTP?", "id"),
    ("Lampu jalan mati sudah 3 hari", "id"),
    ("saya butuh surat", "id"),
    ("How do I get an ID card?", "en"),
    ("When does the village office open?", "en"),
    ("Where can I report a broken street light", "en"),
    ("how to buat KTP", "en"),                      # mostly English words
])
def test_language_detection(text, lang):
    assert rag._detect_language(text) == lang


def test_a_tie_between_languages_counts_as_indonesian():
    assert rag._detect_language("saya need") == "id"


def test_rrf_score_rewards_higher_ranks():
    assert rag._rrf_score(1) > rag._rrf_score(2) > rag._rrf_score(rag.RETRIEVE_N + 1)
    assert rag._rrf_score(0) == 1 / rag.RRF_K


# ── Hybrid retrieval ───────────────────────────────────────────────────────

DOCS = {
    "ktp": "syarat membuat ktp elektronik di desa punggul",
    "kk": "syarat membuat kartu keluarga baru",
    "jam": "jam layanan kantor desa senin sampai jumat",
    "sampah": "jadwal pengangkutan sampah setiap rabu",
}


@pytest.fixture
def knowledge_base(monkeypatch):
    """Four chunks; vector search returns ids in the order a test sets."""
    kb = {"vector": [("jam", 0.30), ("ktp", 0.45)]}
    meta = lambda i: {"file_name": f"{i}.pdf"}

    monkeypatch.setattr(rag, "get_embedding", lambda text: [0.1, 0.2])
    monkeypatch.setattr(rag, "count_chunks", lambda: len(DOCS))
    monkeypatch.setattr(rag, "get_all_chunks", lambda: {"ids": list(DOCS), "documents": list(DOCS.values())})
    monkeypatch.setattr(rag, "query_chunks", lambda emb, n: {
        "ids": [[i for i, _ in kb["vector"]]],
        "documents": [[DOCS[i] for i, _ in kb["vector"]]],
        "distances": [[d for _, d in kb["vector"]]],
        "metadatas": [[meta(i) for i, _ in kb["vector"]]],
    })
    monkeypatch.setattr(rag, "get_chunks_by_ids", lambda ids: {
        "ids": ids, "documents": [DOCS[i] for i in ids], "metadatas": [meta(i) for i in ids],
    })
    return kb


def test_confidence_comes_from_the_closest_vector_match(knowledge_base):
    _, _, confidence = rag.hybrid_retrieve("jam layanan kantor desa")

    assert confidence == 0.7   # 1 - 0.30


def test_keyword_matches_are_added_even_when_vector_search_missed_them(knowledge_base):
    docs, metas, _ = rag.hybrid_retrieve("syarat untuk membuat kartu keluarga")   # Indonesian

    assert len(docs) == min(rag.FINAL_N, len(DOCS))   # the 4-chunk KB is smaller than FINAL_N
    assert DOCS["kk"] in docs   # only BM25 found it
    assert {"file_name": "kk.pdf"} in metas


def test_the_llm_gets_at_most_final_n_chunks(knowledge_base, monkeypatch):
    monkeypatch.setattr(rag, "FINAL_N", 2)

    docs, metas, _ = rag.hybrid_retrieve("syarat untuk membuat kartu keluarga")

    assert len(docs) == len(metas) == 2


def test_six_chunks_go_to_the_llm():
    # Raised from 3 on 2026-11-29: the answer passage often fused at rank 5-6
    # (test-results P6, faq-fresh-set-2026-11-29.json)
    assert rag.FINAL_N == 6


def test_english_queries_lean_on_vector_search(knowledge_base):
    # Same keyword overlap with "kk"; vector search ranks jam, ktp first
    knowledge_base["vector"] = [("jam", 0.30), ("ktp", 0.45), ("sampah", 0.6)]

    docs, _, _ = rag.hybrid_retrieve("how do I get a kartu keluarga baru")   # English

    assert docs[0] == DOCS["jam"]


def test_bm25_index_is_built_once_and_rebuilt_after_invalidation(knowledge_base, monkeypatch):
    builds = []
    monkeypatch.setattr(rag, "get_all_chunks",
                        lambda: builds.append(1) or {"ids": list(DOCS), "documents": list(DOCS.values())})

    rag.get_bm25_index()
    rag.get_bm25_index()
    rag.invalidate_bm25_index()
    rag.get_bm25_index()

    assert len(builds) == 2


def test_empty_knowledge_base_gives_an_empty_index(monkeypatch):
    monkeypatch.setattr(rag, "count_chunks", lambda: 0)

    _, ids = rag.get_bm25_index()

    assert ids == []


# ── Answer routing (query_knowledge_base) ──────────────────────────────────

@pytest.fixture
def pipeline(monkeypatch):
    """Retrieval returns state['confidence']; Gemini answer/clarification stubbed."""
    state = {"confidence": 0.9, "answered": [], "clarified": [], "answer": "Jawaban Sari"}
    monkeypatch.setattr(rag, "resolve_coreference", lambda m, h: m)
    monkeypatch.setattr(rag, "hybrid_retrieve", lambda m: (
        ["dok 1", "dok 2"], [{"file_name": "a.pdf"}, {"file_name": "a.pdf"}, {}], state["confidence"]))
    monkeypatch.setattr(rag, "generate_answer",
                        lambda q, c: state["answered"].append((q, c)) or state["answer"])
    monkeypatch.setattr(rag, "get_clarification_question",
                        lambda q, c: state["clarified"].append(q) or "Maksudnya surat apa?")
    return state


def test_confident_answer_lists_its_sources_once(pipeline):
    r = rag.query_knowledge_base("Jam buka kantor?", attempt=1)

    assert r["answer"] == "Jawaban Sari"
    assert r["suggest_ticket"] is False
    assert r["clarification"] is None
    assert sorted(r["sources"]) == ["a.pdf", "unknown"]
    assert pipeline["answered"] == [("Jam buka kantor?", "dok 1\n\n---\n\ndok 2")]


def test_exactly_at_the_threshold_counts_as_confident(pipeline):
    pipeline["confidence"] = rag.THRESHOLD

    assert rag.query_knowledge_base("Jam buka?", attempt=1)["answer"] == "Jawaban Sari"


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_low_confidence_asks_a_clarifying_question_first(pipeline, attempt):
    pipeline["confidence"] = 0.4

    r = rag.query_knowledge_base("surat?", attempt=attempt)

    assert r["answer"] is None
    assert r["clarification"] == "Maksudnya surat apa?"
    assert r["suggest_ticket"] is False
    assert r["sources"] == []
    assert pipeline["answered"] == []


def test_fourth_low_confidence_attempt_suggests_a_report(pipeline):
    pipeline["confidence"] = 0.4

    r = rag.query_knowledge_base("surat?", attempt=4)

    assert r["suggest_ticket"] is True
    assert "tiket" in r["answer"]
    assert r["clarification"] is None
    assert pipeline["clarified"] == [] and pipeline["answered"] == []


# DO3: documents that look relevant (score ≥ 0.65) but don't hold the answer.
# Sari used to "answer" with an apology, which reset the low-confidence
# streak — the villager never got the report suggestion.

@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_answer_not_in_the_documents_asks_a_clarifying_question(pipeline, attempt):
    pipeline["confidence"], pipeline["answer"] = 0.66, "NOT_FOUND"

    r = rag.query_knowledge_base("Got di depan rumah saya tersumbat", attempt=attempt)

    assert r["answer"] is None
    assert r["clarification"] == "Maksudnya surat apa?"
    assert r["suggest_ticket"] is False
    assert r["confidence"] < rag.THRESHOLD     # Laravel keeps counting the streak


def test_answer_not_in_the_documents_on_the_fourth_turn_suggests_a_report(pipeline):
    pipeline["confidence"], pipeline["answer"] = 0.66, "NOT_FOUND"

    r = rag.query_knowledge_base("Iya, mohon segera dicek petugas.", attempt=4)

    assert r["suggest_ticket"] is True
    assert "tiket" in r["answer"]
    assert r["confidence"] < rag.THRESHOLD


@pytest.mark.parametrize("reply", ["NOT_FOUND", "NOT_FOUND.", "  not_found\n", "`NOT_FOUND`"])
def test_the_not_found_marker_is_recognised_in_any_form(pipeline, reply):
    pipeline["answer"] = reply

    assert rag.query_knowledge_base("Got tersumbat", attempt=1)["clarification"] is not None


def test_a_real_answer_is_still_returned_unchanged(pipeline):
    pipeline["confidence"] = 0.66

    r = rag.query_knowledge_base("Jam buka kantor?", attempt=1)

    assert r["answer"] == "Jawaban Sari"
    assert r["confidence"] == 0.66
    assert pipeline["clarified"] == []


def test_the_answer_prompt_asks_for_the_not_found_marker(monkeypatch):
    fake = gemini(monkeypatch, "Kantor buka jam 8.")

    rag.generate_answer("Kapan kantor desa buka?", "konteks")

    assert "reply with exactly NOT_FOUND" in fake.prompts[0]
    assert "even if\nit is only part of the answer" in fake.prompts[0]   # partial answers stay answers


def test_villager_sees_their_own_wording_not_the_rewrite(pipeline, monkeypatch):
    seen = []
    monkeypatch.setattr(rag, "resolve_coreference", lambda m, h: "Apa syarat membuat KTP?")
    monkeypatch.setattr(rag, "hybrid_retrieve", lambda m: seen.append(m) or (["dok"], [{}], 0.9))

    rag.query_knowledge_base("syaratnya?", conversation_history=[{"role": "user", "content": "KTP"}])

    assert seen == ["Apa syarat membuat KTP?"]                # retrieval uses the rewrite
    assert pipeline["answered"][0][0] == "syaratnya?"         # the answer prompt uses the original


# ── English questions: search in Indonesian, answer in English (2026-11-22) ──

def test_english_question_is_searched_in_indonesian_and_answered_from_the_original(pipeline, monkeypatch):
    seen = []
    monkeypatch.setattr(rag, "hybrid_retrieve", lambda m: seen.append(m) or (["dok"], [{}], 0.9))
    fake = gemini(monkeypatch, '"Bagaimana cara mendapatkan surat keterangan domisili?"')

    r = rag.query_knowledge_base("How do I get a certificate of domicile?", attempt=1)

    assert seen == ["Bagaimana cara mendapatkan surat keterangan domisili?"]   # quotes stripped
    assert pipeline["answered"][0][0] == "How do I get a certificate of domicile?"
    assert r["answer"] == "Jawaban Sari"
    assert "Bahasa Indonesia" in fake.prompts[0] and "How do I get a certificate" in fake.prompts[0]


def test_indonesian_question_costs_no_translation_call(pipeline, monkeypatch):
    seen = []
    monkeypatch.setattr(rag, "hybrid_retrieve", lambda m: seen.append(m) or (["dok"], [{}], 0.9))

    rag.query_knowledge_base("Bagaimana cara membuat surat domisili?", attempt=1)   # offline Gemini: any call fails

    assert seen == ["Bagaimana cara membuat surat domisili?"]


def test_a_busy_translation_falls_back_to_searching_in_english(pipeline, monkeypatch):
    seen = []
    monkeypatch.setattr(rag, "hybrid_retrieve", lambda m: seen.append(m) or (["dok"], [{}], 0.9))
    gemini(monkeypatch, FakeResponse(429), FakeResponse(429))

    r = rag.query_knowledge_base("How is waste managed in the village?", attempt=1)

    assert seen == ["How is waste managed in the village?"]
    assert r["answer"] == "Jawaban Sari"            # the villager still gets an answer


def test_an_empty_translation_keeps_the_english_question(monkeypatch):
    gemini(monkeypatch, "   ")

    assert rag.translate_for_retrieval("What is the wifi password?") == "What is the wifi password?"


def test_report_suggestion_is_in_english_for_an_english_chat(pipeline, monkeypatch):
    pipeline["confidence"] = 0.4
    gemini(monkeypatch, "Di mana saya bisa menyewa skuter?")

    r = rag.query_knowledge_base("Where can I rent a scooter near the village?", attempt=4)

    assert r["suggest_ticket"] is True
    assert r["answer"].startswith("Sorry, I could not find the right answer.")


def test_clarifying_question_follows_the_villagers_language(monkeypatch):
    # Live check 2026-11-22: English questions got Indonesian clarifications
    fake = gemini(monkeypatch, "Which street is the light on?", "Di jalan mana lampunya?")

    rag.get_clarification_question("How do I report a broken street light?", "konteks")
    rag.get_clarification_question("Lampu jalan di depan rumah saya mati", "konteks")

    assert fake.prompts[0].startswith("Write the question in English only.")
    assert fake.prompts[1].startswith("Tulis pertanyaannya dalam Bahasa Indonesia.")


# ── Answer generation ──────────────────────────────────────────────────────

def test_english_question_gets_an_english_only_instruction(monkeypatch):
    fake = gemini(monkeypatch, "The office opens at 8.")

    assert rag.generate_answer("When does the office open", "konteks") == "The office opens at 8."
    assert "respond in English only" in fake.prompts[0]


def test_indonesian_question_is_answered_in_indonesian(monkeypatch):
    fake = gemini(monkeypatch, "Kantor buka jam 8.")

    rag.generate_answer("Kapan kantor desa buka?", "konteks")

    assert fake.prompts[0].startswith("Respond in Bahasa Indonesia.")


@pytest.mark.parametrize("question", ["Jam berapa kantor desa buka", "Kantor desa buka hari Sabtu?"])
def test_indonesian_question_without_common_function_words_is_not_answered_in_english(monkeypatch, question):
    # Regression for observation P1: these used to get "respond in English only"
    fake = gemini(monkeypatch, "Kantor buka jam 8.")

    rag.generate_answer(question, "konteks")

    assert fake.prompts[0].startswith("Respond in Bahasa Indonesia.")
    assert "English only" not in fake.prompts[0]


def test_indonesian_query_without_function_words_keeps_full_keyword_weight(knowledge_base, capsys):
    rag.hybrid_retrieve("Jam layanan kantor desa")

    assert "query_lang=id bm25_weight=1.0" in capsys.readouterr().out


def test_answer_after_three_rate_limits_is_a_polite_busy_message(pipeline, monkeypatch):
    # The answer step gives up (GeminiBusy); the chat turns it into the busy reply
    monkeypatch.setattr(rag, "generate_answer", lambda q, c: (_ for _ in ()).throw(rag.GeminiBusy("429")))

    r = rag.query_knowledge_base("Kapan kantor buka?", attempt=1)

    assert "sibuk" in r["answer"]


# ── API key handling (DO5) ─────────────────────────────────────────────────

def test_the_answer_model_is_a_setting_and_the_embedding_model_is_not(monkeypatch):
    """DO8: each Gemini model has its own free daily quota, so the answer model
    can be switched with GEMINI_MODEL. The embedding model must stay fixed —
    the stored knowledge-base vectors were made with it."""
    def load(env):
        for k, v in env.items():
            monkeypatch.setenv(k, v) if v is not None else monkeypatch.delenv(k, raising=False)
        spec = importlib.util.spec_from_file_location(
            "rag_model_check", Path(__file__).resolve().parent.parent / "services" / "rag_service.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    default = load({"GEMINI_MODEL": None})
    assert "/models/gemini-3.5-flash-lite:generateContent" in default.GEMINI_URL

    switched = load({"GEMINI_MODEL": "gemini-3.5-flash"})
    assert "/models/gemini-3.5-flash:generateContent" in switched.GEMINI_URL
    assert switched.EMBED_URL == default.EMBED_URL
    assert "gemini-embedding-2-preview" in switched.EMBED_URL


def test_thinking_is_off_by_default_and_only_sent_to_the_answer_model(monkeypatch):
    sent = []
    monkeypatch.setattr(rag.requests, "post", lambda url, json=None, timeout=None, headers=None:
                        sent.append((url, json)) or FakeResponse(text="ok", body={
                            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                            "embedding": {"values": [0.1]}}))

    monkeypatch.setattr(rag, "GEMINI_THINKING", "")
    rag.generate_answer("Kapan kantor buka?", "konteks")
    assert "thinkingConfig" not in sent[-1][1].get("generationConfig", {})

    monkeypatch.setattr(rag, "GEMINI_THINKING", "minimal")
    rag.generate_answer("Kapan kantor buka?", "konteks")
    assert sent[-1][1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}

    rag.get_embedding("lampu jalan mati")                      # embedding call: never
    assert "generationConfig" not in sent[-1][1]


def test_thinking_keeps_the_existing_generation_settings(monkeypatch):
    monkeypatch.setattr(rag, "GEMINI_THINKING", "minimal")
    out = rag._with_thinking({"contents": [], "generationConfig": {"temperature": 0.3,
                                                                    "responseMimeType": "application/json"}})
    assert out["generationConfig"] == {"temperature": 0.3, "responseMimeType": "application/json",
                                       "thinkingConfig": {"thinkingLevel": "minimal"}}


def test_gemini_urls_carry_no_api_key():
    """The key must not be in a URL: URLs end up in error messages and logs."""
    for url in (rag.GEMINI_URL, rag.EMBED_URL):
        assert "key=" not in url
        assert url.startswith("https://generativelanguage.googleapis.com/")


def test_gemini_calls_send_the_key_in_a_header(monkeypatch):
    monkeypatch.setattr(rag, "GEMINI_HEADERS", {"x-goog-api-key": "test-secret-key"})
    fake = gemini(monkeypatch, "Kantor buka jam 8.")

    rag.generate_answer("Kapan kantor desa buka?", "konteks")

    assert fake.headers[0] == {"x-goog-api-key": "test-secret-key"}
    assert "test-secret-key" not in fake.urls[0]


def test_a_gemini_error_message_does_not_contain_the_key(monkeypatch):
    """Reproduces DO5: a failing Gemini call used to print the URL with the key."""
    monkeypatch.setattr(rag, "GEMINI_HEADERS", {"x-goog-api-key": "test-secret-key"})

    def failing_post(url, json=None, timeout=None, headers=None):
        raise RuntimeError(f"503 Server Error: Service Unavailable for url: {url}")

    monkeypatch.setattr(rag.requests, "post", failing_post)
    with pytest.raises(RuntimeError) as err:
        rag.get_embedding("lampu jalan mati")
    assert "test-secret-key" not in str(err.value)


# ── Gemini briefly overloaded (DO4) ────────────────────────────────────────

@pytest.fixture
def waits(monkeypatch):
    """Records every retry wait instead of sleeping."""
    seen = []
    monkeypatch.setattr(rag.time, "sleep", seen.append)
    return seen


def test_a_503_from_gemini_is_retried_and_the_villager_gets_an_answer(monkeypatch, waits):
    fake = gemini(monkeypatch, FakeResponse(503), "Kantor buka jam 8.")

    assert rag.generate_answer("Kapan kantor desa buka?", "konteks") == "Kantor buka jam 8."
    assert len(fake.prompts) == 2
    assert waits and max(waits) < 5      # short: Laravel stops waiting after 30 s


def test_rate_limit_waits_are_short_and_still_longer_than_an_overload(monkeypatch, waits):
    # DO7: was 10 + 20 + 30 s, which outlasted Laravel's 30 s timeout
    gemini(monkeypatch, FakeResponse(429), FakeResponse(429), "Kantor buka jam 8.")

    rag.generate_answer("Kapan kantor desa buka?", "konteks")

    assert waits == [2, 4]


def test_gemini_down_for_every_retry_gives_the_busy_message_not_an_error(monkeypatch, waits):
    gemini(monkeypatch, FakeResponse(503), FakeResponse(503), FakeResponse(503))
    monkeypatch.setattr(rag, "resolve_coreference", lambda m, h: m)
    monkeypatch.setattr(rag, "hybrid_retrieve", lambda m: (["dok"], [{}], 0.9))

    r = rag.query_knowledge_base("Kapan kantor desa buka?", attempt=1)

    assert "sibuk" in r["answer"]
    assert r["suggest_ticket"] is False


# ── DO7: a chat reply never outlasts Laravel's 30 s timeout ────────────────

class Clock:
    """Fake time: sleep() moves monotonic() forward instead of waiting."""
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(rag.time, "monotonic", c.monotonic)
    monkeypatch.setattr(rag.time, "sleep", c.sleep)
    return c


def test_no_wait_after_the_last_try(monkeypatch, clock):
    gemini(monkeypatch, FakeResponse(429), FakeResponse(429), FakeResponse(429))

    with pytest.raises(rag.GeminiBusy):
        rag.generate_answer("Kapan kantor desa buka?", "konteks")
    assert clock.slept == [2, 4]          # not 2, 4 and then another wait


def test_a_rate_limited_chat_turn_answers_busy_within_the_budget(monkeypatch, clock):
    """Every Gemini call rate-limited: the villager gets the busy reply, and
    the waits stay well inside Laravel's 30 s (before DO7: over 2 minutes)."""
    monkeypatch.setattr(rag.requests, "post",
                        lambda url, json=None, timeout=None, headers=None: FakeResponse(429))
    start = clock.now

    r = rag.query_knowledge_base("Got di depan rumah saya tersumbat", attempt=2,
                                 conversation_history=[{"role": "user", "content": "Halo"},
                                                       {"role": "user", "content": "Got di depan rumah saya tersumbat"}])

    assert r["answer"] == rag.BUSY_MESSAGE
    assert clock.now - start <= rag.CHAT_BUDGET_S < 30


def test_a_busy_turn_has_no_confidence_so_it_does_not_count_towards_a_report(pipeline, monkeypatch):
    monkeypatch.setattr(rag, "generate_answer", lambda q, c: (_ for _ in ()).throw(rag.GeminiBusy("503")))

    r = rag.query_knowledge_base("Kapan kantor buka?", attempt=3)

    assert r["confidence"] is None        # Laravel's streak skips NULL confidence
    assert r["suggest_ticket"] is False and r["clarification"] is None


def test_the_budget_stops_retries_that_would_run_out_of_time(monkeypatch, clock):
    gemini(monkeypatch, FakeResponse(429), FakeResponse(429), "Kantor buka jam 8.")

    with rag._time_budget(3):             # 2 s fits, then 2 + 4 > 3 s → give up
        with pytest.raises(rag.GeminiBusy):
            rag.generate_answer("Kapan kantor desa buka?", "konteks")
    assert clock.slept == [2]


def test_a_slow_gemini_becomes_the_busy_reply_instead_of_hanging(monkeypatch, clock):
    """Seen in the DO7 burst: one Gemini reply took 39 s with no retry, because
    the chat calls had no timeout. Every call now has one, taken from what is
    left of the budget, and a timeout counts as busy."""
    seen = []

    def slow(url, json=None, timeout=None, headers=None):
        seen.append(timeout)
        raise rag.requests.Timeout("read timed out")

    monkeypatch.setattr(rag.requests, "post", slow)
    monkeypatch.setattr(rag, "resolve_coreference", lambda m, h: m)

    r = rag.query_knowledge_base("Kapan kantor desa buka?", attempt=1)

    assert r["answer"] == rag.BUSY_MESSAGE
    assert seen and all(t is not None and t <= rag.CHAT_BUDGET_S for t in seen)


def test_no_gemini_call_starts_once_the_budget_is_used_up(monkeypatch, clock):
    calls = []
    monkeypatch.setattr(rag.requests, "post", lambda *a, **k: calls.append(1))

    with rag._time_budget(5):
        clock.now += 5
        with pytest.raises(rag.GeminiBusy):
            rag.get_embedding("lampu jalan mati")
    assert calls == []


def test_a_busy_rewrite_falls_back_to_the_villagers_own_words(monkeypatch, clock):
    gemini(monkeypatch, FakeResponse(429), FakeResponse(429), FakeResponse(429))
    history = [{"role": "user", "content": "Saya mau buat KTP"}]

    assert rag.resolve_coreference("syaratnya?", history) == "syaratnya?"


def test_a_real_error_is_not_retried(monkeypatch, waits):
    fake = gemini(monkeypatch, FakeResponse(400))

    with pytest.raises(RuntimeError):
        rag.generate_answer("Kapan kantor desa buka?", "konteks")
    assert len(fake.prompts) == 1 and waits == []


def test_embedding_retries_an_overload(monkeypatch, waits):
    replies = [FakeResponse(503), FakeResponse(body={"embedding": {"values": [0.1, 0.2]}})]
    monkeypatch.setattr(rag.requests, "post", lambda url, json=None, timeout=None, headers=None: replies.pop(0))

    assert rag.get_embedding("lampu jalan mati") == [0.1, 0.2]
    assert len(waits) == 1


def test_embedding_gives_up_after_three_overloads(monkeypatch, waits):
    replies = [FakeResponse(503)] * 3
    monkeypatch.setattr(rag.requests, "post", lambda url, json=None, timeout=None, headers=None: replies.pop(0))

    with pytest.raises(RuntimeError):
        rag.get_embedding("lampu jalan mati")
    assert len(waits) == 2               # no pointless wait after the last try


# ── Ticket summary (/summarise) ────────────────────────────────────────────

CHAT = [{"role": "user", "content": "Lampu jalan di banjar mati"},
        {"role": "assistant", "content": "Silakan buat laporan"}]


def test_summary_and_subject_come_from_geminis_json(monkeypatch):
    fake = gemini(monkeypatch, json.dumps({"subject": "Lampu jalan banjar mati", "summary": " Warga melaporkan lampu mati. "}))

    assert rag.summarise_conversation(CHAT) == {"subject": "Lampu jalan banjar mati", "summary": "Warga melaporkan lampu mati."}
    assert "Warga: Lampu jalan di banjar mati" in fake.prompts[0]
    assert "Sari: Silakan buat laporan" in fake.prompts[0]
    assert "Bahasa Indonesia" in fake.prompts[0]
    assert fake.payloads[0]["generationConfig"]["responseMimeType"] == "application/json"


def test_summary_survives_code_fences(monkeypatch):
    gemini(monkeypatch, '```json\n{"subject": "Jalan rusak", "summary": "Jalan berlubang."}\n```')

    assert rag.summarise_conversation(CHAT)["subject"] == "Jalan rusak"


@pytest.mark.parametrize("subject", ["", None, '""'])
def test_missing_subject_is_none_so_laravel_uses_its_fallback(monkeypatch, subject):
    gemini(monkeypatch, json.dumps({"subject": subject, "summary": "Jalan berlubang."}))

    assert rag.summarise_conversation(CHAT)["subject"] is None


def test_summary_without_text_is_an_error(monkeypatch):
    gemini(monkeypatch, json.dumps({"subject": "Judul", "summary": "  "}))

    with pytest.raises(ValueError):
        rag.summarise_conversation(CHAT)


def test_summary_gives_up_after_three_rate_limits(monkeypatch):
    gemini(monkeypatch, FakeResponse(429), FakeResponse(429), FakeResponse(429))

    with pytest.raises(RuntimeError):
        rag.summarise_conversation(CHAT)


def test_summary_rejects_a_non_json_reply(monkeypatch):
    gemini(monkeypatch, "Maaf, saya tidak bisa.")

    with pytest.raises(json.JSONDecodeError):
        rag.summarise_conversation(CHAT)


# ── PIC reply draft (/ai-reply) ────────────────────────────────────────────

def reply_json(**fields):
    return json.dumps({"sentiment": "kecewa", "reply_id": " Mohon maaf atas ketidaknyamanannya. ",
                       "reply_en": "We apologise.", "tone_note": "Empati", **fields})


def test_reply_draft_with_sentiment_label_and_emoji(monkeypatch):
    gemini(monkeypatch, reply_json())

    r = rag.generate_ai_reply("Lampu mati 3 hari!", "Infrastruktur", "tinggi")

    assert r["sentiment"] == "kecewa"
    assert (r["sentiment_label"], r["sentiment_emoji"]) == rag.SENTIMENTS["kecewa"]
    assert r["reply_id"] == "Mohon maaf atas ketidaknyamanannya."
    assert r["reply_en"] is None   # only filled for English tickets


def test_english_ticket_also_gets_an_english_reply(monkeypatch):
    fake = gemini(monkeypatch, reply_json())

    r = rag.generate_ai_reply("Light is broken", "Infrastruktur", "sedang", language="en")

    assert r["reply_en"] == "We apologise."
    assert "reply_en" in fake.prompts[0] and "Bahasa Inggris" in fake.prompts[0]


def test_unknown_sentiment_falls_back_to_neutral(monkeypatch):
    gemini(monkeypatch, reply_json(sentiment="marah_sekali"))

    r = rag.generate_ai_reply("Lampu mati", "Infrastruktur", "sedang")

    assert r["sentiment"] == "netral"
    assert r["sentiment_label"] == "Neutral"


def test_resolution_note_is_given_to_gemini_when_present(monkeypatch):
    fake = gemini(monkeypatch, reply_json(), reply_json())

    rag.generate_ai_reply("Lampu mati", "Infrastruktur", "sedang", resolution_note="Lampu sudah diganti")
    rag.generate_ai_reply("Lampu mati", "Infrastruktur", "sedang")

    assert "Catatan tindakan dari perangkat desa: Lampu sudah diganti" in fake.prompts[0]
    assert "tanpa mengarang tindakan" in fake.prompts[1]


def test_reply_without_text_is_an_error(monkeypatch):
    gemini(monkeypatch, reply_json(reply_id=""))

    with pytest.raises(ValueError):
        rag.generate_ai_reply("Lampu mati", "Infrastruktur", "sedang")


def test_reply_gives_up_after_two_rate_limits(monkeypatch):
    gemini(monkeypatch, FakeResponse(429), FakeResponse(429))

    with pytest.raises(RuntimeError):
        rag.generate_ai_reply("Lampu mati", "Infrastruktur", "sedang")


def test_missing_tone_note_gets_a_default(monkeypatch):
    gemini(monkeypatch, reply_json(tone_note=None, sentiment="sopan"))

    assert rag.generate_ai_reply("Terima kasih", "Umum", "rendah")["tone_note"] == "Reply adjusted for polite tone"
