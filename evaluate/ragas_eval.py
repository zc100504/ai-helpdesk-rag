"""
RAGAS evaluation for the Helpdesk RAG pipeline.
Uses 14 Category-1/2 test cases with known ground truths.

Run from the project root:
    python evaluate/ragas_eval.py

Outputs:
    evaluate/ragas_results.json         — overall metric scores
    evaluate/ragas_per_question.csv     — per-question breakdown
"""

import os
import sys
import json
import time

# Allow imports from project root regardless of where the script is invoked from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

from google import genai
from ragas import evaluate
from ragas.llms import llm_factory
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

from services.rag_service import hybrid_retrieve, generate_answer, get_clarification_question, THRESHOLD

import threading
import asyncio
from ragas.llms.base import InstructorBaseRagasLLM

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EVAL_LLM_MODEL = "gemini-3.5-flash-lite"

# ── RAGAS native Gemini setup (0.4.x) ────────────────────────────────────────
# llm_factory is the non-deprecated LLM path in RAGAS 0.4.3. RAGAS's own
# GoogleEmbeddings is missing embed_query() in this version, so embeddings go
# through langchain-google-genai + LangchainEmbeddingsWrapper instead.


class RateLimitedLLM(InstructorBaseRagasLLM):
    """
    Subclasses InstructorBaseRagasLLM so RAGAS isinstance()
    checks pass correctly. Enforces a minimum gap between
    every generate/agenerate call to avoid 429 rate limits.
    """
    def __init__(self, llm: InstructorBaseRagasLLM,
                 min_gap_seconds: float = 5.0):
        # Do not call super().__init__() — we delegate
        # everything to the wrapped llm via __getattr__
        object.__setattr__(self, '_llm', llm)
        object.__setattr__(self, '_min_gap', min_gap_seconds)
        object.__setattr__(self, '_lock', threading.Lock())
        object.__setattr__(self, '_last_call', 0.0)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_llm'), name)

    def __setattr__(self, name, value):
        if name in ('_llm', '_min_gap', '_lock', '_last_call'):
            object.__setattr__(self, name, value)
        else:
            setattr(self._llm, name, value)

    def _wait(self):
        lock = object.__getattribute__(self, '_lock')
        min_gap = object.__getattribute__(self, '_min_gap')
        with lock:
            last = object.__getattribute__(self, '_last_call')
            now = time.time()
            elapsed = now - last
            if elapsed < min_gap:
                time.sleep(min_gap - elapsed)
            object.__setattr__(self, '_last_call', time.time())

    def generate(self, prompt: str, response_model):
        self._wait()
        return self._llm.generate(prompt, response_model)

    async def agenerate(self, prompt: str, response_model):
        self._wait()
        return await self._llm.agenerate(prompt, response_model)

    @property
    def is_async(self):
        return self._llm.is_async


genai_client = genai.Client(api_key=GEMINI_API_KEY)

ragas_llm    = llm_factory(EVAL_LLM_MODEL, provider="google", client=genai_client)
ragas_llm    = RateLimitedLLM(ragas_llm, min_gap_seconds=5.0)
lc_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2-preview",
    google_api_key=GEMINI_API_KEY,
)
ragas_embeddings = LangchainEmbeddingsWrapper(lc_embeddings)

# ── Metrics ───────────────────────────────────────────────────────────────────
# RAGAS 0.4.x: instantiate with no args, then assign llm/embeddings as attributes.
# Importing from ragas.metrics (not ragas.metrics.collections) avoids the
# constructor TypeError from the deeper collection modules.

faithfulness_metric             = Faithfulness()
relevancy_metric                = AnswerRelevancy()
precision_metric                = ContextPrecision()
recall_metric                   = ContextRecall()

faithfulness_metric.llm         = ragas_llm
relevancy_metric.llm            = ragas_llm
relevancy_metric.embeddings     = ragas_embeddings
precision_metric.llm            = ragas_llm
recall_metric.llm               = ragas_llm

metrics = [faithfulness_metric, relevancy_metric, precision_metric, recall_metric]

# ── Test cases (Category 1 & 2 — known correct answers only) ─────────────────

TEST_CASES = [
    {
        "question":     "berapa nomor telepon untuk melakukan pengaduan di Desa Punggul?",
        "ground_truth": "Nomor telepon untuk pengaduan di Desa Punggul adalah 036117993304.",
    },
    {
        "question":     "apa email PPID Desa Punggul?",
        "ground_truth": "Email PPID Desa Punggul adalah ppidpungguljaya@gmail.com.",
    },
    {
        "question":     "apa website resmi Desa Punggul?",
        "ground_truth": "Website resmi Desa Punggul adalah www.smartvillagepunggul.web.id.",
    },
    {
        "question":     "siapa atasan PPID Desa Punggul?",
        "ground_truth": "Atasan PPID Desa Punggul adalah Kadek Sukarma, SM.",
    },
    {
        "question":     "berapa nomor surat keputusan Kesenian Adat Antikorupsi?",
        "ground_truth": "Nomor surat keputusan adalah 200.1.4.4/31/B Adat/Pgl/2025.",
    },
    {
        "question":     "kapan Keputusan Kesenian Adat Antikorupsi ditetapkan?",
        "ground_truth": "Keputusan ditetapkan pada tanggal 16 September 2025.",
    },
    {
        "question":     "siapa yang menandatangani Surat Keputusan Kesenian Adat?",
        "ground_truth": "Surat Keputusan ditandatangani oleh I Gusti Ngurah Ketut Wedastra selaku Bendesa Adat Punggul.",
    },
    {
        "question":     "siapa yang mengesahkan Peraturan Desa Nomor 1 Tahun 2025?",
        "ground_truth": "Peraturan Desa disahkan bersama oleh Badan Permusyawaratan Desa Punggul dan Perbekel Punggul.",
    },
    {
        "question":     "kapan Peraturan Desa Punggul Nomor 1 Tahun 2025 ditetapkan?",
        "ground_truth": "Peraturan Desa ditetapkan pada tanggal 24 Maret 2025.",
    },
    {
        "question":     "berapa pendapatan Desa Punggul tahun anggaran 2024?",
        "ground_truth": "Pendapatan Desa Punggul Tahun Anggaran 2024 adalah Rp. 32.979.339.581,30.",
    },
    {
        "question":     "apa tugas Kesenian Adat Antikorupsi Desa Punggul?",
        "ground_truth": (
            "Tugas Kesenian Adat Antikorupsi adalah: (a) mensosialisasikan program antikorupsi, "
            "(b) mencegah upaya penyuapan di lingkungan Desa Adat Punggul, "
            "(c) mengawasi sistem pelayanan Prejuru Desa Adat Punggul yang mengarah pada indikasi korupsi."
        ),
    },
    {
        "question":     "bagaimana cara melaporkan pelanggaran pejabat desa?",
        "ground_truth": (
            "Pengaduan dapat dilakukan melalui: (1) Facebook, Instagram dan email Tim Pengelola, "
            "(2) nomor telepon 036117993304, (3) halaman Facebook resmi Desa Punggul, "
            "(4) email ppidpungguljaya@gmail.com, (5) website www.smartvillagepunggul.web.id."
        ),
    },
    {
        "question":     "apa saja bidang belanja Desa Punggul tahun 2024?",
        "ground_truth": (
            "Bidang belanja meliputi: Penyelenggaraan Pemerintah Desa, Pelaksanaan Pembangunan Desa, "
            "Pembinaan Kemasyarakatan, Pemberdayaan Masyarakat, dan Penanggulangan Bencana Darurat dan Mendesak."
        ),
    },
    {
        "question":     "mengapa Desa Adat Punggul membentuk Kesenian Adat Antikorupsi?",
        "ground_truth": (
            "Kesenian Adat Antikorupsi dibentuk dalam rangka mencegah terjadinya praktek korupsi, "
            "kolusi dan nepotisme di lingkungan Desa Adat Punggul."
        ),
    },
]


# ── Query helper ──────────────────────────────────────────────────────────────

def query_with_contexts(question: str) -> tuple[str, list[str]]:
    """
    Run hybrid retrieval + generation for a single question.
    Returns (answer_text, list_of_retrieved_chunks).

    Uses hybrid_retrieve() directly so we get both the context chunks
    and the confidence score in a single embedding call.
    """
    docs, metas, confidence = hybrid_retrieve(question)
    context = "\n\n---\n\n".join(docs)

    if confidence >= THRESHOLD:
        answer = generate_answer(question, context)
    else:
        # Low-confidence: return the clarifying question as the "answer"
        # so RAGAS can still evaluate what the system produced
        clarification = get_clarification_question(question, context)
        answer = clarification or "Maaf, tidak dapat menemukan jawaban."

    return answer, docs


# ── Build dataset ─────────────────────────────────────────────────────────────

def build_ragas_dataset() -> tuple[EvaluationDataset, list[dict]]:
    """
    Run all 14 test questions through the RAG pipeline and collect results.
    Returns (EvaluationDataset, raw_rows_for_debugging).

    Column names match RAGAS 0.4.x SingleTurnSample schema:
        user_input         ← question
        response           ← answer
        retrieved_contexts ← retrieved chunks (list[str])
        reference          ← ground truth
    """
    samples  = []
    raw_rows = []

    total = len(TEST_CASES)
    for idx, case in enumerate(TEST_CASES, start=1):
        q  = case["question"]
        gt = case["ground_truth"]

        print(f"  [{idx:02d}/{total}] {q}")
        answer, chunks = query_with_contexts(q)

        samples.append(SingleTurnSample(
            user_input         = q,
            response           = answer,
            retrieved_contexts = chunks,
            reference          = gt,
        ))
        raw_rows.append({"question": q, "answer": answer,
                         "contexts": chunks, "ground_truth": gt})

        print(f"         answer preview: {answer[:120].replace(chr(10), ' ')} …")

        if idx < total:
            time.sleep(20)   # avoid Gemini embedding rate limits between queries

    return EvaluationDataset(samples=samples), raw_rows


# ── Run evaluation ────────────────────────────────────────────────────────────

def run_evaluation(dataset: EvaluationDataset):
    """
    Run RAGAS evaluation and return the EvaluationResult.
    max_workers=1 serialises metric calls to respect Gemini rate limits.
    """
    from ragas import RunConfig
    run_cfg = RunConfig(
        max_workers=1,
        timeout=180,
        max_retries=10,
        max_wait=90,
    )

    result = evaluate(
        dataset         = dataset,
        metrics         = metrics,
        run_config      = run_cfg,
        raise_exceptions= False,
        show_progress   = True,
    )
    return result


# ── Pretty-print summary + save ───────────────────────────────────────────────

def print_summary(result) -> None:
    print("\n" + "=" * 55)
    print("  RAGAS Evaluation Results")
    print("=" * 55)

    df = result.to_pandas()

    # Metric columns are everything except the input/output payload columns
    NON_METRIC = {
        "question", "answer", "contexts", "ground_truth",
        "user_input", "retrieved_contexts", "response", "reference",
    }
    metric_cols = [col for col in df.columns if col not in NON_METRIC]

    print(f"\n{'Metric':<25} {'Score':>10}")
    print("-" * 37)
    for col in metric_cols:
        score  = df[col].mean()
        status = "✅" if score >= 0.70 else "⚠️"
        print(f"{col:<25} {score:>10.4f}  {status}")

    print("-" * 37)
    print(f"\nTotal questions evaluated: {len(df)}")

    # Save per-question CSV
    df.to_csv("evaluate/ragas_per_question.csv", index=False)

    # Save overall scores JSON
    summary = {col: float(df[col].mean()) for col in metric_cols}
    with open("evaluate/ragas_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved to evaluate/ragas_results.json")
    print("Saved to evaluate/ragas_per_question.csv")
    print("=" * 55)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    import ragas
    print(f"RAGAS version: {ragas.__version__}")

    # ── LLM connection test ───────────────────────────────────────────────────
    try:
        _test_llm = llm_factory(EVAL_LLM_MODEL, provider="google", client=genai_client)
        print("LLM connection: OK")
    except Exception as e:
        print(f"LLM connection FAILED: {e}")
        sys.exit(1)

    print("\n" + "=" * 55)
    print("  Building RAG responses for 14 test questions …")
    print("=" * 55)
    dataset, _ = build_ragas_dataset()

    # ── Dataset sanity check ──────────────────────────────────────────────────
    df_preview = dataset.to_pandas()
    print(f"\nDataset columns: {list(df_preview.columns)}")
    print(f"First row sample:\n  user_input:         {df_preview['user_input'].iloc[0][:80]}")
    print(f"  response (preview): {str(df_preview['response'].iloc[0])[:80]}")
    print(f"  retrieved_contexts: {len(df_preview['retrieved_contexts'].iloc[0])} chunk(s)")
    print(f"  reference:          {df_preview['reference'].iloc[0][:80]}")

    print("\n" + "=" * 55)
    print("  Running RAGAS evaluation (max_workers=1) …")
    print("=" * 55)
    result = run_evaluation(dataset)

    print_summary(result)


if __name__ == "__main__":
    main()
