"""
TruLens evaluation harness for the Helpdesk RAG pipeline.

Run from the project root:
    python evaluate/trulens_trace.py

Traces are written to evaluate/traces.db (SQLite).
The TruLens dashboard opens at http://localhost:8501 when the run completes.
"""

import os
import sys

# Allow imports from project root regardless of where the script is invoked from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trulens.core import TruSession
from trulens.apps.custom import TruCustomApp, instrument
from trulens.dashboard import run_dashboard

from services.rag_service import (
    get_collection,
    get_embedding,
    generate_answer,
    get_clarification_question,
    THRESHOLD,
)

# ── TruLens session ──────────────────────────────────────────────────────────
# Traces are persisted in evaluate/traces.db so you can re-open the dashboard
# later without re-running the queries.
DB_PATH = os.path.join(os.path.dirname(__file__), "traces.db")
session = TruSession(database_url=f"sqlite:///{DB_PATH}")


# ── Instrumented pipeline wrapper ────────────────────────────────────────────
# This thin wrapper calls the existing rag_service functions unchanged.
# @instrument marks each method as a separate span in the TruLens trace tree,
# so you can inspect retrieval and generation independently in the dashboard.

class RAGPipeline:

    @instrument
    def retrieve(self, question: str) -> dict:
        """Query ChromaDB and return chunks with their cosine distances."""
        col       = get_collection()
        embedding = get_embedding(question)
        results   = col.query(query_embeddings=[embedding], n_results=3)

        docs      = results["documents"][0]
        distances = results["distances"][0]
        metas     = results["metadatas"][0]

        best_distance = distances[0] if distances else 1.0
        confidence    = round(max(0.0, 1.0 - best_distance), 4)

        return {
            "docs":       docs,
            "metas":      metas,
            "confidence": confidence,
            # Human-readable chunk list for the trace viewer
            "chunks_with_scores": [
                {
                    "rank":       i + 1,
                    "text":       chunk[:300],
                    "distance":   round(dist, 4),
                    "confidence": round(1.0 - dist, 4),
                    "source":     meta.get("file_name", "unknown"),
                }
                for i, (chunk, dist, meta) in enumerate(
                    zip(docs, distances, metas)
                )
            ],
        }

    @instrument
    def generate(self, question: str, retrieval: dict) -> dict:
        """
        Decide whether to answer, ask for clarification, or suggest a ticket.

        Uses attempt=4 so the pipeline always reaches a final answer (or
        ticket suggestion) rather than entering the multi-turn clarification
        loop — giving us a complete answer trace for every test question.
        """
        confidence       = retrieval["confidence"]
        context          = "\n\n---\n\n".join(retrieval["docs"])
        passed_threshold = confidence >= THRESHOLD

        if not passed_threshold:
            return {
                "answer":           None,
                "clarification":    get_clarification_question(question, context),
                "confidence":       confidence,
                "passed_threshold": False,
                "suggest_ticket":   False,
            }

        answer = generate_answer(question, context)
        return {
            "answer":           answer,
            "clarification":    None,
            "confidence":       confidence,
            "passed_threshold": True,
            "suggest_ticket":   False,
        }

    @instrument
    def query(self, question: str) -> str:
        """
        Top-level entry point recorded by TruLens.
        Returns a plain string so TruLens can display it as the app response.
        """
        retrieval = self.retrieve(question)
        result    = self.generate(question, retrieval)

        confidence       = result["confidence"]
        passed_threshold = result["passed_threshold"]
        suggest_ticket   = result["suggest_ticket"]
        final_text       = result.get("answer") or result.get("clarification") or ""

        # Truncate long answers for the trace summary line
        preview = final_text[:300] + ("…" if len(final_text) > 300 else "")

        return (
            f"[confidence={confidence:.4f}] "
            f"[passed_threshold={passed_threshold}] "
            f"[suggest_ticket={suggest_ticket}]\n\n"
            f"{preview}"
        )


# ── Test questions ────────────────────────────────────────────────────────────
TEST_QUESTIONS = [
    ("bagaimanakah membuat pengaduan",      "high confidence expected"),
    ("apakah email desa",                   "high confidence expected"),
    ("tandas di mana",                      "low confidence expected"),
    ("korupsi",                             "borderline — check score"),
    ("bagaimana keputusan ini berlaku",     "high confidence expected"),
    ("siapa yang menjadi presiden",         "out of domain — very low expected"),
]


def main():
    pipeline = RAGPipeline()

    tru_app = TruCustomApp(
        pipeline,
        app_name    = "helpdesk-rag",
        app_version = "1.0",
    )

    results = []

    print("\n" + "=" * 70)
    print("Running TruLens evaluation — 6 test questions")
    print("=" * 70)

    for question, note in TEST_QUESTIONS:
        print(f"\n▶  {question!r}  ({note})")

        with tru_app as recording:
            response = pipeline.query(question)

        # Parse the structured prefix we embedded in the response string
        confidence     = None
        suggest_ticket = None
        for part in response.split("]"):
            part = part.lstrip("[")
            if part.startswith("confidence="):
                try:
                    confidence = float(part.split("=")[1])
                except ValueError:
                    pass
            elif part.startswith("suggest_ticket="):
                suggest_ticket = part.split("=")[1].strip() == "True"

        results.append({
            "question":      question,
            "note":          note,
            "confidence":    confidence,
            "suggest_ticket": suggest_ticket,
            "attempt":       1,
        })

        print(f"   confidence={confidence:.4f}  suggest_ticket={suggest_ticket}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print(f"{'Question':<42} {'Conf':>6}  {'Ticket':>6}  {'Attempt':>7}  Note")
    print("-" * 70)
    for r in results:
        conf_str = f"{r['confidence']:.4f}" if r["confidence"] is not None else "  n/a"
        print(
            f"{r['question']:<42} {conf_str:>6}  "
            f"{'Yes' if r['suggest_ticket'] else 'No':>6}  "
            f"{r['attempt']:>7}  {r['note']}"
        )
    print("=" * 70)

    # ── Launch dashboard ──────────────────────────────────────────────────────
    print(f"\nTraces saved to: {DB_PATH}")
    print("Launching TruLens dashboard at http://localhost:8501 …")
    print("Press Ctrl+C to stop.\n")
    run_dashboard(session, port=8501)


if __name__ == "__main__":
    main()
