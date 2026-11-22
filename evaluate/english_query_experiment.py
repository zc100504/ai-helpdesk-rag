"""
English questions: do we need the English summaries, and does translating
the question to Indonesian first help? (2026-11-22, student's request)

Four retrieval set-ups for the same English questions:
  A  current        — English question as typed, English summary chunks in
                       the index, BM25 weight 0.3 (what Sari does today)
  B  no summaries   — as A, but English summary chunks ignored
  C  translated     — question translated to Indonesian by Gemini first,
                       BM25 weight 1.0, summaries in the index
  D  translated, no summaries — the proposed design
For A and D an answer is also generated (always from the ORIGINAL English
question, so Sari still replies in English) to compare answer quality.

Measures per question and set-up: confidence (= what Sari compares with
THRESHOLD 0.65 to answer or ask a clarifying question), the documents in the
top 3, and for A / D the answer text.

Read-only: nothing is written to the knowledge base. Costs about 36 Gemini
generate calls (12 translations + 24 answers) and ~24 embeddings — do not run
on a UAT / usability / recording day. Run inside the rag container:
    docker compose exec -T rag python evaluate/english_query_experiment.py > /tmp/en_exp.json
"""
import json
import sys
import time

from services import db_service as db
from services import drive_service as drive
from services import rag_service as rag

QUESTIONS = [
    # (id, question, what a good answer is about)
    ("E1", "How do I get a certificate of domicile?", "domicile letter procedure / requirements"),
    ("E2", "What should tourists know about Desa Punggul?", "general village info (vague on purpose)"),
    ("E3", "How is waste managed in the village?", "Perdes 7/2025 + Perarem on waste"),
    ("E4", "Do I have to separate household rubbish before throwing it away?", "waste sorting rule"),
    ("E5", "What is the Koperasi Merah Putih Punggul?", "Perdesa 3/2025 cooperative"),
    ("E6", "How can I report a village official who abuses their authority?", "tata-cara pengaduan document"),
    ("E7", "What are the minimum service standards at the village office?", "Standar Pelayanan"),
    ("E8", "What does the decision on anti-corruption traditional arts say?", "SK Kesenian Adat"),
    ("E9", "How much is the village budget (APBDes) for 2024?", "APBDes 2024"),
    ("E10", "What is in the 2025 village government work plan (RKP)?", "RKP / Perdes 4 or 8 of 2025"),
    # Not in the documents: the right outcome is LOW confidence (clarify)
    ("N1", "Where can I rent a scooter near the village?", "NOT in the documents"),
    ("N2", "What is the wifi password at the village hall?", "NOT in the documents"),
]

GENERATE_GAP_S = 5      # stay under the free tier's per-minute limit


def summary_ids() -> set:
    conn = db.get_connection(); cur = conn.cursor()
    cur.execute("SELECT id FROM knowledge_base WHERE file_name ILIKE '%english%';")
    ids = {r[0] for r in cur.fetchall()}
    conn.close()
    return ids


def drive_names() -> dict:
    try:
        return {f["id"]: f["name"] for f in drive.list_folder_contents(drive.ROOT_FOLDER_ID, "root")}
    except Exception:
        return {}


def translate(question: str) -> str:
    prompt = ("Translate this question from a resident to Bahasa Indonesia, for searching "
              "Indonesian village documents. Keep names and numbers. Reply with the "
              f"translation only.\n\nQuestion: {question}")
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    for attempt in range(3):
        r = rag._post_gemini(rag.GEMINI_URL, payload, timeout=15)
        if rag._retry_later(r, attempt):
            continue
        r.raise_for_status()
        return rag._gemini_text(r.json()).strip().strip('"')
    raise rag.GeminiBusy("translation")


def retrieve(query: str, lang: str, exclude: set):
    """rag.hybrid_retrieve with a fixed language and optional excluded chunks."""
    emb = rag.get_embedding(query)
    vec = db.query_chunks(emb, rag.RETRIEVE_N + 40)
    rows = [(i, d, dist, m) for i, d, dist, m in zip(vec["ids"][0], vec["documents"][0],
                                                     vec["distances"][0], vec["metadatas"][0])
            if i not in exclude][: rag.RETRIEVE_N]
    confidence = round(max(0.0, 1.0 - rows[0][2]), 4) if rows else 0.0
    data = {i: (d, m) for i, d, _, m in rows}

    bm25, bm25_ids = rag.get_bm25_index()
    scores = bm25.get_scores(query.lower().split())
    ranked = [bm25_ids[i] for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
              if bm25_ids[i] not in exclude][: rag.RETRIEVE_N]
    missing = [i for i in ranked if i not in data]
    if missing:
        got = db.get_chunks_by_ids(missing)
        for i, d, m in zip(got["ids"], got["documents"], got["metadatas"]):
            data[i] = (d, m)

    weight = 1.0 if lang == "id" else 0.3
    vrank = {i: r + 1 for r, (i, *_ ) in enumerate(rows)}
    brank = {i: r + 1 for r, i in enumerate(ranked)}
    miss = rag.RETRIEVE_N + 1
    rrf = {i: rag._rrf_score(vrank.get(i, miss)) + weight * rag._rrf_score(brank.get(i, miss))
           for i in set(vrank) | set(brank)}
    top = sorted(rrf, key=rrf.get, reverse=True)[: rag.FINAL_N]
    return [data[i][0] for i in top], [data[i][1] for i in top], top, confidence


def answer(question: str, docs: list) -> str:
    time.sleep(GENERATE_GAP_S)
    try:
        return rag.generate_answer(question, "\n\n---\n\n".join(docs)).strip()
    except Exception as e:
        return f"ERROR {type(e).__name__}: {e}"


def main():
    rag.get_bm25_index()
    summaries = summary_ids()
    names = drive_names()
    label = lambda m: names.get(m.get("source_file", "").rsplit(".", 1)[0], m.get("source_file")) + \
        (" [EN summary]" if "english" in (m.get("file_name") or "").lower() else "")

    out = {"summary_chunks": len(summaries), "threshold": rag.THRESHOLD, "results": []}
    for qid, q, expected in QUESTIONS:
        print(f"{qid} …", file=sys.stderr)
        row = {"id": qid, "question": q, "expected": expected}
        time.sleep(GENERATE_GAP_S)
        row["translation"] = translate(q)
        for key, query, lang, excl in (("A", q, "en", set()), ("B", q, "en", summaries),
                                       ("C", row["translation"], "id", set()),
                                       ("D", row["translation"], "id", summaries)):
            docs, metas, ids, conf = retrieve(query, lang, excl)
            row[key] = {"confidence": conf, "answers": conf >= rag.THRESHOLD,
                        "top3": [label(m) for m in metas]}
            if key in ("A", "D"):
                row[key]["answer"] = answer(q, docs) if conf >= rag.THRESHOLD else "(below threshold → clarifying question)"
            time.sleep(1)
        out["results"].append(row)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
