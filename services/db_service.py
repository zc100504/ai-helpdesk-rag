import os
from dotenv import load_dotenv
import psycopg2
from pgvector.psycopg2 import register_vector

load_dotenv()

SUPABASE_DB_URL = os.getenv("SUPABASE_DB_URL")


def get_connection():
    conn = psycopg2.connect(SUPABASE_DB_URL)
    register_vector(conn)
    return conn


def setup_pgvector_table():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_base (
            id              TEXT PRIMARY KEY,
            document        TEXT NOT NULL,
            embedding       vector(3072),
            file_name       TEXT,
            chunk_index     INTEGER,
            total_chunks    INTEGER,
            is_final_chunk  BOOLEAN,
            source_file     TEXT,
            created_at      TIMESTAMPTZ DEFAULT now()
        );
    """)
    # No ivfflat/hnsw index on `embedding`: pgvector caps indexed vectors at
    # 2000 dimensions, but gemini-embedding-2-preview outputs 3072. Queries
    # fall back to exact (sequential-scan) cosine search, which is fine at
    # this knowledge base's scale.
    conn.commit()
    cur.close()
    conn.close()


def add_chunk(id, document, embedding, metadata):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO knowledge_base (
            id, document, embedding, file_name,
            chunk_index, total_chunks, is_final_chunk, source_file
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (id) DO NOTHING;
    """, (
        id,
        document,
        embedding,
        metadata.get("file_name"),
        metadata.get("chunk_index"),
        metadata.get("total_chunks"),
        metadata.get("is_final_chunk"),
        metadata.get("source_file"),
    ))
    conn.commit()
    cur.close()
    conn.close()


def query_chunks(query_embedding, n_results):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, document,
               1 - (embedding <=> %s::vector) as similarity,
               file_name, chunk_index, total_chunks,
               is_final_chunk, source_file
        FROM knowledge_base
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (query_embedding, query_embedding, n_results))
    rows = cur.fetchall()
    cur.close()
    conn.close()

    ids, documents, distances, metadatas = [], [], [], []
    for row in rows:
        doc_id, document, similarity, file_name, chunk_index, total_chunks, is_final_chunk, source_file = row
        ids.append(doc_id)
        documents.append(document)
        distances.append(1 - similarity)
        metadatas.append({
            "file_name":      file_name,
            "chunk_index":    chunk_index,
            "total_chunks":   total_chunks,
            "is_final_chunk": is_final_chunk,
            "source_file":    source_file,
        })

    return {
        "ids":       [ids],
        "documents": [documents],
        "distances": [distances],
        "metadatas": [metadatas],
    }


def get_chunks_by_ids(ids):
    """
    Fetch document + metadata for a specific list of ids — used by
    rag_service's hybrid_retrieve() to look up BM25-only hits that
    weren't already returned by the vector search.
    """
    if not ids:
        return {"ids": [], "documents": [], "metadatas": []}

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, document, file_name, chunk_index, total_chunks,
               is_final_chunk, source_file
        FROM knowledge_base
        WHERE id = ANY(%s)
    """, (list(ids),))
    rows = cur.fetchall()
    cur.close()
    conn.close()

    out_ids, documents, metadatas = [], [], []
    for row in rows:
        doc_id, document, file_name, chunk_index, total_chunks, is_final_chunk, source_file = row
        out_ids.append(doc_id)
        documents.append(document)
        metadatas.append({
            "file_name":      file_name,
            "chunk_index":    chunk_index,
            "total_chunks":   total_chunks,
            "is_final_chunk": is_final_chunk,
            "source_file":    source_file,
        })

    return {
        "ids":       out_ids,
        "documents": documents,
        "metadatas": metadatas,
    }


def get_all_chunks():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, document FROM knowledge_base;")
    rows = cur.fetchall()
    cur.close()
    conn.close()

    ids = [row[0] for row in rows]
    documents = [row[1] for row in rows]

    return {
        "ids":       ids,
        "documents": documents,
    }


def count_chunks():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM knowledge_base;")
    count = cur.fetchone()[0]
    cur.close()
    conn.close()
    return count


def chunk_exists(file_name):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM knowledge_base WHERE file_name = %s LIMIT 1;", (file_name,))
    exists = cur.fetchone() is not None
    cur.close()
    conn.close()
    return exists


def list_sources():
    """Distinct source_file names in the knowledge base (one per document)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT source_file FROM knowledge_base;")
    sources = [row[0] for row in cur.fetchall() if row[0]]
    cur.close()
    conn.close()
    return sources


def delete_chunks_by_source(source_file):
    """Remove every chunk (incl. its English summary) of one source document.
    Used when a resolution document is regenerated for a re-resolved ticket."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM knowledge_base WHERE source_file = %s;", (source_file,))
    deleted = cur.rowcount
    conn.commit()
    cur.close()
    conn.close()
    return deleted
