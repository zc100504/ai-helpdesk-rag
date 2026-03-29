from fastapi import FastAPI
from pydantic import BaseModel
from services.rag_service import query_knowledge_base
from services.ingest_service import ingest_documents

app = FastAPI(title="AI Helpdesk RAG Service")

class QueryRequest(BaseModel):
    message: str
    session_id: str = ""
    attempt: int = 1
    conversation_history: list = []

@app.get("/")
def root():
    return {"status": "ok", "service": "AI Helpdesk RAG"}

@app.post("/query")
def query(req: QueryRequest):
    return query_knowledge_base(
        req.message,
        req.session_id,
        req.attempt,
        req.conversation_history,
    )

@app.post("/ingest")
def ingest():
    return ingest_documents()