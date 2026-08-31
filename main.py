import os
import threading
import uuid
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel
from services.rag_service import query_knowledge_base
from services.ingest_service import ingest_documents
from services.ml_service import predict as ml_predict
from services.drive_service import sync_drive_documents

# Track sync jobs in memory
_sync_jobs = {}


def _run_sync_background(job_id: str):
    """Background thread for sync + ingestion."""
    try:
        _sync_jobs[job_id]['status'] = 'syncing'
        sync_result = sync_drive_documents()

        _sync_jobs[job_id]['status'] = 'ingesting'
        _sync_jobs[job_id]['drive_sync'] = sync_result
        ingest_result = ingest_documents()

        _sync_jobs[job_id].update({
            'status': 'complete',
            'ingestion': ingest_result,
            'completed_at': datetime.now().isoformat(),
        })
    except Exception as e:
        _sync_jobs[job_id].update({
            'status': 'error',
            'error': str(e),
            'completed_at': datetime.now().isoformat(),
        })

app = FastAPI(title="AI Helpdesk RAG Service")

class QueryRequest(BaseModel):
    message: str
    session_id: str = ""
    attempt: int = 1
    conversation_history: list = []

class PredictRequest(BaseModel):
    text: str
    ticket_id: int = 0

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

@app.post("/predict")
def predict_ticket(req: PredictRequest):
    """
    Classify a ticket and return ML predictions.
    Called by Laravel TicketController after
    ticket is saved.
    """
    try:
        result = ml_predict(req.text)
        return {
            "status": "success",
            **result
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "predicted_category":  None,
            "predicted_priority":  None,
            "predicted_pic":       None,
            "confidence_category": None,
            "confidence_priority": None,
        }

@app.get("/predict/health")
def predict_health():
    """Check if ML model is loaded and ready."""
    try:
        from pathlib import Path
        model_exists = Path(
            "models/triage_model.joblib"
        ).exists()
        return {
            "status": "ready" if model_exists
                      else "model_not_trained",
            "model": "paraphrase-multilingual-mpnet-base-v2"
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.post("/sync-drive")
def sync_drive():
    """
    Start async sync from Google Drive.
    Returns immediately with job_id.
    Poll /sync-drive/job/{job_id} for progress.
    """
    job_id = str(uuid.uuid4())[:8]
    _sync_jobs[job_id] = {
        'job_id': job_id,
        'status': 'started',
        'started_at': datetime.now().isoformat(),
    }
    thread = threading.Thread(
        target=_run_sync_background,
        args=(job_id,),
        daemon=True
    )
    thread.start()
    return {
        "status": "started",
        "job_id": job_id,
        "message": "Sync started in background. "
                   "Poll /sync-drive/job/{job_id} "
                   "for progress.",
    }

@app.get("/sync-drive/job/{job_id}")
def sync_job_status(job_id: str):
    """Check status of a specific sync job."""
    if job_id not in _sync_jobs:
        return {"status": "not_found",
                "job_id": job_id}
    return _sync_jobs[job_id]

@app.get("/sync-drive/status")
def sync_status():
    """Check overall sync status and chunk count."""
    from services.drive_service import (
        get_local_document_paths
    )
    from services.db_service import count_chunks

    local_files = get_local_document_paths()
    active_jobs = [
        j for j in _sync_jobs.values()
        if j['status'] in ('started',
                           'syncing',
                           'ingesting')
    ]
    return {
        "local_cached_files": len(local_files),
        "indexed_chunks": count_chunks(),
        "drive_folder_id": os.getenv(
            'GOOGLE_DRIVE_FOLDER_ID', 'not set'
        ),
        "active_sync_jobs": len(active_jobs),
        "recent_jobs": list(_sync_jobs.values())[-3:]
    }


if __name__ == "__main__":
    import uvicorn
    from dotenv import load_dotenv
    load_dotenv()
    port = int(os.getenv("PYTHON_SERVICE_PORT", 8001))
    print(f"Starting AI Helpdesk RAG on port {port}")
    uvicorn.run("main:app", host="0.0.0.0",
                port=port, reload=True)