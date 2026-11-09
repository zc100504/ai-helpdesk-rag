import os
from dotenv import load_dotenv

load_dotenv()

# Force HuggingFace offline mode before any imports that touch the HF Hub.
# sentence-transformers pings huggingface.co on every SentenceTransformer(...)
# instantiation to check the local cache is current, even when the model is
# already fully cached — under bad network conditions that check can hang
# instead of failing fast, which is what turned a ~14s startup into a
# 20-minute one. The model is already cached locally, so it never needs to
# hit the network at all. Also set in .env, but setdefault() here makes sure
# it's in effect even if something imports these libraries before .env is
# read some other way (e.g. `uvicorn main:app` bypasses this file's own
# __main__ block, but not this module-level code, which always runs).
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from services.rag_service import (
    query_knowledge_base, summarise_conversation, generate_ai_reply,
    invalidate_bm25_index,
)
from services.ingest_service import ingest_documents
from services.ml_service import (
    predict as ml_predict,
    get_model_info,
    read_champion,
    CATEGORY_CHAMPION_JSON,
    PRIORITY_CHAMPION_JSON,
)
from services import retrain_service
from services.drive_service import sync_drive_documents

# Track sync jobs in memory
_sync_jobs = {}

# Track retrain jobs in memory
_retrain_jobs = {}


def _run_retrain_background(job_id: str):
    """Background thread for the (long-running) retrain pipeline."""
    job = _retrain_jobs[job_id]

    def progress(stage: str):
        job['status'] = stage

    result = retrain_service.run_retraining(
        os.getenv("SUPABASE_DB_URL", ""), progress=progress)
    job.update({
        'status': result.get('status', 'error'),
        'result': result,
        'completed_at': datetime.now().isoformat(),
    })


def _run_sync_background(job_id: str):
    """Background thread for sync + ingestion."""
    try:
        _sync_jobs[job_id]['status'] = 'syncing'
        sync_result = sync_drive_documents()

        _sync_jobs[job_id]['status'] = 'ingesting'
        _sync_jobs[job_id]['drive_sync'] = sync_result
        ingest_result = ingest_documents()
        invalidate_bm25_index()   # new chunks → rebuild keyword index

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

def _warm_up_models():
    """
    Load the three triage models right after start-up. They load lazily on
    the first /predict, which takes 30–60 s on CPU — longer than Laravel
    waits (30 s) — so without this the first ticket after every restart
    gets no AI suggestion. Never raises: /predict still loads lazily.
    """
    try:
        ml_predict("pemanasan model")
        print("[ML] Models warmed up")
    except Exception as e:
        print(f"[ML] Warm-up failed (models load on the first /predict): {e}")


@asynccontextmanager
async def lifespan(app):
    # On in the Docker image (PRELOAD_MODELS=1); off by default so local dev
    # with --reload and the tests stay fast
    if os.getenv("PRELOAD_MODELS") == "1":
        threading.Thread(target=_warm_up_models, daemon=True).start()
    yield


app = FastAPI(title="AI Helpdesk RAG Service", lifespan=lifespan)

class QueryRequest(BaseModel):
    message: str
    session_id: str = ""
    attempt: int = 1
    conversation_history: list = []

class PredictRequest(BaseModel):
    text: str
    ticket_id: int = 0

class Message(BaseModel):
    role: str
    content: str

class SummariseRequest(BaseModel):
    messages: List[Message]
    language: str = "id"

class AiReplyRequest(BaseModel):
    ticket_description: str
    category: str
    priority: str
    resolution_note: str = ""
    language: str = "id"   # en | id

class ResolutionSyncRequest(BaseModel):
    ticket_id: str
    subject: str
    description: str
    category: str
    priority: str
    pic: str
    resolution_notes: str
    resolved_at: str
    created_at: str = ""                 # for the resolution-time line
    language: str = "id"
    auto_sync: bool = True
    existing_file_id: str | None = None  # re-resolve → overwrite Drive file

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
    result = ingest_documents()
    invalidate_bm25_index()
    return result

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
            "confidence_pic":      None,
        }

@app.post("/summarise")
def summarise(req: SummariseRequest):
    """
    Summarise a chat conversation into a ticket subject + structured
    description. Called by Laravel when villager opens the ticket form.
    """
    try:
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        result = summarise_conversation(messages, req.language)
        return {"status": "success", "summary": result["summary"], "subject": result["subject"]}
    except Exception as e:
        return {"status": "error", "summary": None, "subject": None, "error": str(e)}

@app.post("/ai-reply")
def ai_reply(req: AiReplyRequest):
    """
    Sentiment analysis + tone-matched reply draft for a ticket, in one
    Gemini call. Called by Laravel PicTicketController::generateReply.
    """
    try:
        return generate_ai_reply(
            req.ticket_description,
            req.category,
            req.priority,
            req.resolution_note or "",
            "en" if req.language == "en" else "id",
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/resolve-sync")
def resolve_sync(req: ResolutionSyncRequest):
    """
    Called (after the response) when a PIC resolves a ticket.
    1. Generates an anonymised resolution document via Gemini
    2. Uploads it to Drive Resolutions/{YYYY-MM}/ (needs OAuth token)
    3. Ingests it into the RAG knowledge base so the chatbot learns now
    Upload/ingest failures are reported in the body, not as errors.
    Plain def (not async): the work is blocking, so FastAPI runs it in
    its threadpool instead of stalling the event loop.
    """
    try:
        from services.resolution_service import process_resolution

        ticket_data = req.model_dump(
            exclude={"auto_sync", "existing_file_id"})
        return process_resolution(
            ticket_data,
            auto_sync=req.auto_sync,
            existing_file_id=req.existing_file_id,
        )
    except Exception as e:
        import traceback
        print(f"[resolve-sync] Error: {e}")
        print(traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/predict/health")
def predict_health():
    """
    Check that all three model files exist. Paths and F1 scores come
    from ml_service so there is a single source of truth; this does
    not load the models (they load lazily on the first /predict).
    """
    try:
        info = get_model_info()
        models = {
            name: {
                "file":   info[f"{name}_path"].name,
                "exists": info[f"{name}_path"].exists(),
                "f1":     info[f"{name}_f1"],
            }
            for name in ("category", "priority", "pic")
        }
        all_ok = all(m["exists"] for m in models.values())
        return {
            "status": "ok" if all_ok else "error",
            "models": models,
            "device": info["device"],
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.post("/retrain")
def retrain_models():
    """
    Start the retraining pipeline in the background.
    Exports approved + overridden tickets, combines with synthetic
    data, retrains category + priority, and promotes a challenger only
    if it beats the champion on the same test set.
    Returns immediately with job_id; poll /retrain/job/{job_id}.
    """
    if not os.getenv("SUPABASE_DB_URL"):
        return {"status": "error",
                "error": "SUPABASE_DB_URL is not set"}
    if retrain_service.is_running():
        return {"status": "already_running",
                "message": "A retrain is already in progress."}

    job_id = str(uuid.uuid4())[:8]
    _retrain_jobs[job_id] = {
        'job_id': job_id,
        'status': 'started',
        'started_at': datetime.now().isoformat(),
    }
    threading.Thread(
        target=_run_retrain_background,
        args=(job_id,),
        daemon=True
    ).start()
    return {
        "status": "started",
        "job_id": job_id,
        "message": "Retraining started in background. "
                   "Poll /retrain/job/{job_id} for progress.",
    }

@app.get("/retrain/job/{job_id}")
def retrain_job_status(job_id: str):
    """Check status of a specific retrain job."""
    if job_id not in _retrain_jobs:
        return {"status": "not_found", "job_id": job_id}
    return _retrain_jobs[job_id]

@app.get("/retrain/status")
def retrain_status():
    """
    Current champion models, count of labelled tickets available for
    retraining, and recent retrain jobs.
    """
    try:
        champions = {}
        for name, json_path in (("category", CATEGORY_CHAMPION_JSON),
                                ("priority", PRIORITY_CHAMPION_JSON)):
            champion = read_champion(json_path)
            champions[name] = {
                "model":      champion.get('run_name'),
                "file":       champion['model_path'].name,
                "f1":         round(champion['test_f1'], 4),
                "trained_at": champion.get('trained_at', 'initial'),
            }

        try:
            tickets = retrain_service.count_labelled_tickets(
                os.getenv("SUPABASE_DB_URL", ""))
        except Exception as e:
            tickets = {"error": str(e)}

        return {
            "status": "running" if retrain_service.is_running()
                      else "ready",
            "current_champions": champions,
            "labelled_tickets": tickets,
            "min_tickets_required": retrain_service.MIN_REAL_TICKETS,
            "real_data_weight": retrain_service.REAL_DATA_WEIGHT,
            "recent_jobs": list(_retrain_jobs.values())[-3:],
            "retrain_history": retrain_service.get_history(),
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
    port = int(os.getenv("PYTHON_SERVICE_PORT", 8001))
    print(f"Starting AI Helpdesk RAG on port {port}")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        reload_excludes=["venv/**", "*.joblib",
                         "data/*", "models/*",
                         "evaluate/*"]
    )