# 🤖 Desa Punggul AI Helpdesk — RAG + ML Backend

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Latest-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google)](https://ai.google.dev)

Python FastAPI service providing RAG-based chatbot
and ML ticket triage for Desa Punggul Helpdesk.

## Overview

This repository contains the AI backend powering
the Desa Punggul Helpdesk system:

- **RAG Pipeline** — Hybrid BM25 + vector retrieval
  with RRF fusion using Supabase pgvector
- **ML Triage** — ticket classification (category, priority, PIC
  recommendation) with fine-tuned IndoBERT, retrainable from the admin page
- **Google Drive Sync** — the knowledge base mirrors the Drive folder
  (new files added, edited ones re-read, removed ones deleted); resolved
  tickets become knowledge-base documents in Drive. English questions are
  translated into an Indonesian search query before retrieval
- **RAGAS Evaluation** — Automated RAG quality
  assessment (14/14 question coverage)

Runs as the `rag` container of the live site https://bantudesa.dpdns.org
(GCP VM, behind Cloudflare Tunnel; its port is never public). Deployment
guide: [ai-helpdesk-laravel/docs/deployment.md](https://github.com/zc100504/ai-helpdesk-laravel/blob/main/docs/deployment.md).

## System Architecture

```
Laravel Frontend
    ↓ HTTP (private, inside the VM)
FastAPI Service (this repo)
├── /query        → RAG Pipeline → Gemini LLM
├── /predict      → fine-tuned IndoBERT (category, priority) + IndoBERT/LinearSVC (PIC)
├── /summarise    → Gemini (ticket summary + subject)
├── /retrain      → background retrain from approved/overridden tickets
└── /sync-drive   → Google Drive → pgvector
    ↓
Supabase pgvector (251 chunks = the 18 documents in the Drive folder, 2026-11-22)
Google Drive (Desa Punggul Knowledge Base)
Google Gemini API (LLM + Embeddings)
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | FastAPI, Python 3.13 |
| LLM | Google Gemini 3.5 Flash Lite (setting: `GEMINI_MODEL`) |
| Embeddings | Gemini Embedding 2 Preview |
| Vector DB | Supabase pgvector |
| RAG | Custom Hybrid BM25 + Vector + RRF |
| ML Models | IndoBERT (indobenchmark/indobert-base-p1): fine-tuned for category + priority; frozen + LinearSVC for PIC |
| Evaluation | RAGAS 0.4.3; weighted + macro F1 (evaluate/per_class_f1.py) |
| Deployment | Docker (CPU), GitHub Actions CI + one-click CD |

## Prerequisites

- Python 3.10+
- Tesseract OCR (for scanned PDFs)
- Virtual environment (recommended)

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/ai-helpdesk-rag.git
cd ai-helpdesk-rag
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your-gemini-api-key

SUPABASE_DB_HOST=aws-0-xx-xxxx-x.pooler.supabase.com
SUPABASE_DB_PORT=5432
SUPABASE_DB_USER=postgres.your-project-ref
SUPABASE_DB_PASSWORD=your-password
SUPABASE_DB_URL=postgresql://...

GOOGLE_DRIVE_FOLDER_ID=your-folder-id
GOOGLE_SERVICE_ACCOUNT_JSON=service-account.json

PYTHON_SERVICE_PORT=8001
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

### 5. Place Google service account credentials
```bash
# Copy your service account JSON to:
cp /path/to/your-key.json service-account.json
```

### 6. Start the server
```bash
# Development (with auto-reload)
uvicorn main:app --host 0.0.0.0 --port 8001 --reload

# Production
python main.py
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/query` | POST | RAG chatbot query |
| `/predict` | POST | ML ticket triage |
| `/summarise` | POST | Chat history summarisation |
| `/sync-drive` | POST | Async Google Drive sync |
| `/sync-drive/status` | GET | Sync status + chunk count |
| `/sync-drive/job/{id}` | GET | Specific job status |
| `/predict/health` | GET | ML model health |
| `/retrain` | POST | Start a retrain in the background (returns `job_id`) |
| `/retrain/job/{id}` | GET | Retrain progress / result |
| `/retrain/status` | GET | Champion models + labelled ticket count |

## RAG Pipeline

```
User Query
    ↓
Language Detection (ID/EN)
    ↓
Coreference Resolution
    ↓
Hybrid Retrieval:
  BM25 (weight: 1.0 ID, 0.3 EN)
  Vector Search (Gemini Embeddings)
    → RRF Fusion
    ↓
Confidence Check (threshold: 0.65)
├── High → Generate Answer (Gemini)
└── Low  → Clarification (max 3 attempts)
             → Suggest Ticket
```

## RAGAS Evaluation Results

Evaluated on 14 test questions, 14/14 coverage:

| Metric | Score | Target | Status |
|--------|-------|--------|--------|
| Faithfulness | 1.0000 | ≥ 0.75 | ✅ |
| Answer Relevancy | 0.8068 | ≥ 0.70 | ✅ |
| Context Precision | 0.7440 | ≥ 0.65 | ✅ |
| Context Recall | 0.8333 | ≥ 0.60 | ✅ |

## ML Triage Models

Three classifiers; the active ones are whatever `models/champion_*.json`
point to (a retrain promotes a challenger only if it scores higher).

| Output | Model | Weighted F1 | Macro F1 |
|--------|-------|-------------|----------|
| Category (9 consolidated from 18) | fine-tuned IndoBERT | 0.7832 | 0.7831 |
| Priority (darurat / tinggi / sedang / rendah) | fine-tuned IndoBERT | 0.6819 | 0.6934 |
| PIC (4 departments) | frozen IndoBERT + LinearSVC | 0.8024 | 0.7360 |

- **Languages:** Bahasa Indonesia + English
- **Retraining:** uses approved AND overridden tickets (needs >= 50);
  experiment tracking with MLflow + W&B
- Models load at start-up in Docker (`PRELOAD_MODELS=1`), CPU on the VM

## Tests, Docker and CI/CD

```bash
pip install -r requirements-dev.txt
python -m pytest
```

225 pytest tests (Gemini, Supabase and Drive faked) — results in
`docs/testing/test-results.txt`.

- **CI** (`.github/workflows/ci.yml`, runs by itself on every push):
  pytest + Docker image build. Never deploys.
- **CD** (`.github/workflows/deploy.yml`) — the **Actions → Deploy → Run
  workflow** button on `main`, plus an automatic deploy after green CI on
  `main` while the repository variable `AUTO_DEPLOY` is `true`:
  1. stops unless CI passed on that exact commit;
  2. connects to the VM with a deploy key that can only run
     `/opt/bantu-desa/deploy.sh` and sends `rag <commit>`;
  3. the script pulls that commit, rebuilds **only the `rag` container**
     (models reload, ~30–60 s), waits until it is healthy and checks the
     web app, `/predict/health`, the tunnel and the public site;
  4. if the new version isn't healthy it rolls back to the previous commit
     by itself and the run fails;
  5. GitHub checks the public site once more → green = live.

  The image is run by `ai-helpdesk-laravel/docker-compose.yml`. Full
  guide (secrets, step-by-step use, what each failure means):
  [ai-helpdesk-laravel/docs/deployment.md](https://github.com/zc100504/ai-helpdesk-laravel/blob/main/docs/deployment.md)
  "Continuous delivery (CD)".

## Project Structure

```
main.py                    # FastAPI routes
services/
├── rag_service.py         # RAG pipeline + generation
├── ingest_service.py      # Document ingestion + chunking
├── ml_service.py          # ML triage (champion models)
├── retrain_service.py     # Background retrain + promotion
├── resolution_service.py  # Resolved tickets → knowledge base
├── drive_service.py       # Google Drive integration
└── db_service.py          # pgvector database operations
evaluate/
├── ragas_eval.py          # RAGAS evaluation pipeline
└── per_class_f1.py        # Weighted + macro F1 per model
models/                    # champion files (not in git / the image)
tests/                     # pytest
```

## Related Repository

Laravel Frontend:
[ai-helpdesk-laravel](https://github.com/zc100504/ai-helpdesk-laravel)

## Academic Context

**Project:** BIT 304/305 Final Year Project
**Institution:** HELP University
**Student:** Lim Zhen Cong (B2301202)
**Supervisors:** Dr Umi Najiah, Dr Yudi Agusta
