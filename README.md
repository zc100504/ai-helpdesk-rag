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
- **ML Triage** — Multilingual ticket classification
  (category, priority, PIC recommendation)
- **Google Drive Sync** — Automatic knowledge base
  ingestion with English summary generation
- **RAGAS Evaluation** — Automated RAG quality
  assessment (14/14 question coverage)

## System Architecture

```
Laravel Frontend
    ↓ HTTP
FastAPI Service (this repo)
├── /query        → RAG Pipeline → Gemini LLM
├── /predict      → ML Model → LinearSVC
├── /summarise    → Gemini (ticket summarisation)
└── /sync-drive   → Google Drive → pgvector
    ↓
Supabase pgvector (258 chunks, 16 documents)
Google Drive (Desa Punggul Knowledge Base)
Google Gemini API (LLM + Embeddings)
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | FastAPI, Python 3.13 |
| LLM | Google Gemini 3.5 Flash Lite |
| Embeddings | Gemini Embedding 2 Preview |
| Vector DB | Supabase pgvector |
| RAG | Custom Hybrid BM25 + Vector + RRF |
| ML Model | paraphrase-multilingual-mpnet-base-v2 + LinearSVC |
| Evaluation | RAGAS 0.4.3 |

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

## ML Triage Model

- **Embedding:** paraphrase-multilingual-mpnet-base-v2
  (frozen feature extractor)
- **Classifier:** LinearSVC (3 independent classifiers)
- **Languages:** Bahasa Indonesia + English
- **Classes:** 18 categories, 4 priorities, 4 PICs
- **Training:** MLflow experiment tracking + W&B

## Project Structure

```
services/
├── rag_service.py         # RAG pipeline + generation
├── ingest_service.py      # Document ingestion + chunking
├── ml_service.py          # ML triage model
├── drive_service.py       # Google Drive integration
└── db_service.py          # pgvector database operations
evaluate/
├── ragas_eval.py          # RAGAS evaluation pipeline
└── ragas_results.json     # Latest evaluation results
data/
└── english_faq_summary.txt # English KB document
models/
└── triage_model.joblib    # Trained ML model
```

## Related Repository

Laravel Frontend:
[ai-helpdesk-laravel](https://github.com/YOUR_USERNAME/ai-helpdesk-laravel)

## Academic Context

**Project:** BIT 304 Final Year Project
**Institution:** HELP University
**Student:** Lim Zhen Cong (B2301202)
**Supervisors:** Dr Umi Najiah, Dr Yudi Agusta,
                 Ms Anitha Velayutham
