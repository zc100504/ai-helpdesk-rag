# Desa Punggul AI Helpdesk — Python RAG + ML Backend

## Project Overview
FYP project for HELP University. AI-driven helpdesk 
for Desa Punggul Digital Village, Bali, Indonesia.
Student: Lim Zhen Cong (B2301202)

## Start Commands
```bash
cd "C:\Users\zc\Final Year Project\ai-helpdesk-rag"
venv\Scripts\activate
uvicorn main:app --host 0.0.0.0 --port 8001
```

## Critical Rules
- ALWAYS use venv before running Python
- NEVER commit .env or service-account.json
- NEVER run git commands — student runs them manually
- HF_HUB_OFFLINE=1 in .env (prevents slow startup)
- Set HF_HUB_OFFLINE=0 only when downloading new models
- Python service runs on port 8001
- Supabase uses session pooler (IPv4) — not direct host

## Tech Stack
- Python 3.13, FastAPI
- Google Gemini API (gemini-3.5-flash-lite + gemini-embedding-2-preview)
- Supabase pgvector (258 chunks, 16 documents)
- IndoBERT (indobenchmark/indobert-base-p1)
- MLflow + Weights & Biases for experiment tracking
- WANDB_PROJECT = desa-punggul-triage

## Key Files
- main.py — FastAPI routes (thin, delegates to services/)
- services/rag_service.py — RAG pipeline
- services/ingest_service.py — document ingestion
- services/ml_service.py — ML prediction endpoint
- services/train_model.py — baseline training (frozen IndoBERT + LinearSVC)
- services/finetune_indobert.py — fine-tuning pipeline
- services/category_mapping.py — 18→10 category consolidation
- data/generate_dataset.py — synthetic dataset generator
- data/training_data.csv — training dataset
- models/triage_model.joblib — production baseline model
- models/champion_finetune.json — champion fine-tuned model info

## ML Architecture
Three separate classifiers:
1. Category classifier — 10 consolidated categories
2. Priority classifier — darurat/tinggi/sedang/rendah
3. PIC classifier — 4 departments

Category consolidation (18→10):
- Lingkungan Hidup = 4 env categories merged
- Kesehatan dan Kesejahteraan = 3 welfare merged
- Tata Kelola dan Keadilan = 2 governance merged
- Ekonomi dan Koperasi = 2 economic merged
- Pendidikan dan Pemberdayaan = 2 education merged
- 5 categories kept as single

## Current ML Status
- Baseline (frozen IndoBERT + LinearSVC): Category F1=0.60
- Champion fine-tuned (ft_run2 lr=3e-5): Category F1=0.7437
- 13 runs tracked in MLflow + W&B
- Target: 0.85-0.90 (not yet reached)

## Dataset Status
- Current: 5100 rows (imbalanced)
- Target: ~9167 rows balanced to 1000 per consolidated category
- Method: generate more rows for weak categories,
  trim oversized categories
- Generator: python data/generate_dataset.py (run in terminal yourself)

## Correct Dataset Targets (per original category)
Single consolidated (1000 each):
  Infrastruktur dan Inovasi Desa: 1000
  Desa Layak Air Bersih dan Sanitasi: 1000
  Desa Berenergi Bersih dan Terbarukan: 1000
  Kawasan Pemukiman Desa Aman dan Nyaman: 1000
  Kelembagaan Desa Dinamis dan Budaya Adaptif: 1000

Lingkungan Hidup (4 merged → 250 each = 1000 total):
  Konsumsi dan Produksi Desa Sadar Lingkungan: 250
  Desa Tanggap Pertumbuhan Iklim: 250
  Desa Peduli Lingkungan Laut: 250
  Desa Peduli Lingkungan Darat: 250

Kesehatan (3 merged → 333/334 each = 1000 total):
  Desa Sehat dan Sejahtera: 333
  Desa Tanpa Kemiskinan: 333
  Desa Tanpa Kelaparan: 334

Tata Kelola (2 merged → 500 each = 1000 total):
  Desa Damai Berkeadilan: 500
  Desa Tanpa Kesenjangan: 500

Ekonomi (2 merged → 500 each = 1000 total):
  Pertumbuhan Ekonomi Desa Merata: 500
  Kemitraan untuk Pembangunan Desa: 500

Pendidikan (2 merged → 500 each = 1000 total):
  Pendidikan Desa Berkualitas: 500
  Keterlibatan Perempuan Desa: 500

## Next Steps (in order)
1. Trim oversized categories in CSV
2. Run generator to fill gaps
3. Retrain baseline on balanced data
4. Fine-tune IndoBERT on balanced data
5. Implement hierarchical classification
6. Wire champion into production (ml_service.py)
7. AWS deployment

## API Endpoints
- POST /query — RAG chatbot
- POST /predict — ML triage
- POST /summarise — AI ticket summary
- POST /sync-drive — Google Drive sync
- GET /sync-drive/status — sync status

## Supabase Connection
Host: aws-0-ap-northeast-2.pooler.supabase.com
Port: 5432
User: postgres.scrvocspogwdfvhvzwss
DB: postgres
MUST use session pooler — direct host is IPv6 only