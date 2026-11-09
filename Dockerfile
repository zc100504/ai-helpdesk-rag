# Bantu Desa — Python RAG + ML service (production image, CPU only)
#
#   docker build -t bantu-desa-rag .
#
# What is NOT in the image (mounted at run time, see Laravel repo
# docker-compose.yml + docs/deployment.md):
#   - models/        fine-tuned .pt files + triage_model.joblib (~1 GB in use,
#                    7.5 GB with experiments — too big for git or an image)
#   - data/          training_data.csv (retrain), drive_cache, resolutions
#   - .env, service-account.json, scripts/drive-token.json (secrets)
# The IndoBERT base model IS baked in, because the service runs with
# HF_HUB_OFFLINE=1 and would otherwise fail on the first /predict.
#
# Base image from mirror.gcr.io (Google's copy of Docker Hub's official images;
# Docker Hub downloads fail on the dev network).
FROM mirror.gcr.io/library/python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf

# OCR for scanned PDFs (Indonesian language pack) + poppler for pdf2image
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-ind poppler-utils \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU build of torch first (the default PyPI wheel pulls CUDA, several GB)
RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# IndoBERT base weights + tokenizer (the fine-tuned checkpoints load on top).
# PyTorch files only: the repo also holds TensorFlow + Flax copies (~1.1 GB).
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('indobenchmark/indobert-base-p1', allow_patterns=['config.json', 'pytorch_model.bin', 'vocab.txt', 'special_tokens_map.json', 'tokenizer_config.json'])"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PRELOAD_MODELS=1

COPY main.py ./
COPY services ./services
COPY scripts/authorize_drive.py ./scripts/

# Unprivileged user; it owns the folders the service writes to
RUN useradd --create-home --uid 1000 app \
 && mkdir -p models data scripts \
 && chown -R app:app /app /opt/hf
USER app

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/', timeout=4)" || exit 1

# ONE worker on purpose: models, retrain jobs and sync jobs live in memory
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
