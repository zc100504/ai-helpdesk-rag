# ai-helpdesk-rag

## Running the service

```
uvicorn main:app --port 8001
```

Port 8000 is unavailable on the primary dev machine (occupied by a system
service), so 8001 is the project default — set via `PYTHON_SERVICE_PORT` in
`.env` and matched by `RAG_SERVICE_URL` in the Laravel project's `.env`.