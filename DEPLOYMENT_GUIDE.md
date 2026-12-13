# Deployment Guide — VeriRAG

## Architecture Overview
- **Frontend**: React + TypeScript + Vite static bundle (`frontend/dist`) → **Vercel** (or Nginx container)
- **Backend**: FastAPI + Uvicorn (`backend/app/main.py`) → **Hugging Face Docker Space** (CPU Basic 16 GB RAM recommended for live DeBERTa inference) or self-hosted Docker Compose
- **Model**: Local mounted checkpoint (`models/verifier_final/`) or private Hugging Face Hub repository (`HF_MODEL_REPO`)
- **Database**: SQLite for local dev (`backend/verirag.db`), PostgreSQL for production (`DATABASE_URL=postgresql://...`)

## Memory Requirements (Measured / Architecture Estimate)
- `microsoft/deberta-v3-base` (~184M parameters) in `float32`: **~702 MB** parameter memory alone.
- With PyTorch runtime, tokenizer buffers, and single-request inference activations (`max_length = 512`): **~1.5–2.5 GB RAM** minimum on CPU.
- **Note**: Standard 512 MB free containers are **insufficient** for live DeBERTa-v3 inference (though they can run Historical Results Mode when no weights are loaded).

## Production Environment Variables
```env
ENVIRONMENT=production
MODEL_PATH=/app/models/verifier_final
# Or private HF Hub repo (never commit tokens):
# HF_MODEL_REPO=your-org/verirag-deberta-v3-seed42
MODEL_SEED=42
MAX_SEQ_LENGTH=512
DEFAULT_TEMPERATURE=1.6772661099928385
DEVICE_PREFERENCE=auto
DATABASE_URL=sqlite:////app/backend/verirag.db
CORS_ORIGINS=https://your-frontend.vercel.app
MAX_INPUT_CHARS=20000
RATE_LIMIT_PER_MINUTE=120
```

## Vercel Frontend Deployment
1. Import the GitHub repository into Vercel.
2. Set **Root Directory** to `frontend`.
3. Build command: `npm run build` | Output directory: `dist`.
4. Add environment variable: `VITE_API_BASE_URL=https://<your-backend-url>`.

## Docker Compose (Self-Hosted)
```bash
docker compose up --build -d
# Check backend health:
curl http://127.0.0.1:8000/api/health
```
Health check is built into `backend/Dockerfile` (`interval=30s`, `timeout=5s`, `start_period=15s`).
For large model downloads at startup, allow a 60–120s startup timeout on your hosting platform.

## Security & Secrets
- Never commit `.env`, `HF_TOKEN`, API keys, or user-submitted database files.
- Always restrict `CORS_ORIGINS` to your deployed frontend domain.
- No external deployment was published automatically.
