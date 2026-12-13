# Deployment Guide — VeriRAG

## Docker Compose (Recommended Local / Self-Hosted)
```bash
cd rag-verification-calibration
docker compose up --build
```
- Frontend (Nginx): http://localhost:3000
- Backend (FastAPI): http://localhost:8000/api/health

## Cloud Deployment Considerations
- **Backend Memory**: DeBERTa-v3-base (~184M parameters) uses ~736 MB in float32 weights plus runtime activation/tokenizer buffers (~1.5–2.5 GB RAM on CPU inference). Many free-tier containers (512 MB RAM) are **insufficient** for live DeBERTa inference.
- **Recommended Backend Hosts**:
  - Historical-only mode (no weights loaded): any standard container host with 512 MB–1 GB RAM.
  - Live CPU inference: Hugging Face Spaces (CPU Basic 16 GB RAM), Render Standard, or Railway with ≥2 GB RAM.
  - Live GPU inference: Hugging Face Spaces GPU, RunPod, or Modal.
- **Frontend Host**: Vercel (build command `npm run build`, output directory `dist`, root directory `frontend`, env var `VITE_API_BASE_URL=https://<your-backend-url>`).
- **Database**: Set `DATABASE_URL=postgresql://user:pass@host:5432/verirag` and install `psycopg2-binary` for production PostgreSQL.

## Security Checklist
- Never commit `.env`, API keys, or Hugging Face tokens.
- Restrict `CORS_ORIGINS` to your deployed frontend domain.
- Rate limiting is enabled by default (`RATE_LIMIT_PER_MINUTE=120`).
- User-submitted text is never persisted unless the user explicitly checks consent.
