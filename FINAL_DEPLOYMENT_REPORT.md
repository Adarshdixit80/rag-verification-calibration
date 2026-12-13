# Final Deployment Report — VeriRAG

**Date**: 2026-12-13  
**External Deployment Status**: **Prepared — Not Yet Published** *(awaiting user authentication tokens & publication approval for Hugging Face Spaces and Vercel; no paid resources used)*.

## Prepared Production Configurations
1. **Backend (Hugging Face Docker Space)**:
   - `backend/Dockerfile` configured for `HOST=0.0.0.0`, `PORT=7860`, `--workers 1`
   - `backend/README.md` with HF Docker Space YAML frontmatter (`sdk: docker`, `app_port: 7860`)
   - `backend/.dockerignore` excluding `.env`, `*.db`, `data/`, `models/`, `node_modules/`, `.venv/`
   - `backend/requirements.txt` pinned cleanly
   - Memory requirement measured locally: **`985.3 MB` peak RAM** (`703.52 MB` model parameters) — requires ≥2 GB RAM on host (HF CPU Basic 16 GB free tier fits comfortably).
2. **Frontend (Vercel)**:
   - `frontend/vercel.json` with SPA rewrite rule (`/(.*) -> /index.html`)
   - Build config: Root Directory `frontend`, Build Command `npm run build`, Output Directory `dist`
   - Environment variable: `VITE_API_BASE_URL=https://<your-hf-space>.hf.space`

## Exact Steps to Publish (Once Approved)
1. Create a free **Hugging Face Docker Space** and push `backend/`, `src/`, `results/`, `report/`, `scripts/`.
2. Set Space Variables/Secrets: `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`, `HF_MODEL_REPO=<optional-private-repo>`, `HF_TOKEN=<secret>`.
3. Import repo in **Vercel**, set Root Directory to `frontend`, set `VITE_API_BASE_URL`, and deploy.
4. Verify live HTTPS `/api/health`, `/docs`, `/paper` PDF viewer, and SPA direct route refresh.
