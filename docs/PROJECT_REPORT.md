# Project Report — VeriRAG

**Platform Name**: VeriRAG — RAG Verification and Reliability Analysis Platform
**Research Paper**: Calibration and Reliability of RAG Verification Systems under Evidence Perturbations
**Authors**: Adarsh Dixit, Abhay Pratap Singh, Ankush Rao, Aman Yadav, Akash Singh
**Institution**: Department of CSE (AI & ML), KIET Deemed to be University, Ghaziabad, India

## Executive Summary
VeriRAG transforms the original DeBERTa-v3-base RAGTruth verification research repository into a full-stack, research-grade web platform. It preserves all original source modules and experimental artifacts untouched, computes exact 3-seed metrics dynamically from archived prediction JSONs, reuses the exact deterministic perturbation operators from `src/perturbations.py`, provides interactive calibration and selective prediction laboratories, enforces honest model-checkpoint availability without fabricating predictions, and ships with Docker deployment, CI workflows, automated tests, and full university evaluation documentation.

## Implemented Modules
1. **FastAPI Backend** (`backend/app/`): 25+ REST endpoints, Pydantic validation, SQLAlchemy ORM (SQLite/PostgreSQL), structured logging, rate limiting, CORS, CSV/JSON/PDF exports, and singleton `ModelManager`.
2. **React + TypeScript Frontend** (`frontend/src/`): 12-route SaaS-style research dashboard with light/dark mode, responsive deep-navy sidebar, interactive Recharts visualizations, unmodified archived PNG lightbox viewer, and privacy-first history.
3. **Checkpoint Import Utility** (`scripts/import_model.py`): Supports local Kaggle exports and Hugging Face Hub repositories.
4. **Deployment & CI** (`backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `.env.example`, `.github/workflows/ci.yml`).
5. **Documentation** (`docs/`): Installation, deployment, architecture, dataset, methodology, API reference, baseline comparison, limitations, demo guide, test report, and 52 technical viva Q&As.
