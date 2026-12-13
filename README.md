# VeriRAG — RAG Verification & Reliability Analysis Platform

> **Verify the Evidence. Measure the Confidence.**  
> Full-stack research platform accompanying *"Calibration and Reliability of RAG Verification Systems under Evidence Perturbations"* (Department of CSE (AI & ML), KIET Deemed to be University, Ghaziabad, India).

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![React 18](https://img.shields.io/badge/react-18-61dafb.svg)](https://react.dev/) [![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)

## Core Features
- **Overview Dashboard**: Live 3-seed metrics computed dynamically from archived RAGTruth predictions (`seed42`, `seed123`, `seed7`).
- **Live Verification**: Real `microsoft/deberta-v3-base` binary verification (`[CLS] Evidence [SEP] Summary [SEP]`, max 512 tokens) with temperature scaling (`T = 1.6773`, seed 42 only).
- **Evidence Perturbation Playground**: Exact deterministic operators from `src/perturbations.py` across all 10 conditions (Clean + Deletion/Contradiction/Irrelevance × Low/Medium/High) with CSV/JSON export.
- **Multi-Model Consensus (`/consensus`)**: Live 3-model majority vote (`verifier_final`, `verifier_seed123`, `verifier_seed7`) + dynamic historical consensus reliability breakdown (unanimous vs. split, correct vs. incorrect unanimous).
- **Calibration Lab & Reliability Analysis**: Interactive `softmax(logits / T)` explorer, 5/10/15-bin reliability diagrams (empty bins explicitly flagged), and unmodified archived PNG figures.
- **Model Diagnostics (`/diagnostics`), Baseline Comparison, Selective Prediction, Experiment Results Explorer, Prediction History, Research Paper (`report/RAG-21.pdf`), & 10-Step Faculty Research Demo**.

## Key Research Results (RAGTruth CNN/DailyMail, n=582 test summaries, 97 articles)
| Condition | 3-Seed Mean Acc | Mean Macro-F1 | Mean ECE | Consensus Acc | Consensus ECE (Maj. Prob) |
|---|---:|---:|---:|---:|---:|
| Clean Evidence | 0.6638 | 0.5817 | 0.0506 | **68.56%** | **0.0407** |
| Irrelevance (Low · 30%) | 0.5069 | 0.4970 | 0.1806 | 50.86% | 0.1617 |
| Irrelevance (Medium · 50%) | 0.4227 | 0.4224 | 0.2700 | 41.41% | 0.2669 |
| Irrelevance (High · 70%) | 0.4450 | 0.4280 | 0.2457 | 43.64% | 0.2445 |

*Unanimous 3/3 consensus does **not** guarantee correctness: 130/438 unanimous predictions on clean evidence and 273/461 under 50% irrelevance are incorrect.*

## Quick Start
```bash
# 1. Backend API (http://127.0.0.1:8000/docs)
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# 2. Frontend Dashboard (http://localhost:5173)
cd frontend
npm install
npm run dev

# 3. Optional: Download seed-123 & seed-7 checkpoints from Kaggle
python scripts/download_kaggle_models.py
```

Or use the all-in-one script in Git Bash / Linux / macOS:
```bash
./verirag.sh start
```

## Deployment
- **Backend**: Hugging Face Docker Space (`backend/Dockerfile`, port `7860`, `--workers 1`, `backend/README.md`).
- **Frontend**: Vercel (`frontend/`, build `npm run build`, output `dist`, `frontend/vercel.json`, env `VITE_API_BASE_URL`).

## Limitations
- Trained on CNN/DailyMail news summarization; short synthetic factual QA pairs are out-of-distribution.
- `model.safetensors` weights, raw RAGTruth JSONL datasets, `.env`, and SQLite DBs are excluded from GitHub.
- Full documentation, viva Q&As, and audit reports are in `docs/` and repository root.
