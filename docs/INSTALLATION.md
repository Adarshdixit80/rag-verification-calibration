# Installation Guide — VeriRAG

## Prerequisites
- Python 3.10+ (tested on Python 3.13.1)
- Node.js 18+ and npm (tested on Node v24.13.1)
- Optional: CUDA-compatible GPU for faster live DeBERTa-v3-base inference

## 1. Backend Setup (FastAPI)
```bash
cd rag-verification-calibration
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -r backend/requirements.txt
```

Start the backend API server:
```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Interactive Swagger docs: http://127.0.0.1:8000/docs

## 2. Frontend Setup (React + TypeScript + Vite)
```bash
cd rag-verification-calibration/frontend
npm install
npm run dev
```
Open http://localhost:5173

## 3. Importing the Fine-Tuned Model Checkpoint (Optional for Live Inference)
The repository preserves all experimental JSON/CSV/PNG artifacts but does not commit the ~700 MB fine-tuned DeBERTa-v3-base weight files.
Without weights, VeriRAG runs honestly in **Historical Results Mode** (all charts, perturbation previews, calibration lab, reliability diagrams, selective prediction, and exports work).

To enable **Live Inference**:
```bash
# Option A: Import from a local Kaggle export folder
python scripts/import_model.py --source /path/to/kaggle_checkpoint

# Option B: Download from Hugging Face Hub
python scripts/import_model.py --source <org>/<model-repo> --hf
```
Restart the backend server after importing.

## 4. Environment Configuration
Copy `.env.example` to `.env` and adjust `MODEL_PATH`, `HF_MODEL_REPO`, `DATABASE_URL`, or `CORS_ORIGINS` as needed.
