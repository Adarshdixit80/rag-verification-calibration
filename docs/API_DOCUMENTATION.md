# API Documentation — VeriRAG

Interactive OpenAPI / Swagger UI is served at `/docs` and ReDoc at `/redoc`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service and model availability health check |
| GET | `/api/model/status` | Checkpoint availability, device, import instructions |
| GET | `/api/model/info` | Architecture, dataset split, training metadata |
| GET | `/api/dashboard` | Overview metrics (3-seed aggregates + metadata) |
| GET | `/api/examples` | Curated verification examples across 7 categories |
| POST | `/api/verify` | Live DeBERTa-v3-base verification (honest fallback if checkpoint missing) |
| POST | `/api/perturb` | Exact evidence perturbation operator (`src/perturbations.py`) |
| POST | `/api/compare` | Before/after perturbation & prediction comparison |
| POST | `/api/run-all-conditions` | Evaluate all 10 conditions on one input pair |
| GET | `/api/results` | Full 3-seed summary + artifact inventory |
| GET | `/api/results/{condition}` | Per-condition metrics and per-seed breakdown |
| GET | `/api/calibration` | Temperature scaling summary (seed-42 + 3-seed) |
| POST | `/api/calibrate` | Apply `softmax(logits / T)` & recompute bin reliability |
| GET | `/api/reliability` | Interactive reliability bins (5/10/15 bins, empty flagged) |
| GET | `/api/reliability/figures/{filename}` | Serve unmodified archived PNG figures |
| GET | `/api/baselines` | Majority, random, TF-IDF, ablation, DeBERTa, literature |
| GET | `/api/ablation` | Evidence-reliance ablation (`ablation_phase6.json`) |
| GET | `/api/metrics` | Definitions for all evaluation metrics |
| GET | `/api/experiments` | All archived artifacts + Table II reproduction |
| POST | `/api/selective-prediction` | Threshold or fixed-coverage selective risk/accuracy |
| GET | `/api/history` | List consent-saved prediction records |
| GET | `/api/history/{id}` | Retrieve single history record |
| DELETE | `/api/history/{id}` | Delete single history record |
| GET | `/api/export/csv` | Download 3-seed summary CSV |
| GET | `/api/export/json` | Download structured JSON report |
| GET | `/api/export/pdf` | Download formatted PDF summary table |
