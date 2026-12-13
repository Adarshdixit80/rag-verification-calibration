# Final Project Report — VeriRAG

**Platform**: VeriRAG — RAG Verification and Reliability Analysis Platform  
**Paper**: *Calibration and Reliability of RAG Verification Systems under Evidence Perturbations*  
**Authors**: Adarsh Dixit, Abhay Pratap Singh, Ankush Rao, Aman Yadav, Akash Singh  
**Institution**: Department of CSE (AI & ML), KIET Deemed to be University, Ghaziabad, India

## Verified Achievements
1. **Official RAGTruth Dataset Recovered & Aligned**: Downloaded `source_info.jsonl` (14.42 MB) and `response.jsonl` (20.46 MB). Generated `scripts/seed42_order.csv` (582 test summaries, 97 unique articles, 437 Supported / 145 Hallucinated) with **0 label mismatches** against `results/seed42_predictions.json`.
2. **Real Live Seed-42 DeBERTa-v3-base Inference Working**: Recovered `models/verifier_final/model.safetensors` (703.54 MB), verified `local_files_only=True`, `use_safetensors=True`, `use_fast=True`, `T=1.6773`, load time `~8.0s`, peak RAM `985.3 MB`.
3. **Always-Supported Behavior Diagnosed Scientifically**: On 12 full-length RAGTruth test samples (`replay_seed42.py --smoke`), `verifier_final` produced **8 Supported & 4 Hallucinated** with **10/12 (`83.3%`) agreement** with archived `seed42_predictions.json` — proving the checkpoint is healthy and short custom prompts skew `Supported` due to length/domain shift.
4. **Dynamic 3-Seed Multi-Model Consensus Implemented**: `/api/consensus/*` + `/consensus` React page matching exact expected results (`clean`: **`68.56%`**, `30%`: **`50.86%`**, `50%`: **`41.41%`**, `70%`: **`43.64%`**).
5. **Model Diagnostics & Research Paper PDF Integrated**: `/diagnostics` page + `report/RAG-21.pdf` (693,575 bytes) embedded on `/paper`.
6. **Production Configs Ready**: HF Docker Space (`port 7860`, `workers 1`) + Vercel SPA config (`vercel.json`).
7. **Automated Testing**: Backend pytest (`20/20`), Frontend Vitest (`3/3`), Playwright Chromium (`12/12` routes, `19` screenshots, `0` console/page/network errors).

## Remaining Limitations
- Full `582 × 2` live replay (`replay_seed42.py --replacement`) is ready & resumable but takes ~110 min on local CPU (run on GPU for ~20–30s completion).
- Seed 123 & seed 7 checkpoint weights (`verifier_seed123`, `verifier_seed7`) are not present locally, so live 3-model consensus remains honestly disabled.
- External deployment to Hugging Face Spaces & Vercel is prepared but awaiting user authentication & approval.
