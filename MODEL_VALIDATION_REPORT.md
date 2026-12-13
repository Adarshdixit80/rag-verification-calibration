# Model Validation Report — VeriRAG

**Date**: 2026-12-13  
**Checkpoint**: `models/verifier_final` (seed 42, fine-tuned `microsoft/deberta-v3-base`)  
**Status**: **Checkpoint Loaded & Live Inference Verified** | **Full 582-Sample RAGTruth Reproduction Pending Local Dataset**

---

## 1. Checkpoint Structure & Live Load Verification
- `config.json`: Valid (`DebertaV2ForSequenceClassification`, `num_labels=2`, `dtype=float32`)
- `model.safetensors`: Valid (**703.54 MB**), loaded cleanly with `local_files_only=True, use_safetensors=True`
- `tokenizer_config.json` & `tokenizer.json` (7.95 MB): Loaded cleanly with `use_fast=True` (no `spm.model` required)
- Live forward pass verified on 4 custom cases + all 10 perturbation conditions (see `LIVE_INFERENCE_REPORT.md` and `LIVE_TEST_RESULTS.json`).

## 2. Reference Seed-42 Metrics (`results/seed42_predictions.json`)
| Condition | Accuracy | Macro-F1 | ECE (10-bin) |
|---|---:|---:|---:|
| `clean` | **0.6271** | **0.5669** | **0.0869** |
| `irrelevance_low` (30%) | **0.4966** | **0.4890** | **0.1877** |
| `irrelevance_medium` (50%) | **0.4313** | **0.4313** | **0.2446** |
| `irrelevance_high` (70%) | **0.4433** | **0.4369** | **0.2122** |

## 3. Full 582-Sample Reproduction Status
- The raw RAGTruth dataset files (`source_info.jsonl`, `response.jsonl`) are **not** present in `rag-verification-calibration/data/` (only `.gitkeep` exists).
- Therefore, exact sample-by-sample re-evaluation of the 582 held-out summaries against `results/seed42_predictions.json` **remains pending** until the dataset files are placed in `data/ragtruth/`.
- Reference-only metrics are **not** claimed as live dataset reproduction.
