# Full Dataset Validation Report — VeriRAG (Step 3F)

**Date**: 2026-12-13  
**Checkpoint**: `models/verifier_final/model.safetensors` (**703.54 MB**, valid `DebertaV2ForSequenceClassification`, `num_labels=2`)  
**Status**: **Partial — Full 582-Sample Live Replay BLOCKED by Missing Local Files**

---

## 1. File Verification Checklist
| Required File | Status | Notes |
|---|---|---|
| `data/ragtruth/source_info.jsonl` | **MISSING** | Not found in workspace or `Downloads/` |
| `data/ragtruth/response.jsonl` | **MISSING** | Not found in workspace or `Downloads/` |
| `scripts/replay_seed42.py` | **MISSING** | Not found in workspace or `Downloads/` |
| `scripts/seed42_order.csv` | **MISSING** | Not found in workspace or `Downloads/` |
| `models/verifier_final/model.safetensors` | **OK** | 737,719,272 bytes (703.54 MB) |
| `results/seed42_predictions.json` | **OK** | 273,831 bytes |
| `report/RAG-21.pdf` | **OK** | Recovered from `Downloads\RAG-21.pdf` (693,575 bytes) |

Because the four dataset/replay files are not present locally, `python scripts/replay_seed42.py --check-data`, `--smoke`, and `--replacement` could **not** be executed. Full 582-sample live replay and `PREDICTION_MISMATCHES.csv` remain **pending** until those files are placed in the repository.

---

## 2. Scientific Investigation: Why Live Predictions Skewed `Supported`
1. **Tokenizer & Input Formatting Verified Identical**:
   - `tokenizer_keys`: `['input_ids', 'token_type_ids', 'attention_mask']`
   - Tokens: `['[CLS]', '▁Evidence', '▁sentence', '.', '[SEP]', '▁Summary', '▁sentence', '.', '[SEP]']`
   - Matches `src/train_verifier.py` exactly (`text=evidence`, `text_pair=summary`, `max_length=512`, `truncation=True`).
2. **Weights & Training History Verified (`models/verifier_final/log_history.json`)**:
   - Epoch 1: `eval_pred_positive_ratio = 1.0000`, `eval_f1_macro = 0.4203`
   - Epoch 2: `eval_pred_positive_ratio = 0.9900`, `eval_f1_macro = 0.4374`
   - Epoch 3: `eval_pred_positive_ratio = 0.9100`, `eval_f1_macro = 0.5141`
   - **Epoch 4 (Best)**: `eval_pred_positive_ratio = 0.6025`, `eval_f1_macro = 0.5603`, `eval_loss = 0.7016`
   - Epoch 5: `eval_pred_positive_ratio = 0.7525`, `eval_f1_macro = 0.5499`
   - **Epoch 6 (Final)**: `eval_pred_positive_ratio = 0.7375`, `eval_f1_macro = 0.5389`, `eval_loss = 0.7538`
3. **Diagnostic Inference on 18 Archived `audit_samples.json` Examples**:
   - Result: **18 Supported / 0 Hallucinated** (note: `audit_samples.json` itself is 14 Supported / 4 Hallucinated and evidence text is truncated to 300 characters).
   - **Key Finding**: Inspecting `model.safetensors` directly revealed:
     - `classifier.weight`: `shape=[2, 768]`, `std=0.020236` (`norm=0.792840`)
     - `classifier.bias`: `[+6.68e-05, -6.68e-05]`
   - This tiny, near-zero classification margin (`logits` between `-0.62` and `+0.49`) strongly suggests **two hypotheses to test immediately once `source_info.jsonl` & `response.jsonl` are added**:
     1. **`verifier_final.zip` may contain the Epoch 6 / final-step weights or a heavily majority-biased checkpoint**, rather than the exact Epoch 4 checkpoint that produced `results/seed42_predictions.json` (362 Supported / 220 Hallucinated).
     2. **Distribution shift**: short custom prompts (21–43 tokens) and 300-char truncated snippets in `audit_samples.json` are much shorter than full CNN/DailyMail RAGTruth articles.

## 3. Archived Seed-42 Reference Metrics (`results/seed42_predictions.json`)
See `CLASSIFICATION_REPORT.json` for full confusion matrices and per-class precision/recall/F1.
- **`clean`**: Accuracy `0.6271`, Macro-F1 `0.5669`, ECE `0.0869` | Predicted: **362 Supported / 220 Hallucinated**
- **`irrelevance_medium` (50% replacement)**: Accuracy `0.4313`, Macro-F1 `0.4313`, ECE `0.2446`

## 4. Fixes Completed in This Step
1. Copied `C:\Users\dixit\Downloads\RAG-21.pdf` → `rag-verification-calibration/report/RAG-21.pdf` (693,575 bytes).
2. Deduplicated `discovered_checkpoints` in `backend/app/ml/model_manager.py`.
3. Ensured `validation_report.num_labels` is never `null` (populated from `model.config.num_labels`).
4. Updated `import_instructions` so `tokenizer.json` is listed as primary and `spm.model` is optional.

## 5. Next Required Action to Complete Full 582-Sample Replay
Place these four files in the project directory:
- `rag-verification-calibration/data/ragtruth/source_info.jsonl`
- `rag-verification-calibration/data/ragtruth/response.jsonl`
- `rag-verification-calibration/scripts/replay_seed42.py`
- `rag-verification-calibration/scripts/seed42_order.csv`

Then run `replay_seed42.py --check-data`, `--smoke`, and `--replacement` to produce the full live mismatch analysis (`PREDICTION_MISMATCHES.csv`).
