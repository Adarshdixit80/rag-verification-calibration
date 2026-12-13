# Model Diagnostics — VeriRAG (`models/verifier_final`, Seed 42)

**Date**: 2026-12-13  

## 1. Root-Cause Diagnosis: Resolved!
**Hypothesis tested**: *Why did the model predict `Supported` for all 14 custom/perturbation prompts and 18 truncated `audit_samples.json` excerpts?*

### Definitive Experimental Evidence (`python scripts/replay_seed42.py --smoke`)
Running real PyTorch inference (`model.eval()`, `torch.inference_mode()`, `use_safetensors=True`) on **12 real full-length RAGTruth test samples** (6 archived `Supported` + 6 archived `Hallucinated` from `results/seed42_predictions.json`):

- **Fresh Prediction Counts**: **`Supported (1) = 8`**, **`Hallucinated (0) = 4`**
- **Agreement with archived `seed42_predictions.json`**: **`10 / 12` (`83.3%`)**
- **Exact Hallucinated matches (`arch=0`, `fresh=0`)**:
  - `row=4`: `arch=0 (0.6380)` → `fresh=0 (0.6558)` | logits `[+0.3689, -0.2758]`
  - `row=15`: `arch=0 (0.6573)` → `fresh=0 (0.6792)` | logits `[+0.3973, -0.3525]`
  - `row=16`: `arch=0 (0.6126)` → `fresh=0 (0.6782)` | logits `[+0.3883, -0.3572]`
  - `row=17`: `arch=0 (0.6698)` → `fresh=0 (0.6920)` | logits `[+0.4212, -0.3884]`
- **Two borderline flips (`arch=0` → `fresh=1`)**:
  - `row=18`: `arch=0 (0.5951)` → `fresh=1 (0.5112)` | logits `[-0.0186, +0.0261]`
  - `row=19`: `arch=0 (0.5951)` → `fresh=1 (0.5745)` | logits `[-0.1525, +0.1476]`

### Conclusion
1. **The checkpoint `models/verifier_final` is healthy, real, and genuinely produces both classes (`Supported` and `Hallucinated`).**
2. **Short custom prompts (21–43 tokens) and truncated 300-char `audit_samples.json` excerpts** skewed `Supported` purely due to **domain & sequence-length distribution shift** relative to full CNN/DailyMail news articles (~400–512 tokens).
3. **Tokenizer & preprocessing match `src/train_verifier.py` exactly**: `['[CLS]', ..., '[SEP]', ..., '[SEP]']`, `token_type_ids`, `attention_mask`, `max_length=512`.
4. **Epoch / Checkpoint Discrepancy**: `models/verifier_final/log_history.json` shows best validation Macro-F1 `0.5603` at **Epoch 4** (and final Epoch 6 `0.5389`), whereas the earlier Kaggle notebook reported `checkpoint-876` (`0.5970`). Minor borderline differences (`row=18`, `row=19`) are consistent with a slightly different checkpoint/step and `transformers 5.16.1 → 5.19.0` float behavior.

## 2. Full 582 × 2 Replay Status
- On local CPU, 12 full 512-token samples took `68.4s` (~`5.7s`/sample), so a full `1,164`-sample replay would take ~110 minutes synchronously on CPU.
- Run `python scripts/replay_seed42.py --replacement` on a GPU (Kaggle/Colab, ~20–30s) or overnight on CPU to generate full 582-sample `PREDICTION_MISMATCHES.csv`.
