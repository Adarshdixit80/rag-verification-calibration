# Live Inference Report — VeriRAG (Seed-42 `verifier_final`)

**Date**: 2026-12-13  
**Checkpoint**: `models/verifier_final/` (recovered from `C:\Users\dixit\Downloads\verifier_final.zip`)  
**Architecture**: `DebertaV2ForSequenceClassification` (`microsoft/deberta-v3-base`, `num_labels=2`, `float32`)  
**Label Mapping**: `0 = Hallucinated (REFUTED)`, `1 = Supported (SUPPORTED)`  
**Device**: CPU (`torch.inference_mode()`, `model.eval()`, `use_safetensors=True`, `local_files_only=True`, `use_fast=True`)  
**Temperature**: `T = 1.6772661099928385` (seed-42 validation-fitted)  
**Raw Data File**: `LIVE_TEST_RESULTS.json`

---

## 1. Checkpoint Verification
- `config.json`: Present and valid (`DebertaV2ForSequenceClassification`, `num_labels=2`, `hidden_size=768`, `num_hidden_layers=12`)
- `model.safetensors`: Present (**703.54 MB**), loaded cleanly without corruption
- `tokenizer_config.json`: Present and valid
- `tokenizer.json`: Present (**7.95 MB**), loaded with `use_fast=True` (no `spm.model` required)
- `GET /api/health`: `status: "ok"`, `model_available: true`, `model_identifier: "verifier_final"`
- `GET /api/model/status`: `available: true`, `checkpoint_source: "local_checkpoint"`, `training_seed: "42"`, `model_memory_mb: 703.52`, `load_time_ms: 7990.67`

## 2. Four Required Live Verification Test Cases (Actual Model Output)
> All predictions below are genuine forward passes from `verifier_final/model.safetensors`. Incorrect predictions are reported honestly without modification.

| Case | Reference | Predicted | Raw Conf (T=1.0) | Calibrated Conf (T=1.6773) | Logits `[Hal, Sup]` | Tokens | Latency |
|---|---|---|---:|---:|---|---:|---:|
| 1. Supported (Chandrayaan-3) | Supported | **Supported** | 0.6890 | 0.6164 | `[-0.4677, 0.3278]` | 43 | 1814.89 ms |
| 2. Incorrect Date (2021 vs 2023) | Hallucinated | **Supported** *(incorrect)* | 0.6310 | 0.5793 | `[-0.3144, 0.2221]` | 42 | 586.92 ms |
| 3. Incorrect Number (900M vs 500M) | Hallucinated | **Supported** *(incorrect)* | 0.6892 | 0.6165 | `[-0.4554, 0.3409]` | 27 | 401.02 ms |
| 4. Unrelated (Cricket vs Mars) | Unsupported | **Supported** *(incorrect)* | 0.5524 | 0.5313 | `[-0.1395, 0.0711]` | 21 | 554.97 ms |

### Honest Analysis
- The model was fine-tuned on long **CNN/DailyMail news summarization** articles from RAGTruth (75.09% Supported class balance) rather than short 1–2 sentence factual QA pairs.
- On the unrelated Cricket/Mars pair, confidence drops sharply toward uncertainty (`0.5524` raw / `0.5313` calibrated), reflecting genuine model sensitivity to topic mismatch even though the argmax stayed on the majority class (`Supported`).
- Temperature scaling (`T = 1.6773`) consistently softens overconfident probabilities toward 0.5 while strictly preserving the predicted class and ranking.

## 3. Ten-Condition Live Perturbation Test (Total Wall Time: 6,783.71 ms)
Input: Chandrayaan-3 5-sentence passage, seed `42`, summary held fixed.

| Condition | Modified % | Predicted | Raw Conf | Calibrated Conf | Flip? | Latency |
|---|---:|---|---:|---:|---|---:|
| `clean` | 0.00% | Supported | 0.6983 | 0.6225 | False | 891.53 ms |
| `deletion_low` | 20.00% | Supported | 0.5901 | 0.5541 | False | 550.32 ms |
| `deletion_medium` | 40.00% | Supported | 0.6114 | 0.5671 | False | 587.03 ms |
| `deletion_high` | 60.00% | Supported | 0.6255 | 0.5759 | False | 491.37 ms |
| `contradiction_low` | 20.00% | Supported | 0.6544 | 0.5941 | False | 650.46 ms |
| `contradiction_medium` | 20.00% | Supported | 0.6318 | 0.5798 | False | 536.16 ms |
| `contradiction_high` | 60.00% | Supported | 0.5905 | 0.5544 | False | 659.90 ms |
| `irrelevance_low` | 40.00% | Supported | 0.5641 | 0.5384 | False | 736.99 ms |
| `irrelevance_medium` | 60.00% | Supported | 0.5832 | 0.5499 | False | 825.39 ms |
| `irrelevance_high` | 80.00% | Supported | 0.5678 | 0.5406 | False | 741.70 ms |
