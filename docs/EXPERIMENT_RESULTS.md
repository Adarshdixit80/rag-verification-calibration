# Experiment Results Summary — VeriRAG

All 3-seed metrics below are computed directly from `results/seed42_predictions.json`, `results/seed123_predictions.json`, and `results/seed7_predictions.json` (n = 582 test responses per seed, 10-bin ECE):

| Condition | Mean Acc | Mean Macro-F1 | Mean Conf | Mean ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|
| Clean Evidence | 0.6638 | 0.5817 | 0.7090 | 0.0506 | 0.2112 | 0.6104 |
| Deletion (High) | 0.5470 | 0.5240 | 0.6633 | 0.1209 | 0.2591 | 0.7162 |
| Contradiction (High) | 0.6363 | 0.5747 | 0.6937 | 0.0778 | 0.2237 | 0.6381 |
| Irrelevance (Low · 30%) | 0.5069 | 0.4970 | 0.6850 | 0.1806 | 0.2908 | 0.7920 |
| Irrelevance (Medium · 50%) | 0.4227 | 0.4224 | 0.6927 | 0.2700 | 0.3334 | 0.8886 |
| Irrelevance (High · 70%) | 0.4450 | 0.4280 | 0.6907 | 0.2457 | 0.3196 | 0.8578 |

Seed-42 archived artifacts (`phase4_full_results.json`, `calibration_metrics_phase9.json`, `temperature_scaling_comparison.json`, `bootstrap_ci.json`, `significance_tests.json`) are kept distinctly labeled in the application UI and API.
