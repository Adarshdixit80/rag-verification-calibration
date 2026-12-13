# Baseline Comparison — VeriRAG

From `results/baseline_comparison_phase7.json`, `results/ablation_phase6.json`, and 3-seed prediction files:

| System | Scope | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Majority Class (`SUPPORTED`) | Test set (n=582) | 0.7509 | 0.4289 |
| Uniform Random Guess | Seed 42 (n=582) | 0.5137 | 0.4843 |
| TF-IDF Cosine Similarity | Seed 42 (n=582) | 0.7491 | 0.4283 |
| No-Evidence Ablation | Seed 42 (n=582) | 0.7216 | 0.4817 |
| DeBERTa-v3-base (Clean) | Seed 42 (n=582) | 0.6271 | 0.5669 |
| DeBERTa-v3-base (Clean) | 3-Seed Mean | 0.6638 | 0.5817 |

External systems (RAGAS, ARES, FactCC, AlignScore) are compared only qualitatively in literature without head-to-head quantitative claims because they were not re-evaluated under this split.
