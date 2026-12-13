# Research Methodology — VeriRAG

1. **Leakage-Free Splitting**: RAGTruth CNN/DailyMail responses are partitioned by source article so the 97 test source articles (582 responses) never appear in training or validation.
2. **Fine-Tuning**: `microsoft/deberta-v3-base` is fine-tuned with class-weighted `CrossEntropyLoss` for 6 epochs across 3 independent seeds (`42`, `123`, `7`).
3. **Controlled Perturbations**: Ten evaluation conditions are constructed using `src/perturbations.py`: `clean`, `deletion` (low/med/high), `contradiction` (low/med/high), and `irrelevance` (30%/50%/70%).
4. **Calibration & Metrics**: Accuracy, Macro-F1, mean confidence, 10-bin ECE, MCE, Brier score, and NLL are evaluated across all conditions. Post-hoc temperature scaling (`T = 1.6773`) is fitted strictly on the seed-42 validation set.
5. **Statistical Validation**: Bootstrap 95% confidence intervals and paired significance tests compare clean vs. perturbed conditions alongside naive baselines (majority, random, TF-IDF) and a no-evidence ablation.
6. **Selective Prediction**: Threshold-based and fixed-coverage abstention curves measure selective accuracy, selective risk, and review workload across clean and perturbed evidence.
