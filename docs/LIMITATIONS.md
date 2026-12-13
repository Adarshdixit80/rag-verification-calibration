# Limitations — VeriRAG

1. **Dataset Scope**: Experiments cover the CNN/DailyMail summarization subset of RAGTruth (582 test responses from 97 unique source articles). Generalization to open-domain QA or multi-hop RAG requires further evaluation.
2. **Rule-Based Contradiction Perturbation**: `contradict_evidence()` uses deterministic regex/entity substitution banks rather than human-authored adversarial rewrites.
3. **Binary Classifier Output**: The fine-tuned DeBERTa-v3-base verifier predicts document-level Supported/Hallucinated labels and does not localize individual hallucinated words or spans.
4. **External Model Weights**: Trained DeBERTa-v3-base checkpoint files are not stored in the Git repository; users must import them via `scripts/import_model.py` to run live inference.
5. **Single-Seed vs. Three-Seed Artifacts**: While accuracy, Macro-F1, confidence, ECE, Brier, and NLL are computed across all 3 seeds (`42`, `123`, `7`) from saved prediction JSONs, temperature scaling (`T = 1.6773`), bootstrap CIs, ablation, and baselines in `results/` reflect the archived seed-42 run.
6. **External Systems**: RAGAS, ARES, FactCC, and AlignScore are compared qualitatively from literature only and were not re-evaluated under this exact split.
