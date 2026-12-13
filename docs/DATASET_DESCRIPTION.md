# Dataset Description — RAGTruth

- **Dataset**: RAGTruth (ParticleMedia/RAGTruth) — CNN/DailyMail Summarization domain
- **Loader**: `src/data_loader.py` maps raw `source_info.jsonl` and `response.jsonl` into a unified schema (`question_or_claim`, `evidence_or_context`, `answer`, `label`)
- **Labeling Rule**: `label = 1 (SUPPORTED)` if `len(hallucination_spans) == 0`, else `label = 0 (HALLUCINATED)`
- **Research Split**:
  - Total selected responses: 3,500
  - Training pool: 2,918
  - Held-out test responses: 582
  - Held-out test source articles: 97
- **Class Imbalance (Test Set)**:
  - Supported (Class 1): 437 / 582 (75.09%)
  - Hallucinated (Class 0): 145 / 582 (24.91%)
  - Majority-class baseline accuracy: `0.7509`, Macro-F1: `0.4289`
