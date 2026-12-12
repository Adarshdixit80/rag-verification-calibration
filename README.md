# Calibration and Reliability of RAG Verification Systems under Evidence Perturbations

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Abstract

Retrieval-Augmented Generation (RAG) systems rely on verification modules to
flag unsupported or contradictory claims. Existing hallucination detectors
report strong accuracy on benchmarks such as RAGTruth, but their calibration —
whether a verifier's confidence actually tracks its correctness — is rarely
examined, and almost never examined under degraded evidence. This project
investigates a question prior work does not directly address: when a RAG
verifier expresses confidence in an answer, how reliable is that confidence
when the retrieved evidence itself is incomplete, contradictory, or
irrelevant?

We build a controlled evidence-perturbation framework (three operator types —
deletion, contradiction, irrelevance — at three severities each), fine-tune a
DeBERTa-v3-base verifier on RAGTruth with a strictly leakage-free train/test
split, and systematically measure accuracy, macro-F1, and Expected Calibration
Error (ECE) across ten evaluation conditions. We find that deletion and
contradiction perturbations degrade the verifier gracefully and roughly
proportionally to severity, but irrelevance perturbation causes a
disproportionate collapse in both accuracy and calibration. These findings are
validated across three independent training seeds with bootstrap confidence
intervals and significance tests, a majority-class baseline, an
evidence-reliance ablation, a manual perturbation-label audit, and an
evaluation of temperature scaling as a calibration fix — which improves
calibration in every condition but does not close the gap between clean and
irrelevance-perturbed evidence. A confidence-threshold (abstention) analysis
further shows that raising the confidence threshold improves selective
accuracy on clean evidence as expected, but is non-monotonic and unreliable
under evidence irrelevance, with direct implications for the safety of
confidence-based abstention in deployed RAG verification systems.

---

## Project Structure

```
rag-verification-calibration/
├── data/                  # Data loading scripts (no raw data files tracked)
├── notebooks/             # Kaggle and Jupyter notebooks (full pipeline)
├── report/                # Research paper draft, LaTeX source
├── results/               # Experimental outcomes
│   ├── figures/           # Generated calibration curves & plots
│   ├── raw_logs/          # Raw run logs and inference traces
│   └── tables/            # Formatted performance and ECE metric tables
├── src/                   # Core research source code
│   ├── __init__.py
│   ├── calibration.py     # Calibration metrics (ECE, MCE, reliability diagrams, Platt/temperature scaling)
│   ├── data_loader.py     # Dataset ingestion and preprocessing pipelines
│   ├── evaluate.py        # End-to-end evaluation routines and reporting
│   ├── perturbations.py   # Systematic evidence perturbation operators
│   └── train_verifier.py  # Training and fine-tuning routines for verification models
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup Instructions

### 1. Prerequisites

- Python 3.10 or higher
- (Optional) CUDA-compatible GPU for accelerated training and inference

### 2. Environment Setup

```bash
# On Linux/macOS
python3 -m venv venv
source venv/bin/activate

# On Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Secrets

Training and pushing results from a Kaggle notebook requires a `GITHUB_TOKEN`
secret (Kaggle Add-ons → Secrets) with push access to this repository.

---

## Pipeline Overview

1. **Data Preparation**: load and label RAGTruth examples ([`src/data_loader.py`](src/data_loader.py)); the held-out test split is carved out *before* any training call to avoid train/test leakage.
2. **Evidence Perturbation**: generate deletion, contradiction, and irrelevance perturbations at three severities ([`src/perturbations.py`](src/perturbations.py)).
3. **Verifier Training**: fine-tune the DeBERTa-v3-base verifier, 3 independent seeds, checkpoint-safe cleanup callback ([`src/train_verifier.py`](src/train_verifier.py)).
4. **Calibration**: ECE, Brier score, NLL, reliability diagrams, and temperature scaling ([`src/calibration.py`](src/calibration.py)).
5. **Evaluation**: bootstrap confidence intervals, significance tests, evidence-reliance ablation, naive baselines, abstention analysis, and exported tables/figures ([`src/evaluate.py`](src/evaluate.py)).

Full, reproducible, single-run notebooks are in [`notebooks/`](notebooks/).

---

## Results

All numbers below are from the leakage-free pipeline (test set strictly held
out from training and checkpoint selection), three-seed mean ± std where
applicable. Full per-condition tables are in [`results/`](results/).

| Condition | Verifier Macro-F1 (mean ± std) | Majority-Class F1 |
|---|---|---|
| Clean | 0.5817 ± 0.0135 | 0.4289 |
| Deletion (high) | 0.5240 ± 0.0228 | 0.4289 |
| Contradiction (high) | 0.5747 ± 0.0192 | 0.4289 |
| Irrelevance (low) | 0.4970 ± 0.0113 | 0.4289 |
| Irrelevance (high) | 0.4280 ± 0.0119 | 0.4289 |

**Key findings:**
- Irrelevance perturbation causes a disproportionately sharp drop in both
  accuracy and calibration compared to deletion or contradiction, even at low
  severity (significant via bootstrap test, 95% CI excludes zero).
- An evidence-reliance ablation (training with evidence blanked out) confirms
  the verifier substantially relies on evidence content rather than
  answer-side surface patterns alone.
- Naive baselines (majority-class, TF–IDF cosine similarity) achieve higher
  raw accuracy than the trained verifier but far lower macro-F1, illustrating
  that accuracy is a misleading metric under this dataset's class imbalance.
- Temperature scaling ($T = 1.677$) improves calibration (lower ECE) in every
  condition, but does not close the relative gap between clean and
  irrelevance-perturbed evidence.
- Confidence-based abstention behaves as expected on clean evidence
  (monotonically increasing selective accuracy with higher thresholds) but is
  non-monotonic and unreliable under evidence irrelevance — a safety-relevant
  finding for deployed RAG verification systems.

See [`report/`](report/) for the full paper and discussion.

---

## Citation

```bibtex
@misc{rag_verification_calibration,
  title={Calibration and Reliability of RAG Verification Systems under Evidence Perturbations},
  author={Dixit, Adarsh and Singh, Abhay Pratap and Rao, Ankush and Yadav, Aman and Singh, Akash},
  year={2026}
}
```
