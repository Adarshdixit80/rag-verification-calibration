# 5-Minute Faculty Demonstration Script — VeriRAG

**0:00 – 0:45 | Problem Statement & Overview Dashboard**
- Open **Overview** (`/`). Explain the research question: *When retrieved evidence is degraded, does a RAG verifier's confidence remain trustworthy?*
- Highlight the 3-seed metrics computed live from `results/seed*_predictions.json`: Clean accuracy `0.6638`, Macro-F1 `0.5817`, ECE `0.0506` vs. Irrelevance (Medium, 50% replacement) accuracy `0.4227`, confidence `0.6927`, ECE `0.2700` (over 5× worse calibration).

**0:45 – 1:45 | Evidence Perturbation Playground (Core Innovation)**
- Open **Evidence Playground** (`/playground`).
- Select **Irrelevance (Medium)** with seed `42` and click **Apply**. Show the purple-highlighted distractor sentences injected by the exact `src/perturbations.py` engine while the summary stays fixed.
- Click **Run All 10 Conditions** to show deterministic sentence modification percentages and token count shifts across all 10 conditions.

**1:45 – 2:30 | Calibration Lab & Reliability Diagrams**
- Open **Calibration Lab** (`/calibration`). Drag the temperature slider between `1.0000`, `1.6773`, and `3.0000`.
- Explain that `softmax(logits / T)` strictly preserves class predictions and ranking — lowering ECE without increasing accuracy.
- Open **Reliability Analysis** (`/reliability`). Toggle 5 / 10 / 15 bins and open one of the unmodified archived PNG figures in fullscreen.

**2:30 – 3:30 | Model Comparison & Class Imbalance**
- Open **Model Comparison** (`/comparison`). Point out why the Majority Class baseline gets `0.7509` accuracy yet `0.4289` Macro-F1 (detects zero hallucinations), and why the no-evidence ablation proves the model relies on retrieved context.

**3:30 – 4:15 | Selective Prediction & Safety**
- Open **Selective Prediction** (`/selective`). Compare **Clean** vs **Irrelevance (Medium)** as you drag the threshold slider τ from `0.50` to `0.90`. Show monotonic improvement on Clean versus non-monotonic collapse under Irrelevance.

**4:15 – 5:00 | Live Verification, Integrity & Exports**
- Open **Live Verification** (`/verify`) to show the honest checkpoint availability indicator and `scripts/import_model.py` flow (no fake predictions).
- Open **Experiment Results** (`/experiments`) and demonstrate **CSV / JSON / PDF** export, then finish on **Research Paper** (`/paper`).
