# Faculty Demonstration Guide — VeriRAG

Click **"Start Research Demo"** in the top navigation bar at any time to launch the interactive **10-step guided demonstration** modal that automatically navigates to each page.

| Step | Route | What to Explain |
|---|---|---|
| 1. Research Problem | `/` | Why RAG verifier calibration matters when retrieved evidence degrades. |
| 2. Original Evidence | `/verify` | Cross-encoder premise formatting: `[CLS] Evidence [SEP] Summary [SEP]` (512 tokens). |
| 3. Generated Summary | `/verify` | Binary RAGTruth labels (`1 = Supported`, `0 = Hallucinated`). |
| 4. Real Verification | `/verify` | Four separate status indicators (`Backend Online`, `Research Data Available`, `AI Model Loaded`, `Live Inference Available`). Honest historical fallback when weights are absent. |
| 5. Evidence Modification | `/playground` | Exact deterministic operators from `src/perturbations.py` (Deletion, Contradiction, Irrelevance). |
| 6. Prediction Comparison | `/playground` | Run all 10 conditions; download experiment CSV/JSON; inspect token & sentence diffs. |
| 7. Confidence Calibration | `/calibration` | Temperature scaling `softmax(logits / T)` with `T = 1.6773` (seed 42); class/ranking preserved. |
| 8. Reliability Diagram | `/reliability` | Interactive 5/10/15-bin diagram (empty bins flagged) + 3 unmodified original PNG figures. |
| 9. Baseline Comparison | `/comparison` | Majority class gets `0.7509` accuracy yet `0.4289` Macro-F1 (zero hallucination recall). |
| 10. Research Conclusion | `/selective` | Irrelevance collapses accuracy (`0.6638 → 0.4227`) while confidence stays high (`~0.6927`), inflating ECE 5× (`0.0506 → 0.2700`). |

> Historical research examples are always explicitly labeled and never presented as live model predictions.
