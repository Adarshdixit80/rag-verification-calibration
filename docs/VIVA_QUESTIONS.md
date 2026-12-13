# Technical Viva Questions & Answers — VeriRAG (52 Questions)

### A. Retrieval-Augmented Generation & Hallucination Detection
1. **What is Retrieval-Augmented Generation (RAG)?** A framework that retrieves external documents at inference time and conditions an LLM on them to reduce hallucination and ground answers in evidence.
2. **What is a RAG verifier?** A secondary classification model that checks whether a generated answer/summary is faithfully supported by the retrieved evidence passage.
3. **What is hallucination in summarization?** Generating claims, dates, entities, or numbers that are unsupported by or contradict the source article.
4. **Why isn't RAG alone enough to eliminate hallucinations?** Retrievers can return incomplete, outdated, or irrelevant passages, and LLMs can still fabricate details even with relevant context.
5. **What dataset is used in this project?** RAGTruth (ParticleMedia/RAGTruth), focusing on the CNN/DailyMail summarization subset.
6. **How are binary labels constructed from RAGTruth?** Responses with 0 human-annotated hallucination spans are labeled `1` (`SUPPORTED`); those with ≥1 span are labeled `0` (`REFUTED` / `Hallucinated`).
7. **How big is the evaluation split?** 3,500 selected responses: 2,918 training pool and 582 held-out test responses across 97 unique source articles.
8. **What is train/test leakage and how did you prevent it?** Splitting responses from the same source article across train and test lets the model memorize articles. We held out the 97 test source articles before any training or checkpoint selection.

### B. DeBERTa-v3, Transformers & Tokenization
9. **Which model architecture is fine-tuned?** `microsoft/deberta-v3-base` (`AutoModelForSequenceClassification` with `num_labels=2`).
10. **Why choose DeBERTa-v3 over BERT or RoBERTa?** DeBERTa-v3 uses disentangled relative positional attention and ELECTRA-style Replaced Token Detection pre-training, improving NLI and factual verification performance.
11. **What is the input sequence format?** Cross-encoder pair: `[CLS] Evidence / Source Article [SEP] Generated Summary / Answer [SEP]`.
12. **What is `max_length` and what happens to longer articles?** `max_length = 512` tokens with truncation enabled. Both live inference and the perturbation playground report token counts and truncation status.
13. **What tokenizer does DeBERTa-v3 use?** SentencePiece-based tokenizer via `AutoTokenizer.from_pretrained`.
14. **Why is `fp16` disabled during DeBERTa-v3 training?** DeBERTa-v3 is known to produce NaN gradients under `fp16` mixed precision. We train in `float32` (or `bf16` when supported by GPU).
15. **What does `model.eval()` and `torch.inference_mode()` do?** Disables dropout layers and autograd graph construction for deterministic, faster, lower-memory inference.

### C. Training, Weighted Cross-Entropy & Class Imbalance
16. **How many training epochs and seeds were used?** 6 epochs across 3 independent random seeds (`42`, `123`, `7`).
17. **What is the class distribution on the test set?** 437 Supported (75.09%) and 145 Hallucinated (24.91%).
18. **What is weighted cross-entropy loss?** Standard cross-entropy scaled inversely by class frequency (`weight_i = N / (K * count_i)`), implemented in `WeightedTrainer`.
19. **Why is weighted cross-entropy needed?** Without it, imbalanced datasets encourage majority-class collapse where the model predicts `SUPPORTED` for almost every sample.
20. **Why is raw accuracy misleading here?** Always predicting `SUPPORTED` achieves `0.7509` accuracy while detecting **zero** hallucinations (`Macro-F1 = 0.4289`).
21. **What is Macro-F1?** The unweighted mean of per-class F1 scores for Supported and Hallucinated, treating both classes equally regardless of frequency.
22. **What did the no-evidence ablation show?** Removing evidence reduced Macro-F1 from `0.5669` to `0.4817` (`-0.0852`) while raising accuracy to `0.7216`, proving the full verifier relies on evidence content.

### D. Calibration, Temperature Scaling & Metrics
23. **What is model calibration?** Alignment between predicted confidence and true empirical accuracy (e.g., among 70%-confident predictions, ~70% should be correct).
24. **What is softmax?** A function mapping raw logits `z` to probabilities: `exp(z_i) / sum(exp(z_j))`.
25. **What is Expected Calibration Error (ECE)?** The sample-weighted average of `|accuracy(b) - confidence(b)|` across uniform confidence bins (10 bins in our study).
26. **What is Maximum Calibration Error (MCE)?** The worst-case gap `|accuracy(b) - confidence(b)|` among all non-empty bins.
27. **What is the Brier score?** Mean squared error between predicted probability and binary ground-truth label. It is a strictly proper scoring rule.
28. **What is Negative Log-Likelihood (NLL)?** Binary cross-entropy loss `-log p(y_true | x)`. It strongly penalizes overconfident wrong predictions.
29. **What is temperature scaling?** Post-hoc calibration applying `softmax(logits / T)` with a single scalar `T > 0` fitted on a validation set.
30. **What was the optimal temperature found?** `T = 1.6773` (`1.6772661099928385`) fitted on the seed-42 validation set.
31. **Does temperature scaling improve accuracy?** No. For any `T > 0`, dividing logits by `T` strictly preserves the argmax class and binary confidence ranking.
32. **Why should temperature never be fitted on test labels?** Fitting `T` on the test set leaks test information and yields optimistically biased calibration estimates.
33. **What happens to empty bins in reliability diagrams?** They are explicitly marked as empty (`count = 0`, `observed_accuracy = null`) rather than treated as 0% accuracy.

### E. Evidence Perturbations & Key Findings
34. **What are the three perturbation operators?** `delete_evidence` (pruning), `contradict_evidence` (factual/entity/date/number swaps), and `make_irrelevant` (cross-domain distractor sentence replacement).
35. **What are the three severity levels for irrelevance?** Low = 30%, Medium = 50%, High = 70% sentence replacement.
36. **Why are perturbations deterministic?** Every operator accepts an explicit `seed` controlling a local `random.Random(seed)` instance.
37. **How does clean performance compare to 50% irrelevance (3-seed mean)?** Clean: Acc `0.6638`, F1 `0.5817`, Conf `0.7090`, ECE `0.0506`. Irrelevance Medium: Acc `0.4227`, F1 `0.4224`, Conf `0.6927`, ECE `0.2700`.
38. **What is the core novelty of this research?** Evaluating **calibration and selective prediction safety** across controlled evidence degradation, revealing disproportionate overconfidence collapse under irrelevance.
39. **Why might a prediction flip after deletion be justified?** If a supporting sentence is removed from the evidence, the summary is no longer verifiable from the remaining context, so rejecting it can be correct.
40. **Why shouldn't accuracy, F1, or ECE be computed on a single example?** They are dataset-level statistical aggregates over multiple labeled samples.

### F. Bootstrap CIs & Selective Prediction
41. **Why use bootstrap confidence intervals?** To quantify uncertainty without assuming parametric normality; our seed-42 significance tests check whether the 95% CI of accuracy differences excludes zero.
42. **What is selective prediction (abstention)?** Automatically accepting predictions with confidence ≥ threshold `τ` and deferring lower-confidence cases to human review.
43. **What are coverage and selective risk?** Coverage is the fraction of retained samples; selective risk is `1 - selective_accuracy` on those retained samples.
44. **What happens when coverage is zero?** Selective accuracy and selective risk are mathematically undefined (`null` / `Undefined` in the UI).
45. **What safety risk did selective prediction reveal?** Under clean evidence, higher thresholds monotonically raise selective accuracy. Under irrelevance, selective accuracy becomes non-monotonic and unreliable.

### G. Software Architecture, API & Deployment
46. **Why FastAPI for the backend?** Native async support, automatic Pydantic request validation, OpenAPI/Swagger documentation (`/docs`), and seamless Python ML integration.
47. **How is the database structured?** SQLAlchemy ORM with SQLite for local development and PostgreSQL URL support for production (`PredictionRecord` table).
48. **How do you protect user privacy?** User-submitted articles and summaries are **not** stored in the database or logged unless the user explicitly consents via checkbox.
49. **What happens when the model checkpoint is missing?** The backend returns `model_available: false` with honest import instructions — never substituting an untrained classifier or fake probabilities.
50. **How is the frontend structured?** React + TypeScript + Vite + Tailwind CSS + TanStack Query + React Router + Recharts, organized into 12 dashboard routes.
51. **How is the app deployed?** Dockerfiles for frontend (Nginx) and backend (Uvicorn), `docker-compose.yml`, `.env.example`, and GitHub Actions CI workflow.
52. **What are the future directions?** Extending to open-domain QA, human-authored adversarial perturbations, span-level hallucination localization, and training-time uncertainty estimation (e.g., deep ensembles / conformal prediction).
