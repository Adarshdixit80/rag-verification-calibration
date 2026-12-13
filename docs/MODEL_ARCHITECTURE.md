# Model Architecture — VeriRAG

- **Backbone**: `microsoft/deberta-v3-base` (`AutoModelForSequenceClassification`, `num_labels=2`)
- **Input Format**: Cross-encoder pair `[CLS] Evidence / Source Article [SEP] Generated Summary / Answer [SEP]`
- **Max Length**: 512 tokens with truncation
- **Label Mapping**: `0 = REFUTED (Hallucinated)`, `1 = SUPPORTED (Faithful)`
- **Loss Function**: Class-weighted `CrossEntropyLoss` (`compute_class_weight("balanced")`) implemented in `WeightedTrainer` (`src/train_verifier.py`) to prevent majority-class collapse on imbalanced RAGTruth data (75.09% Supported vs 24.91% Hallucinated)
- **Precision**: `float32` (with optional `bf16` on supported GPUs; `fp16` disabled to prevent DeBERTa-v3 NaN gradients)
- **Training Protocol**: 6 epochs, 3 independent seeds (`42`, `123`, `7`), strictly leakage-free test split (97 unique source articles / 582 responses)
- **Post-hoc Calibration**: Temperature scaling `softmax(logits / T)` with `T = 1.6773` fitted on the seed-42 validation set (never on test labels)
- **Inference Mode**: `model.eval()` inside `torch.inference_mode()`, cached once per worker
