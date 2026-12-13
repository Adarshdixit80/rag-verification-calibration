# Model Performance Report — VeriRAG (`verifier_final`, CPU)

**Date**: 2026-12-13  
**Hardware / Runtime**: Local Windows CPU, Python 3.13.1, PyTorch 2.14.1, Transformers 5.19.0  

| Metric | Measured Value |
|---|---:|
| Model checkpoint file (`model.safetensors`) | **703.54 MB** |
| Tokenizer file (`tokenizer.json`) | **7.95 MB** |
| Parameter memory footprint | **703.52 MB** (`float32`) |
| Peak process RAM (`PeakWorkingSet64`, PID 17152) | **985.3 MB** (~1.0 GB) |
| One-time model load time (cold startup) | **7,990.67 ms** (~8.0 s) |
| First single prediction latency (warm-up) | **1,814.89 ms** (43 tokens) |
| Subsequent single prediction latency (avg) | **~514 ms** (21–42 tokens) |
| Full 10-condition perturbation latency (wall time) | **6,783.71 ms** (~678 ms/condition) |
| Device | **CPU** (auto-detects CUDA when available) |

## Deployment Implications
- Allocate **≥2 GB RAM** on cloud inference hosts (e.g., Hugging Face Docker Space CPU Basic 16 GB RAM) to safely accommodate peak runtime memory, concurrent requests, and longer 512-token inputs.
- Model loading occurs **once per worker** at startup (`lifespan`) and is reused across requests inside `torch.inference_mode()`.
