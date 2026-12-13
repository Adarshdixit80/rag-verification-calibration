# Multi-Model Consensus Evaluation — VeriRAG

**Date**: 2026-12-13  
**Voting Rule**: Majority vote across 3 independent fine-tuned DeBERTa-v3-base checkpoints (`42`, `123`, `7`): `≥2` votes determine the final label.  

## 1. Live Checkpoint Verification (ALL 3 LOADED)
| Folder | Seed | Size | SHA-256 Verified | Temperature |
|---|---|---:|---|---|
| `models/verifier_final/` | 42 | 737,719,272 bytes | Recovered local Kaggle export | `T = 1.6772661099928385` (fitted) |
| `models/verifier_seed123/` | 123 | 737,719,272 bytes | **`f56f07c5a45bb813fb2c82989129523003d073980cb6e57cbb84a2cb25b1d05a`** | `T = 1.0` (raw) |
| `models/verifier_seed7/` | 7 | 737,719,272 bytes | **`67608efb21380c88a345fc983228f05b353f8e0c15a3724ad46ff11ddae05b3c`** | `T = 1.0` (raw) |

- **`GET /api/consensus/status`**: `live_consensus_available: true (3/3)`
- **Peak Process RAM (all 3 models loaded)**: **`1,139.1 MB`** (memory-mapped `safetensors`)
- **First-call latency (incl. lazy-loading seeds 123 & 7)**: **`15,227.58 ms`**
- **Warm 3-model consensus latency (CPU)**: **`~1.7–3.2 s`**

## 2. Live 3-Model Majority Vote Test Results
- **Test 1 — B.B. King Supported**: `Supported` (**Unanimous 3/3**)
  - Seed 42: `Supported` (raw `0.6204`, cal `0.5727`, `644.14 ms`)
  - Seed 123: `Supported` (raw `0.7044`, `358.89 ms`)
  - Seed 7: `Supported` (raw `0.6207`, `735.64 ms`)
- **Test 2 — Unrelated Cricket vs Mars**: `Supported` (**Unanimous 3/3**, near-random uncertainty)
  - Seed 42: `Supported` (raw `0.5524`, `1225.44 ms`)
  - Seed 123: `Supported` (raw `0.5217`, `1091.33 ms`)
  - Seed 7: `Supported` (raw `0.5303`, `603.16 ms`)

## 3. Historical 3-Seed Majority Vote Across All 10 Conditions (`n=582`)
| Condition | Consensus Acc | Macro-F1 | ECE (10-bin) | Unanimous (3/3) | Split (2/3) |
|---|---:|---:|---:|---:|---:|
| Clean Evidence | **68.56%** | 0.6033 | 0.0327 | 438 / 582 | 144 / 582 |
| Deletion (Low) | 68.38% | 0.6050 | 0.0349 | 424 / 582 | 158 / 582 |
| Deletion (Medium) | 59.11% | 0.5467 | 0.0991 | 390 / 582 | 192 / 582 |
| Deletion (High) | 52.58% | 0.5082 | 0.1376 | 389 / 582 | 193 / 582 |
| Contradiction (Low) | 68.56% | 0.6049 | 0.0342 | 439 / 582 | 143 / 582 |
| Contradiction (Medium) | 68.73% | 0.6108 | 0.0406 | 432 / 582 | 150 / 582 |
| Contradiction (High) | 66.67% | 0.6111 | 0.0358 | 367 / 582 | 215 / 582 |
| Irrelevance (Low · 30%) | **50.86%** | 0.5010 | 0.1764 | 435 / 582 | 147 / 582 |
| Irrelevance (Medium · 50%) | **41.41%** | 0.4140 | 0.2786 | 461 / 582 | 121 / 582 |
| Irrelevance (High · 70%) | **43.64%** | 0.4207 | 0.2543 | 465 / 582 | 117 / 582 |
