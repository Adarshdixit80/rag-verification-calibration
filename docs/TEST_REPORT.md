# Test Report — VeriRAG

## Backend Pytest Suite (`backend/tests/test_api_and_metrics.py`)
- **Command**: `pytest rag-verification-calibration/backend/tests -v`
- **Result**: **20 passed in 15.94s** (exit code 0)
- **Regression Verification**:
  - `clean` (3-seed mean): Acc `0.6638`, Macro-F1 `0.5817`, Conf `0.7090`, ECE `0.0506`, Brier `0.2112`, NLL `0.6104` — **EXACT MATCH**
  - `irrelevance_low` (30%): Acc `0.5069`, Macro-F1 `0.4970`, Conf `0.6850`, ECE `0.1806` — **EXACT MATCH**
  - `irrelevance_medium` (50%): Acc `0.4227`, Macro-F1 `0.4224`, Conf `0.6927`, ECE `0.2700`, Brier `0.3334`, NLL `0.8886` — **EXACT MATCH**
  - `irrelevance_high` (70%): Acc `0.4450`, Macro-F1 `0.4280`, Conf `0.6907`, ECE `0.2457` — **EXACT MATCH**
- **Functional Tests**:
  - Temperature scaling class preservation & ranking preservation
  - ECE calculation and explicit empty bin handling
  - Zero-coverage selective accuracy undefined (`None`)
  - Deterministic perturbation reproduction across all 9 operator × severity combinations
  - All REST API routes, unmodified PNG serving, CSV/JSON/PDF export, history endpoints, and honest missing-checkpoint behavior

## Frontend Build & Vitest Suite
- **Build Command**: `npm --prefix rag-verification-calibration/frontend run build`
- **Result**: TypeScript compilation (`tsc`) + Vite production bundle succeeded with 0 errors (`dist/assets/index-DPh3M2-9.js`)
- **Test Command**: `npm --prefix rag-verification-calibration/frontend test`
- **Result**: **3 passed (1 test file)** in 5.91s
