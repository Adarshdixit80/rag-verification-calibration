"""Model validation CLI for comparing an imported checkpoint against results/seed42_predictions.json.

Usage:
  python scripts/validate_model.py --model-dir models/verifier_final --seed 42
  python scripts/validate_model.py --check-reference-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.ml.model_manager import validate_checkpoint_directory  # noqa: E402
from app.services.metrics import compute_ece  # noqa: E402


def print_reference_targets() -> None:
    pred_path = REPO_ROOT / "results" / "seed42_predictions.json"
    data = json.loads(pred_path.read_text(encoding="utf-8"))
    print("=== Reference Seed-42 Targets (from results/seed42_predictions.json) ===")
    for cond in ("clean", "irrelevance_low", "irrelevance_medium", "irrelevance_high"):
        d = data[cond]
        y = np.asarray(d["labels"])
        p = np.asarray(d["preds"])
        c = np.asarray(d["confidences"])
        print(
            f"  {cond:20s} | acc={accuracy_score(y, p):.4f} | "
            f"macro_f1={f1_score(y, p, average='macro'):.4f} | "
            f"ece={compute_ece(y, p, c, 10):.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate imported DeBERTa-v3-base checkpoint")
    parser.add_argument("--model-dir", default="models/verifier_final")
    parser.add_argument("--check-reference-only", action="store_true")
    args = parser.parse_args()

    print_reference_targets()
    if args.check_reference_only:
        return

    model_dir = (REPO_ROOT / args.model_dir).resolve() if not Path(args.model_dir).is_absolute() else Path(args.model_dir).resolve()
    report = validate_checkpoint_directory(model_dir)
    print("\n=== Checkpoint Directory Validation ===")
    print(f"Directory: {model_dir}")
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        print("\n[STATUS] Checkpoint missing or incomplete. Live model validation cannot proceed yet.")
        sys.exit(2)
    print("\n[OK] Checkpoint structure is valid. Run with your RAGTruth test JSONL to compare full predictions.")


if __name__ == "__main__":
    main()
