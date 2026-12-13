"""Build scripts/seed42_order.csv and verify exact alignment with results/seed42_predictions.json."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_ragtruth  # noqa: E402


def main() -> None:
    df = load_ragtruth(
        data_dir=REPO_ROOT / "data" / "ragtruth",
        max_samples=3500,
        download_if_missing=False,
    )
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    print(f"Total selected: {len(df)}")
    print(f"Train pool:     {len(train_df)}")
    print(f"Test summaries: {len(test_df)}")
    print(f"Test articles:  {test_df['source_id'].nunique()}")
    print(f"Test Supported: {int((test_df['label'] == 1).sum())}")
    print(f"Test Halluc.:   {int((test_df['label'] == 0).sum())}")
    per_art = test_df.groupby("source_id").size()
    print(f"Summaries/article: min={per_art.min()}, max={per_art.max()}")

    arch = json.loads((REPO_ROOT / "results" / "seed42_predictions.json").read_text(encoding="utf-8"))
    arch_labels = arch["clean"]["labels"]
    fresh_labels = test_df["label"].tolist()

    exact_match = (len(fresh_labels) == len(arch_labels)) and all(
        a == b for a, b in zip(fresh_labels, arch_labels)
    )
    mismatches = sum(1 for a, b in zip(fresh_labels, arch_labels) if a != b)
    print(f"\nAlignment with results/seed42_predictions.json['clean']['labels']:")
    print(f"  Lengths: fresh={len(fresh_labels)}, archived={len(arch_labels)}")
    print(f"  Exact label order match: {exact_match} (mismatches: {mismatches})")

    out_csv = REPO_ROOT / "scripts" / "seed42_order.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "response_id", "source_id", "label"])
        for i, row in test_df.iterrows():
            writer.writerow([i, row["response_id"], row["source_id"], int(row["label"])])
    print(f"Saved: {out_csv} ({len(test_df)} rows)")


if __name__ == "__main__":
    main()
