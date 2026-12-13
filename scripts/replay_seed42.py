"""Replay and validate models/verifier_final against archived results/seed42_predictions.json.

Supports:
  python scripts/replay_seed42.py --check-data
  python scripts/replay_seed42.py --smoke
  python scripts/replay_seed42.py --replacement

Uses actual PyTorch inference from models/verifier_final/ (local_files_only=True,
use_safetensors=True, use_fast=True, model.eval(), torch.inference_mode()).
Never copies archived predictions as fresh predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data_loader import load_ragtruth  # noqa: E402
from src.perturbations import make_irrelevant  # noqa: E402
from app.services.metrics import compute_ece, scale_binary_confidence  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "ragtruth"
MODEL_DIR = REPO_ROOT / "models" / "verifier_final"
RESULTS_PATH = REPO_ROOT / "results" / "seed42_predictions.json"
ORDER_CSV = REPO_ROOT / "scripts" / "seed42_order.csv"
CACHE_PATH = REPO_ROOT / "scripts" / "_replay_seed42_cache.json"

TEMPERATURE_SEED42 = 1.6772661099928385
MAX_LENGTH = 512


def load_test_df():
    df = load_ragtruth(data_dir=DATA_DIR, max_samples=3500, download_if_missing=False)
    return df[df["split"] == "test"].reset_index(drop=True)


def load_archived() -> Dict[str, Any]:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def load_model_and_tokenizer():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR), local_files_only=True, use_safetensors=True
    )
    model.to(device)
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[MODEL] Loaded {MODEL_DIR.name} on device={device} in {load_ms:.1f} ms")
    return model, tokenizer, device


def predict_batch(model, tokenizer, device, evidences: List[str], summaries: List[str], batch_size: int = 16):
    import torch

    all_preds: List[int] = []
    all_raw_confs: List[float] = []
    all_cal_confs: List[float] = []
    all_logits: List[List[float]] = []

    n = len(evidences)
    t_start = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc = tokenizer(
            text=evidences[start:end],
            text_pair=summaries[start:end],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc).logits.float().cpu()
            raw_probs = torch.softmax(logits, dim=-1)
            cal_probs = torch.softmax(logits / TEMPERATURE_SEED42, dim=-1)

        preds = torch.argmax(raw_probs, dim=-1).numpy()
        for i, p in enumerate(preds):
            pi = int(p)
            all_preds.append(pi)
            all_raw_confs.append(float(raw_probs[i, pi].item()))
            all_cal_confs.append(float(cal_probs[i, pi].item()))
            all_logits.append([float(logits[i, 0].item()), float(logits[i, 1].item())])

        if (end % 128 == 0) or end == n:
            elapsed = time.perf_counter() - t_start
            print(f"  Progress: {end:3d}/{n} ({elapsed:.1f}s elapsed)")

    return {
        "preds": all_preds,
        "raw_confs": all_raw_confs,
        "cal_confs": all_cal_confs,
        "logits": all_logits,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }


def cmd_check_data() -> None:
    test_df = load_test_df()
    arch = load_archived()
    arch_labels = arch["clean"]["labels"]
    fresh_labels = test_df["label"].tolist()
    exact = fresh_labels == arch_labels
    print("=== CHECK DATA ===")
    print(f"Test rows:       {len(test_df)}")
    print(f"Unique articles: {test_df['source_id'].nunique()}")
    print(f"Supported (1):   {int((test_df['label'] == 1).sum())}")
    print(f"Hallucinated(0): {int((test_df['label'] == 0).sum())}")
    print(f"Order matches results/seed42_predictions.json: {exact}")
    print(f"Order CSV exists: {ORDER_CSV.is_file()}")
    if not exact:
        sys.exit(1)


def cmd_smoke() -> None:
    test_df = load_test_df()
    arch = load_archived()
    arch_preds = np.asarray(arch["clean"]["preds"])
    arch_confs = np.asarray(arch["clean"]["confidences"])
    arch_labels = np.asarray(arch["clean"]["labels"])

    sup_idx = np.where(arch_preds == 1)[0][:6].tolist()
    hal_idx = np.where(arch_preds == 0)[0][:6].tolist()
    chosen = sup_idx + hal_idx

    model, tokenizer, device = load_model_and_tokenizer()
    evidences = [str(test_df.iloc[i]["evidence_or_context"]).strip() for i in chosen]
    summaries = [str(test_df.iloc[i]["answer"]).strip() for i in chosen]
    out = predict_batch(model, tokenizer, device, evidences, summaries, batch_size=6)

    print("\n=== SMOKE TEST (6 Archived Supported + 6 Archived Hallucinated) ===")
    pred_counts = {0: 0, 1: 0}
    matches = 0
    for k, idx in enumerate(chosen):
        fp = out["preds"][k]
        ap = int(arch_preds[idx])
        fc = out["raw_confs"][k]
        ac = float(arch_confs[idx])
        pred_counts[fp] += 1
        if fp == ap:
            matches += 1
        print(
            f"  row={idx:3d} | true={int(arch_labels[idx])} | arch_pred={ap} (c={ac:.4f}) | "
            f"fresh_pred={fp} (raw={fc:.4f}, cal={out['cal_confs'][k]:.4f}) | logits={[round(x, 4) for x in out['logits'][k]]}"
        )
    print(f"\nSmoke prediction counts: Supported(1)={pred_counts[1]}, Hallucinated(0)={pred_counts[0]}")
    print(f"Agreement with archived seed42 preds: {matches}/12 ({matches/12:.1%})")


def cmd_replacement() -> None:
    test_df = load_test_df()
    arch = load_archived()
    model, tokenizer, device = load_model_and_tokenizer()

    clean_ev = [str(x).strip() for x in test_df["evidence_or_context"]]
    summaries = [str(x).strip() for x in test_df["answer"]]
    labels = np.asarray(test_df["label"].tolist(), dtype=np.int64)

    print("\n=== FULL REPLAY: CLEAN (582 samples) ===")
    clean_out = predict_batch(model, tokenizer, device, clean_ev, summaries, batch_size=16)

    print("\n=== FULL REPLAY: IRRELEVANCE MEDIUM 50% (582 samples) ===")
    irr_ev = [make_irrelevant(ev, severity="medium", seed=42 + i) for i, ev in enumerate(clean_ev)]
    irr_out = predict_batch(model, tokenizer, device, irr_ev, summaries, batch_size=16)

    report_payload: Dict[str, Any] = {}
    mismatches_rows: List[Dict[str, Any]] = []

    for cond_name, res_out in [("clean", clean_out), ("irrelevance_medium", irr_out)]:
        fp = np.asarray(res_out["preds"], dtype=np.int64)
        fc = np.asarray(res_out["raw_confs"], dtype=np.float64)
        cc = np.asarray(res_out["cal_confs"], dtype=np.float64)
        ap = np.asarray(arch[cond_name]["preds"], dtype=np.int64)
        ac = np.asarray(arch[cond_name]["confidences"], dtype=np.float64)

        agree = int(np.sum(fp == ap))
        conf_diff = np.abs(fc - ac)

        report_payload[cond_name] = {
            "scope": "LIVE REPLAY from models/verifier_final/model.safetensors (seed 42)",
            "elapsed_sec": res_out["elapsed_sec"],
            "fresh_metrics": {
                "accuracy": float(accuracy_score(labels, fp)),
                "macro_f1": float(f1_score(labels, fp, average="macro", zero_division=0)),
                "ece_raw": compute_ece(labels, fp, fc, 10),
                "ece_calibrated_T1_6773": compute_ece(labels, fp, cc, 10),
                "mean_confidence_raw": float(np.mean(fc)),
                "predicted_supported": int(np.sum(fp == 1)),
                "predicted_hallucinated": int(np.sum(fp == 0)),
            },
            "archived_metrics": {
                "accuracy": float(accuracy_score(labels, ap)),
                "macro_f1": float(f1_score(labels, ap, average="macro", zero_division=0)),
                "ece": compute_ece(labels, ap, ac, 10),
                "mean_confidence": float(np.mean(ac)),
                "predicted_supported": int(np.sum(ap == 1)),
                "predicted_hallucinated": int(np.sum(ap == 0)),
            },
            "comparison": {
                "prediction_agreement_count": agree,
                "prediction_agreement_rate": float(agree / len(labels)),
                "mismatch_count": int(len(labels) - agree),
                "mean_abs_conf_diff": float(np.mean(conf_diff)),
                "max_abs_conf_diff": float(np.max(conf_diff)),
            },
            "confusion_matrix_fresh": confusion_matrix(labels, fp).tolist(),
            "confusion_matrix_archived": confusion_matrix(labels, ap).tolist(),
            "classification_report_fresh": classification_report(
                labels, fp, target_names=["Hallucinated", "Supported"], output_dict=True, zero_division=0
            ),
        }

        for i in range(len(labels)):
            if fp[i] != ap[i]:
                mismatches_rows.append(
                    {
                        "condition": cond_name,
                        "row": i,
                        "response_id": test_df.iloc[i]["response_id"],
                        "source_id": test_df.iloc[i]["source_id"],
                        "true_label": int(labels[i]),
                        "archived_pred": int(ap[i]),
                        "archived_conf": round(float(ac[i]), 6),
                        "fresh_pred": int(fp[i]),
                        "fresh_raw_conf": round(float(fc[i]), 6),
                        "fresh_cal_conf": round(float(cc[i]), 6),
                        "abs_conf_diff": round(float(conf_diff[i]), 6),
                    }
                )

    (REPO_ROOT / "CLASSIFICATION_REPORT.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    with (REPO_ROOT / "PREDICTION_MISMATCHES.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "condition", "row", "response_id", "source_id", "true_label",
                "archived_pred", "archived_conf", "fresh_pred", "fresh_raw_conf",
                "fresh_cal_conf", "abs_conf_diff",
            ],
        )
        writer.writeheader()
        writer.writerows(mismatches_rows)

    # Save fresh raw predictions for plotting CONFUSION_MATRIX.png
    CACHE_PATH.write_text(
        json.dumps(
            {
                "clean": clean_out,
                "irrelevance_medium": irr_out,
                "labels": labels.tolist(),
            }
        ),
        encoding="utf-8",
    )

    print("\n=== FULL REPLAY SUMMARY ===")
    for k in ("clean", "irrelevance_medium"):
        fm = report_payload[k]["fresh_metrics"]
        am = report_payload[k]["archived_metrics"]
        cp = report_payload[k]["comparison"]
        print(
            f"[{k}] FRESH: acc={fm['accuracy']:.4f} f1={fm['macro_f1']:.4f} ece={fm['ece_raw']:.4f} "
            f"(cal={fm['ece_calibrated_T1_6773']:.4f}) sup={fm['predicted_supported']} hal={fm['predicted_hallucinated']}"
        )
        print(
            f"[{k}] ARCH : acc={am['accuracy']:.4f} f1={am['macro_f1']:.4f} ece={am['ece']:.4f} "
            f"sup={am['predicted_supported']} hal={am['predicted_hallucinated']}"
        )
        print(
            f"[{k}] AGREE: {cp['prediction_agreement_count']}/582 ({cp['prediction_agreement_rate']:.2%}) | "
            f"mismatches={cp['mismatch_count']} | mean|dConf|={cp['mean_abs_conf_diff']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay and validate models/verifier_final on RAGTruth test split")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replacement", action="store_true")
    args = parser.parse_args()

    if args.check_data:
        cmd_check_data()
    if args.smoke:
        cmd_smoke()
    if args.replacement:
        cmd_replacement()
    if not (args.check_data or args.smoke or args.replacement):
        parser.print_help()


if __name__ == "__main__":
    main()
