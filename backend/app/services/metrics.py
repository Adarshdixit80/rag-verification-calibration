"""Pure calibration, classification, and selective prediction metric utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)


def softmax_with_temperature(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    """Apply positive temperature scaling: softmax(logits / T)."""
    t = max(float(temperature), 1e-6)
    arr = np.asarray(logits, dtype=np.float64) / t
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp)
    return [float(x) for x in probs]


def compute_ece(
    labels: np.ndarray,
    preds: np.ndarray,
    confidences: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) with uniform confidence bins."""
    n = len(labels)
    if n == 0:
        return 0.0
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if np.any(mask):
            bin_acc = float(np.mean(correct[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_reliability_bins(
    labels: np.ndarray,
    preds: np.ndarray,
    confidences: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, Any]]:
    """Build reliability diagram bins, explicitly marking empty bins."""
    n = len(labels)
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        center = (lo + hi) / 2.0
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append(
                {
                    "bin_index": i,
                    "lower": round(lo, 4),
                    "upper": round(hi, 4),
                    "center": round(center, 4),
                    "count": 0,
                    "fraction": 0.0,
                    "is_empty": True,
                    "mean_confidence": None,
                    "observed_accuracy": None,
                    "calibration_gap": None,
                }
            )
        else:
            mean_conf = float(np.mean(confidences[mask]))
            obs_acc = float(np.mean(correct[mask]))
            bins.append(
                {
                    "bin_index": i,
                    "lower": round(lo, 4),
                    "upper": round(hi, 4),
                    "center": round(center, 4),
                    "count": count,
                    "fraction": round(count / n, 6) if n > 0 else 0.0,
                    "is_empty": False,
                    "mean_confidence": round(mean_conf, 6),
                    "observed_accuracy": round(obs_acc, 6),
                    "calibration_gap": round(mean_conf - obs_acc, 6),
                }
            )
    return bins


def compute_classification_and_calibration_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    confidences: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute complete suite of classification and calibration metrics."""
    # Reconstruct P(class=1 | x) from predicted class and confidence
    p_pos = np.where(preds == 1, confidences, 1.0 - confidences)
    p_pos = np.clip(p_pos, 1e-7, 1.0 - 1e-7)

    acc = float(accuracy_score(labels, preds))
    f1_mac = float(f1_score(labels, preds, average="macro", zero_division=0))
    prec_mac = float(precision_score(labels, preds, average="macro", zero_division=0))
    rec_mac = float(recall_score(labels, preds, average="macro", zero_division=0))
    prec_sup = float(precision_score(labels, preds, pos_label=1, zero_division=0))
    rec_sup = float(recall_score(labels, preds, pos_label=1, zero_division=0))
    prec_hal = float(precision_score(labels, preds, pos_label=0, zero_division=0))
    rec_hal = float(recall_score(labels, preds, pos_label=0, zero_division=0))
    mean_conf = float(np.mean(confidences))
    ece = compute_ece(labels, preds, confidences, n_bins=n_bins)
    brier = float(brier_score_loss(labels, p_pos))
    nll = float(log_loss(labels, p_pos, labels=[0, 1]))

    bins = compute_reliability_bins(labels, preds, confidences, n_bins=n_bins)
    non_empty_gaps = [abs(b["calibration_gap"]) for b in bins if not b["is_empty"] and b["calibration_gap"] is not None]
    mce = float(max(non_empty_gaps)) if non_empty_gaps else 0.0

    return {
        "n_samples": int(len(labels)),
        "accuracy": acc,
        "macro_f1": f1_mac,
        "precision_macro": prec_mac,
        "recall_macro": rec_mac,
        "supported_precision": prec_sup,
        "supported_recall": rec_sup,
        "hallucinated_precision": prec_hal,
        "hallucinated_recall": rec_hal,
        "mean_confidence": mean_conf,
        "calibration_gap": mean_conf - acc,
        "ece": ece,
        "mce": mce,
        "brier_score": brier,
        "nll": nll,
        "predicted_supported": int(np.sum(preds == 1)),
        "predicted_hallucinated": int(np.sum(preds == 0)),
        "actual_supported": int(np.sum(labels == 1)),
        "actual_hallucinated": int(np.sum(labels == 0)),
    }


def scale_binary_confidence(confidence: float, temperature: float) -> float:
    """Temperature-scale a binary max-probability confidence via inverse sigmoid logit difference.

    For binary classification with max prob c >= 0.5, the logit margin is delta = log(c / (1-c)).
    After dividing logits by T, the scaled confidence is sigmoid(delta / T).
    Positive temperature scaling strictly preserves the predicted class and ranking.
    """
    c = float(np.clip(confidence, 1e-6, 1.0 - 1e-6))
    t = max(float(temperature), 1e-6)
    logit_diff = np.log(c / (1.0 - c))
    return float(1.0 / (1.0 + np.exp(-logit_diff / t)))


def compute_selective_prediction_stats(
    labels: np.ndarray,
    preds: np.ndarray,
    confidences: np.ndarray,
    threshold: float = 0.70,
    mode: str = "threshold",
    target_coverage: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute selective prediction metrics at a confidence threshold or fixed coverage."""
    total = int(len(labels))
    if total == 0:
        return {
            "total": 0,
            "retained": 0,
            "deferred": 0,
            "coverage": 0.0,
            "selective_accuracy": None,
            "selective_risk": None,
            "review_workload": 0.0,
            "effective_threshold": threshold,
        }

    if mode == "coverage" and target_coverage is not None:
        k = max(0, min(total, int(round(total * float(target_coverage)))))
        if k == 0:
            mask = np.zeros(total, dtype=bool)
            effective_threshold = 1.0
        else:
            order = np.argsort(-confidences, kind="mergesort")
            chosen = order[:k]
            mask = np.zeros(total, dtype=bool)
            mask[chosen] = True
            effective_threshold = float(confidences[chosen[-1]])
    else:
        effective_threshold = float(threshold)
        mask = confidences >= effective_threshold

    retained = int(np.sum(mask))
    deferred = total - retained
    coverage = float(retained / total)
    review_workload = float(deferred / total)

    if retained == 0:
        sel_acc: Optional[float] = None
        sel_risk: Optional[float] = None
    else:
        sel_acc = float(np.mean(preds[mask] == labels[mask]))
        sel_risk = float(1.0 - sel_acc)

    return {
        "total": total,
        "retained": retained,
        "deferred": deferred,
        "coverage": round(coverage, 6),
        "selective_accuracy": round(sel_acc, 6) if sel_acc is not None else None,
        "selective_risk": round(sel_risk, 6) if sel_risk is not None else None,
        "review_workload": round(review_workload, 6),
        "effective_threshold": round(effective_threshold, 6),
    }


def compute_selective_curve(
    labels: np.ndarray,
    preds: np.ndarray,
    confidences: np.ndarray,
    thresholds: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate selective accuracy, risk, coverage across a grid of confidence thresholds."""
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.linspace(0.50, 0.98, 25)]
    rows: List[Dict[str, Any]] = []
    for th in thresholds:
        stats = compute_selective_prediction_stats(labels, preds, confidences, threshold=float(th), mode="threshold")
        rows.append(
            {
                "threshold": float(th),
                "retained": stats["retained"],
                "deferred": stats["deferred"],
                "coverage": stats["coverage"],
                "selective_accuracy": stats["selective_accuracy"],
                "selective_risk": stats["selective_risk"],
                "review_workload": stats["review_workload"],
            }
        )
    return rows
