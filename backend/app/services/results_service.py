"""Loader and aggregator for all archived research artifacts in results/.

Preserves original files verbatim (read-only) and distinguishes:
- 3-seed aggregate metrics computed directly from seed42/seed123/seed7_predictions.json
- Seed-42-only archived artifacts (phase4, phase6, phase7, phase9, temperature scaling, abstention, bootstrap CI)
"""

from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.config import get_settings
from app.services.metrics import (
    compute_classification_and_calibration_metrics,
    compute_reliability_bins,
    compute_selective_curve,
    compute_selective_prediction_stats,
    scale_binary_confidence,
)

CONDITION_ORDER: List[str] = [
    "clean",
    "deletion_low",
    "deletion_medium",
    "deletion_high",
    "contradiction_low",
    "contradiction_medium",
    "contradiction_high",
    "irrelevance_low",
    "irrelevance_medium",
    "irrelevance_high",
]

CONDITION_LABELS: Dict[str, str] = {
    "clean": "Clean Evidence",
    "deletion_low": "Deletion (Low)",
    "deletion_medium": "Deletion (Medium)",
    "deletion_high": "Deletion (High)",
    "contradiction_low": "Contradiction (Low)",
    "contradiction_medium": "Contradiction (Medium)",
    "contradiction_high": "Contradiction (High)",
    "irrelevance_low": "Irrelevance (Low · 30%)",
    "irrelevance_medium": "Irrelevance (Medium · 50%)",
    "irrelevance_high": "Irrelevance (High · 70%)",
}

SEEDS: List[str] = ["42", "123", "7"]


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN / Infinity floats to None for strict JSON compliance."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


class ResultsService:
    """Read-only service serving and aggregating actual repository experimental artifacts."""

    def __init__(self, results_dir: Optional[Path] = None) -> None:
        self.results_dir = results_dir or get_settings().resolved_results_dir
        self._json_cache: Dict[str, Any] = {}
        self._predictions_cache: Optional[Dict[str, Dict[str, Dict[str, np.ndarray]]]] = None
        self._summary_cache: Optional[List[Dict[str, Any]]] = None

    def _read_json(self, filename: str) -> Any:
        if filename in self._json_cache:
            return self._json_cache[filename]
        path = self.results_dir / filename
        if not path.is_file():
            return None
        raw_text = path.read_text(encoding="utf-8")
        # Handle Python-style NaN in abstention_analysis.json
        data = json.loads(raw_text)
        sanitized = _sanitize_json(data)
        self._json_cache[filename] = sanitized
        return sanitized

    def _read_csv(self, filename: str) -> List[Dict[str, Any]]:
        path = self.results_dir / filename
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def load_all_predictions(self) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
        """Load seed42, seed123, seed7 prediction arrays into numpy structures."""
        if self._predictions_cache is not None:
            return self._predictions_cache
        loaded: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
        for seed in SEEDS:
            raw = self._read_json(f"seed{seed}_predictions.json")
            if not raw:
                continue
            loaded[seed] = {}
            for cond, payload in raw.items():
                loaded[seed][cond] = {
                    "preds": np.asarray(payload["preds"], dtype=np.int64),
                    "labels": np.asarray(payload["labels"], dtype=np.int64),
                    "confidences": np.asarray(payload["confidences"], dtype=np.float64),
                }
        self._predictions_cache = loaded
        return loaded

    def get_artifact_inventory(self) -> List[Dict[str, Any]]:
        """Return list of all expected artifacts and whether they exist on disk."""
        expected = [
            "FINAL_phase5_table.json",
            "MASTER_SUMMARY.json",
            "ablation_phase6.json",
            "abstention_analysis.json",
            "audit_samples.json",
            "baseline_comparison_phase7.json",
            "bootstrap_ci.json",
            "calibration_metrics_phase9.json",
            "majority_baseline.json",
            "paper_table_II.csv",
            "phase4_full_results.json",
            "seed123_predictions.json",
            "seed42_predictions.json",
            "seed7_predictions.json",
            "significance_tests.json",
            "temperature_scaling_comparison.json",
            "reliability_diagrams.png",
            "reliability_diagrams_3seeds.png",
            "reliability_diagrams_all.png",
        ]
        items: List[Dict[str, Any]] = []
        for name in expected:
            p = self.results_dir / name
            items.append(
                {
                    "filename": name,
                    "exists": p.is_file(),
                    "size_bytes": p.stat().st_size if p.is_file() else 0,
                    "type": p.suffix.lstrip(".").lower(),
                }
            )
        return items

    def get_condition_summary(self) -> List[Dict[str, Any]]:
        """Compute full 3-seed aggregated metrics per condition, paired with seed-42 archived artifacts."""
        if self._summary_cache is not None:
            return self._summary_cache

        preds_by_seed = self.load_all_predictions()
        phase5 = self._read_json("FINAL_phase5_table.json") or {}
        phase4 = self._read_json("phase4_full_results.json") or {}
        phase9 = self._read_json("calibration_metrics_phase9.json") or {}
        temp_cmp = self._read_json("temperature_scaling_comparison.json") or {}
        boot_ci = self._read_json("bootstrap_ci.json") or {}

        rows: List[Dict[str, Any]] = []
        for cond in CONDITION_ORDER:
            per_seed: Dict[str, Dict[str, Any]] = {}
            accs, f1s, confs, eces, briers, nlls = [], [], [], [], [], []
            precs_hal, recs_hal, precs_sup, recs_sup = [], [], [], []

            for seed in SEEDS:
                if seed in preds_by_seed and cond in preds_by_seed[seed]:
                    d = preds_by_seed[seed][cond]
                    m = compute_classification_and_calibration_metrics(
                        d["labels"], d["preds"], d["confidences"], n_bins=10
                    )
                    per_seed[seed] = m
                    accs.append(m["accuracy"])
                    f1s.append(m["macro_f1"])
                    confs.append(m["mean_confidence"])
                    eces.append(m["ece"])
                    briers.append(m["brier_score"])
                    nlls.append(m["nll"])
                    precs_hal.append(m["hallucinated_precision"])
                    recs_hal.append(m["hallucinated_recall"])
                    precs_sup.append(m["supported_precision"])
                    recs_sup.append(m["supported_recall"])

            p5 = phase5.get(cond, {})
            p4 = phase4.get(cond, {})
            p9 = phase9.get(cond, {})
            tc = temp_cmp.get(cond, {})
            bc = boot_ci.get(cond, {})

            rows.append(
                {
                    "condition": cond,
                    "label": CONDITION_LABELS.get(cond, cond),
                    "perturbation_type": "clean" if cond == "clean" else cond.split("_")[0],
                    "severity": "none" if cond == "clean" else cond.split("_")[1],
                    "n_samples_per_seed": 582,
                    "n_seeds": len(accs),
                    # 3-seed computed aggregates (exact from seed*_predictions.json)
                    "mean_accuracy": float(np.mean(accs)) if accs else None,
                    "std_accuracy": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                    "mean_macro_f1": float(np.mean(f1s)) if f1s else None,
                    "std_macro_f1": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                    "mean_confidence": float(np.mean(confs)) if confs else None,
                    "std_confidence": float(np.std(confs, ddof=1)) if len(confs) > 1 else 0.0,
                    "mean_ece": float(np.mean(eces)) if eces else None,
                    "std_ece": float(np.std(eces, ddof=1)) if len(eces) > 1 else 0.0,
                    "mean_brier": float(np.mean(briers)) if briers else None,
                    "std_brier": float(np.std(briers, ddof=1)) if len(briers) > 1 else 0.0,
                    "mean_nll": float(np.mean(nlls)) if nlls else None,
                    "std_nll": float(np.std(nlls, ddof=1)) if len(nlls) > 1 else 0.0,
                    "mean_calibration_gap": (float(np.mean(confs)) - float(np.mean(accs))) if (confs and accs) else None,
                    "mean_hallucinated_recall": float(np.mean(recs_hal)) if recs_hal else None,
                    "mean_hallucinated_precision": float(np.mean(precs_hal)) if precs_hal else None,
                    "mean_supported_recall": float(np.mean(recs_sup)) if recs_sup else None,
                    "mean_supported_precision": float(np.mean(precs_sup)) if precs_sup else None,
                    # Archived paper / seed-42 values (kept explicitly separated)
                    "baseline_accuracy": p5.get("baseline_accuracy"),
                    "baseline_macro_f1": p5.get("baseline_macro_f1"),
                    "bootstrap_f1_95ci_seed42": bc.get("f1_ci") or p5.get("macro_f1_95ci"),
                    "bootstrap_acc_95ci_seed42": bc.get("acc_ci"),
                    "archived_seed42_accuracy": p4.get("accuracy"),
                    "archived_seed42_macro_f1": p4.get("macro_f1"),
                    "archived_seed42_ece": p4.get("ece"),
                    "archived_seed42_brier": p9.get("brier_score"),
                    "archived_seed42_nll": p9.get("nll"),
                    "temp_scaling_ece_before_seed42": tc.get("ece_before"),
                    "temp_scaling_ece_after_seed42": tc.get("ece_after"),
                    "temp_scaling_improvement_seed42": tc.get("improvement"),
                    "temp_scaling_best_T": tc.get("best_T"),
                    # Per-seed breakdown
                    "per_seed": per_seed,
                    "provenance": {
                        "three_seed_source": "seed42_predictions.json, seed123_predictions.json, seed7_predictions.json",
                        "three_seed_aggregation": "Unweighted mean and sample std across 3 seeds (582 test items each, 10-bin ECE)",
                        "seed42_archived_source": "phase4_full_results.json, calibration_metrics_phase9.json, temperature_scaling_comparison.json, bootstrap_ci.json",
                    },
                }
            )
        self._summary_cache = rows
        return rows

    def get_dashboard_payload(self) -> Dict[str, Any]:
        """Return complete Overview Dashboard payload strictly backed by repository artifacts."""
        summary = self.get_condition_summary()
        clean = next((r for r in summary if r["condition"] == "clean"), {})
        temp_cmp = self._read_json("temperature_scaling_comparison.json") or {}
        sig_tests = self._read_json("significance_tests.json") or {}
        majority = self._read_json("majority_baseline.json") or {}

        return {
            "metadata": {
                "model_architecture": "DeBERTa-v3-base",
                "dataset": "RAGTruth",
                "domain": "CNN/DailyMail Summarization",
                "total_selected_responses": 3500,
                "training_pool": 2918,
                "test_responses": 582,
                "test_source_articles": 97,
                "training_seeds": [42, 123, 7],
                "num_seeds": 3,
                "num_conditions": 10,
                "max_input_length": 512,
                "training_epochs": 6,
                "optimal_temperature_seed42": temp_cmp.get("clean", {}).get("best_T", 1.6772661099928385),
                "class_balance": {"supported_ratio": 0.750859, "hallucinated_ratio": 0.249141},
            },
            "clean_summary": {
                "accuracy": clean.get("mean_accuracy"),
                "accuracy_std": clean.get("std_accuracy"),
                "macro_f1": clean.get("mean_macro_f1"),
                "macro_f1_std": clean.get("std_macro_f1"),
                "ece": clean.get("mean_ece"),
                "ece_std": clean.get("std_ece"),
                "mean_confidence": clean.get("mean_confidence"),
                "mean_confidence_std": clean.get("std_confidence"),
                "brier_score": clean.get("mean_brier"),
                "brier_std": clean.get("std_brier"),
                "nll": clean.get("mean_nll"),
                "nll_std": clean.get("std_nll"),
                "source": "Computed from seed42/seed123/seed7_predictions.json (3-seed mean ± std)",
            },
            "conditions": summary,
            "majority_baseline": majority,
            "significance_tests": sig_tests,
            "artifact_inventory": self.get_artifact_inventory(),
        }

    def get_condition_detail(self, condition: str) -> Optional[Dict[str, Any]]:
        summary = self.get_condition_summary()
        return next((r for r in summary if r["condition"] == condition), None)

    def get_calibration_payload(self) -> Dict[str, Any]:
        summary = self.get_condition_summary()
        temp_cmp = self._read_json("temperature_scaling_comparison.json") or {}
        phase9 = self._read_json("calibration_metrics_phase9.json") or {}
        best_t = temp_cmp.get("clean", {}).get("best_T", 1.6772661099928385)
        return {
            "fitted_temperature": best_t,
            "temperature_scope": "Seed-42 validation set (never fitted on test labels)",
            "formula": "calibrated_probabilities = softmax(logits / T)",
            "conditions": summary,
            "temperature_scaling_comparison_seed42": temp_cmp,
            "phase9_calibration_seed42": phase9,
        }

    def get_reliability_payload(
        self,
        condition: str = "clean",
        seed: str = "42",
        n_bins: int = 10,
        temperature: float = 1.0,
    ) -> Dict[str, Any]:
        preds_by_seed = self.load_all_predictions()
        n_bins = max(5, min(20, int(n_bins)))

        if seed == "all":
            labels_list, preds_list, confs_list = [], [], []
            for s in SEEDS:
                if s in preds_by_seed and condition in preds_by_seed[s]:
                    d = preds_by_seed[s][condition]
                    labels_list.append(d["labels"])
                    preds_list.append(d["preds"])
                    confs_list.append(d["confidences"])
            if not labels_list:
                return {"error": f"No predictions found for condition={condition}"}
            labels = np.concatenate(labels_list)
            preds = np.concatenate(preds_list)
            confs = np.concatenate(confs_list)
            scope = "3-seed pooled (1,746 predictions: seeds 42, 123, 7)"
        else:
            if seed not in preds_by_seed or condition not in preds_by_seed[seed]:
                return {"error": f"No predictions found for seed={seed}, condition={condition}"}
            d = preds_by_seed[seed][condition]
            labels, preds, confs = d["labels"], d["preds"], d["confidences"]
            scope = f"Single seed {seed} (582 test responses)"

        if abs(temperature - 1.0) > 1e-4:
            scaled_confs = np.asarray([scale_binary_confidence(c, temperature) for c in confs], dtype=np.float64)
        else:
            scaled_confs = confs

        bins = compute_reliability_bins(labels, preds, scaled_confs, n_bins=n_bins)
        metrics = compute_classification_and_calibration_metrics(labels, preds, scaled_confs, n_bins=n_bins)

        return {
            "condition": condition,
            "condition_label": CONDITION_LABELS.get(condition, condition),
            "seed": seed,
            "scope": scope,
            "n_bins": n_bins,
            "temperature": temperature,
            "bins": bins,
            "metrics": metrics,
            "archived_figures": [
                {
                    "id": "reliability_diagrams",
                    "filename": "reliability_diagrams.png",
                    "url": "/api/reliability/figures/reliability_diagrams.png",
                    "title": "Reliability Diagrams (Initial Run)",
                    "description": "Original archived reliability diagram figure from earlier experimental run.",
                },
                {
                    "id": "reliability_diagrams_3seeds",
                    "filename": "reliability_diagrams_3seeds.png",
                    "url": "/api/reliability/figures/reliability_diagrams_3seeds.png",
                    "title": "Reliability Diagrams (3-Seed Experiment)",
                    "description": "Original archived reliability diagrams aggregated across training seeds 42, 123, and 7.",
                },
                {
                    "id": "reliability_diagrams_all",
                    "filename": "reliability_diagrams_all.png",
                    "url": "/api/reliability/figures/reliability_diagrams_all.png",
                    "title": "Reliability Diagrams (All 10 Conditions)",
                    "description": "Original archived reliability diagrams spanning clean and all nine perturbation conditions.",
                },
            ],
        }

    def get_baselines_payload(self) -> Dict[str, Any]:
        baselines = self._read_json("baseline_comparison_phase7.json") or {}
        ablation = self._read_json("ablation_phase6.json") or {}
        majority = self._read_json("majority_baseline.json") or {}
        temp_cmp = self._read_json("temperature_scaling_comparison.json") or {}
        clean_3seed = self.get_condition_detail("clean") or {}
        clean_s42_temp = temp_cmp.get("clean", {})

        rows = [
            {
                "id": "majority_class",
                "name": "Majority Class Baseline",
                "description": "Always predicts SUPPORTED (majority class: 75.09% of test set).",
                "scope": "Test set (n=582)",
                "source": "baseline_comparison_phase7.json / majority_baseline.json",
                "accuracy": baselines.get("majority_class", {}).get("accuracy"),
                "precision": None,
                "recall": None,
                "macro_f1": baselines.get("majority_class", {}).get("macro_f1"),
                "ece": None,
                "brier_score": None,
                "nll": None,
                "coverage": 1.0,
                "selective_accuracy": baselines.get("majority_class", {}).get("accuracy"),
            },
            {
                "id": "random_guess",
                "name": "Uniform Random Baseline",
                "description": "Randomly assigns SUPPORTED or HALLUCINATED with equal probability.",
                "scope": "Test set (n=582, seed 42)",
                "source": "baseline_comparison_phase7.json",
                "accuracy": baselines.get("random_guess", {}).get("accuracy"),
                "precision": None,
                "recall": None,
                "macro_f1": baselines.get("random_guess", {}).get("macro_f1"),
                "ece": None,
                "brier_score": None,
                "nll": None,
                "coverage": 1.0,
                "selective_accuracy": baselines.get("random_guess", {}).get("accuracy"),
            },
            {
                "id": "tfidf_cosine_similarity",
                "name": "TF-IDF Cosine Similarity",
                "description": "Thresholded lexical overlap between evidence passage and generated summary.",
                "scope": "Test set (n=582, seed 42)",
                "source": "baseline_comparison_phase7.json",
                "accuracy": baselines.get("tfidf_cosine_similarity", {}).get("accuracy"),
                "precision": None,
                "recall": None,
                "macro_f1": baselines.get("tfidf_cosine_similarity", {}).get("macro_f1"),
                "ece": None,
                "brier_score": None,
                "nll": None,
                "coverage": 1.0,
                "selective_accuracy": baselines.get("tfidf_cosine_similarity", {}).get("accuracy"),
            },
            {
                "id": "no_evidence_ablation",
                "name": "No-Evidence Ablation (DeBERTa-v3)",
                "description": "Fine-tuned without source evidence context to quantify evidence reliance.",
                "scope": "Single seed 42 (n=582)",
                "source": "ablation_phase6.json",
                "accuracy": ablation.get("trained_without_evidence", {}).get("accuracy"),
                "precision": None,
                "recall": None,
                "macro_f1": ablation.get("trained_without_evidence", {}).get("macro_f1"),
                "ece": None,
                "brier_score": None,
                "nll": None,
                "coverage": 1.0,
                "selective_accuracy": ablation.get("trained_without_evidence", {}).get("accuracy"),
            },
            {
                "id": "deberta_v3_seed42",
                "name": "DeBERTa-v3-base (Seed 42)",
                "description": "Fine-tuned verifier evaluated on clean evidence (archived single-seed run).",
                "scope": "Single seed 42 (n=582)",
                "source": "baseline_comparison_phase7.json / phase4_full_results.json / calibration_metrics_phase9.json",
                "accuracy": baselines.get("our_verifier_deberta_v3", {}).get("accuracy"),
                "precision": clean_3seed.get("per_seed", {}).get("42", {}).get("precision_macro"),
                "recall": clean_3seed.get("per_seed", {}).get("42", {}).get("recall_macro"),
                "macro_f1": baselines.get("our_verifier_deberta_v3", {}).get("macro_f1"),
                "ece": clean_s42_temp.get("ece_before"),
                "brier_score": clean_3seed.get("archived_seed42_brier"),
                "nll": clean_3seed.get("archived_seed42_nll"),
                "coverage": 1.0,
                "selective_accuracy": baselines.get("our_verifier_deberta_v3", {}).get("accuracy"),
            },
            {
                "id": "deberta_v3_temp_scaled",
                "name": "DeBERTa-v3-base + Temp Scaling (T=1.6773)",
                "description": "Post-hoc temperature scaling fitted on validation set (seed 42). Preserves accuracy & Macro-F1.",
                "scope": "Single seed 42 (n=582)",
                "source": "temperature_scaling_comparison.json",
                "accuracy": baselines.get("our_verifier_deberta_v3", {}).get("accuracy"),
                "precision": clean_3seed.get("per_seed", {}).get("42", {}).get("precision_macro"),
                "recall": clean_3seed.get("per_seed", {}).get("42", {}).get("recall_macro"),
                "macro_f1": baselines.get("our_verifier_deberta_v3", {}).get("macro_f1"),
                "ece": clean_s42_temp.get("ece_after"),
                "brier_score": None,
                "nll": None,
                "coverage": 1.0,
                "selective_accuracy": baselines.get("our_verifier_deberta_v3", {}).get("accuracy"),
            },
            {
                "id": "deberta_v3_3seed",
                "name": "DeBERTa-v3-base (3-Seed Mean)",
                "description": "Final fine-tuned verifier aggregated across seeds 42, 123, and 7 on clean evidence.",
                "scope": "3-seed mean (seeds 42, 123, 7; n=582 each)",
                "source": "seed42/seed123/seed7_predictions.json",
                "accuracy": clean_3seed.get("mean_accuracy"),
                "precision": (
                    float(np.mean([clean_3seed["per_seed"][s]["precision_macro"] for s in SEEDS if s in clean_3seed.get("per_seed", {})]))
                    if clean_3seed.get("per_seed") else None
                ),
                "recall": (
                    float(np.mean([clean_3seed["per_seed"][s]["recall_macro"] for s in SEEDS if s in clean_3seed.get("per_seed", {})]))
                    if clean_3seed.get("per_seed") else None
                ),
                "macro_f1": clean_3seed.get("mean_macro_f1"),
                "ece": clean_3seed.get("mean_ece"),
                "brier_score": clean_3seed.get("mean_brier"),
                "nll": clean_3seed.get("mean_nll"),
                "coverage": 1.0,
                "selective_accuracy": clean_3seed.get("mean_accuracy"),
            },
        ]

        literature = [
            {
                "system": "RAGAS (Es et al., 2024)",
                "paradigm": "LLM-as-a-Judge / Reference-free RAG metrics",
                "calibration_evaluated": "No (faithfulness score focus)",
                "perturbation_stress_test": "Not systematically benchmarked under controlled evidence corruption",
                "note": "Qualitative literature comparison only; not re-evaluated on this split.",
            },
            {
                "system": "ARES (Saad-Falcon et al., 2024)",
                "paradigm": "Fine-tuned DeBERTa judges + PPI confidence intervals",
                "calibration_evaluated": "Statistical CIs on system ranking, not per-instance ECE",
                "perturbation_stress_test": "Not focused on retrieval deletion/contradiction/irrelevance curves",
                "note": "Qualitative literature comparison only; not re-evaluated on this split.",
            },
            {
                "system": "FactCC (Kryscinski et al., 2020)",
                "paradigm": "BERT-based binary factual consistency classifier",
                "calibration_evaluated": "Not primary evaluation metric",
                "perturbation_stress_test": "Synthetic error augmentation for training",
                "note": "Qualitative literature comparison only; not re-evaluated on this split.",
            },
            {
                "system": "AlignScore (Zha et al., 2023)",
                "paradigm": "Unified RoBERTa factual alignment metric",
                "calibration_evaluated": "Correlation/AUC focus rather than ECE/Brier",
                "perturbation_stress_test": "Multi-dataset generalization",
                "note": "Qualitative literature comparison only; not re-evaluated on this split.",
            },
            {
                "system": "VeriRAG (This Work)",
                "paradigm": "Class-weighted DeBERTa-v3-base + Temperature Scaling",
                "calibration_evaluated": "Yes (ECE, Brier, NLL, Reliability Diagrams, Selective Risk)",
                "perturbation_stress_test": "Yes (10 conditions: clean + 3 operators x 3 severities)",
                "note": "Evaluated on RAGTruth CNN/DailyMail split (582 test summaries, 97 articles, 3 seeds).",
            },
        ]

        return {
            "models": rows,
            "majority_baseline_raw": majority,
            "ablation_raw": ablation,
            "literature_comparison": literature,
            "class_imbalance_note": (
                "Because 75.09% of the RAGTruth test set is labeled SUPPORTED and only 24.91% is HALLUCINATED, "
                "a trivial majority-class classifier achieves 0.7509 accuracy while detecting ZERO hallucinations "
                "(minority-class recall = 0.0000, Macro-F1 = 0.4289). Macro-F1 and hallucination recall are therefore "
                "essential metrics for evaluating RAG verification reliability."
            ),
        }

    def get_ablation_payload(self) -> Dict[str, Any]:
        ablation = self._read_json("ablation_phase6.json") or {}
        return {
            "ablation": ablation,
            "interpretation": (
                "Training without evidence reduces Macro-F1 from 0.5669 to 0.4817 (-0.0852) while "
                "increasing raw accuracy from 0.6271 to 0.7216 (+0.0945). This confirms the full model "
                "genuinely relies on the retrieved evidence rather than exploiting answer-side surface "
                "priors alone, and demonstrates that accuracy rewards majority-class collapse."
            ),
            "source": "ablation_phase6.json (seed 42, n=582)",
        }

    def get_experiments_payload(self) -> Dict[str, Any]:
        """Return structured data reproducing the paper's key tables + raw artifacts."""
        return {
            "master_summary": self._read_json("MASTER_SUMMARY.json"),
            "phase5_table": self._read_json("FINAL_phase5_table.json"),
            "paper_table_ii_csv": self._read_csv("paper_table_II.csv"),
            "phase4_full_results": self._read_json("phase4_full_results.json"),
            "phase6_ablation": self._read_json("ablation_phase6.json"),
            "phase7_baselines": self._read_json("baseline_comparison_phase7.json"),
            "phase9_calibration": self._read_json("calibration_metrics_phase9.json"),
            "abstention_analysis": self._read_json("abstention_analysis.json"),
            "audit_samples": self._read_json("audit_samples.json"),
            "bootstrap_ci": self._read_json("bootstrap_ci.json"),
            "significance_tests": self._read_json("significance_tests.json"),
            "temperature_scaling_comparison": self._read_json("temperature_scaling_comparison.json"),
            "majority_baseline": self._read_json("majority_baseline.json"),
            "condition_summary_3seed": self.get_condition_summary(),
            "artifact_inventory": self.get_artifact_inventory(),
        }

    def compute_selective_prediction(
        self,
        condition: str = "clean",
        seed: str = "all",
        threshold: float = 0.70,
        mode: str = "threshold",
        target_coverage: Optional[float] = None,
    ) -> Dict[str, Any]:
        preds_by_seed = self.load_all_predictions()
        if seed == "all":
            labels = np.concatenate([preds_by_seed[s][condition]["labels"] for s in SEEDS if s in preds_by_seed])
            preds = np.concatenate([preds_by_seed[s][condition]["preds"] for s in SEEDS if s in preds_by_seed])
            confs = np.concatenate([preds_by_seed[s][condition]["confidences"] for s in SEEDS if s in preds_by_seed])
            scope = "3-seed pooled (seeds 42, 123, 7; n=1,746)"
        else:
            d = preds_by_seed[seed][condition]
            labels, preds, confs = d["labels"], d["preds"], d["confidences"]
            scope = f"Seed {seed} (n=582)"

        stats = compute_selective_prediction_stats(
            labels, preds, confs, threshold=threshold, mode=mode, target_coverage=target_coverage
        )
        curve = compute_selective_curve(labels, preds, confs)

        # Clean reference curve for comparison
        if seed == "all":
            cl = np.concatenate([preds_by_seed[s]["clean"]["labels"] for s in SEEDS if s in preds_by_seed])
            cp = np.concatenate([preds_by_seed[s]["clean"]["preds"] for s in SEEDS if s in preds_by_seed])
            cc = np.concatenate([preds_by_seed[s]["clean"]["confidences"] for s in SEEDS if s in preds_by_seed])
        else:
            cd = preds_by_seed[seed]["clean"]
            cl, cp, cc = cd["labels"], cd["preds"], cd["confidences"]
        clean_curve = compute_selective_curve(cl, cp, cc)

        archived_abstention = self._read_json("abstention_analysis.json") or {}

        return {
            "condition": condition,
            "condition_label": CONDITION_LABELS.get(condition, condition),
            "seed": seed,
            "scope": scope,
            "mode": mode,
            "stats": stats,
            "curve": curve,
            "clean_comparison_curve": clean_curve,
            "archived_seed42_abstention": archived_abstention.get(condition, []),
            "note": (
                "Under clean evidence, raising the confidence threshold increases selective accuracy monotonically. "
                "Under irrelevance perturbations, retaining only high-confidence predictions can be non-monotonic and "
                "reduce agreement with the original reference labels, demonstrating the safety risk of uncalibrated abstention."
            ),
        }

    def get_audit_samples(self) -> List[Dict[str, Any]]:
        return self._read_json("audit_samples.json") or []


@lru_cache(maxsize=1)
def get_results_service() -> ResultsService:
    return ResultsService()
