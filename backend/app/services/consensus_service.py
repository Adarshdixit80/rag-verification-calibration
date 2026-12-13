"""Multi-model consensus service (historical 3-seed + live 3-model majority vote).

Historical consensus is computed dynamically from:
  - results/seed42_predictions.json
  - results/seed123_predictions.json
  - results/seed7_predictions.json

Live consensus loads all three actual checkpoints:
  - models/verifier_final   (seed 42 — fitted T = 1.6772661099928385)
  - models/verifier_seed123 (seed 123 — T = 1.0, not independently calibrated)
  - models/verifier_seed7   (seed 7   — T = 1.0, not independently calibrated)
and performs real PyTorch majority voting (>=2 votes determine the final label).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ml.model_manager import (
    ID2LABEL,
    SEED42_FITTED_TEMPERATURE,
    model_manager,
    validate_checkpoint_directory,
)
from app.services.metrics import compute_ece
from app.services.perturbation_service import apply_perturbation
from app.services.results_service import CONDITION_LABELS, CONDITION_ORDER, get_results_service

logger = get_logger("verirag.consensus")

MODEL_SPECS = [
    ("seed42", "verifier_final", "42", SEED42_FITTED_TEMPERATURE),
    ("seed123", "verifier_seed123", "123", None),
    ("seed7", "verifier_seed7", "7", None),
]


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class LiveConsensusEngine:
    """Lazy thread-safe loader for seed-123 and seed-7 (reuses model_manager for seed 42)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: Dict[str, Any] = {}
        self._tokenizers: Dict[str, Any] = {}
        self._load_times_ms: Dict[str, float] = {}
        self._memory_mb: Dict[str, float] = {}
        self._device: str = "cpu"

    def _ensure_loaded(self, key: str, folder: str) -> None:
        if key in self._models and key in self._tokenizers:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        models_dir = get_settings().resolved_models_dir
        ckpt = (models_dir / folder).resolve()
        report = validate_checkpoint_directory(ckpt)
        if not report["valid"]:
            raise RuntimeError(f"Checkpoint '{folder}' is missing or invalid: {report.get('missing')}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(ckpt),
            local_files_only=True,
            use_safetensors=(ckpt / "model.safetensors").is_file(),
        )
        model.to(device)
        model.eval()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

        self._models[key] = model
        self._tokenizers[key] = tokenizer
        self._load_times_ms[key] = elapsed_ms
        self._memory_mb[key] = round(param_bytes / (1024 * 1024), 2)
        logger.info("Loaded consensus model %s (%s) in %.1f ms (%.1f MB)", key, folder, elapsed_ms, self._memory_mb[key])

    def _predict_single(
        self,
        key: str,
        folder: str,
        seed: str,
        fitted_temp: Optional[float],
        evidence: str,
        summary: str,
    ) -> Dict[str, Any]:
        # Reuse already-loaded singleton for seed 42
        if key == "seed42" and model_manager.is_available:
            r = model_manager.predict(evidence, summary, temperature=fitted_temp)
            return {
                "id": key,
                "folder": folder,
                "seed": seed,
                "predicted_class": r["predicted_class"],
                "predicted_label": r["predicted_label"],
                "raw_confidence": r["raw_confidence"],
                "calibrated_confidence": r["calibrated_confidence"],
                "temperature_used": r["temperature_applied"],
                "supported_probability": r["supported_probability"],
                "hallucinated_probability": r["hallucinated_probability"],
                "logits": r["logits"],
                "token_count": r["token_count"],
                "truncated": r["truncated"],
                "inference_time_ms": r["inference_time_ms"],
                "device": model_manager.get_status()["device"],
            }

        import torch

        with self._lock:
            self._ensure_loaded(key, folder)
            model = self._models[key]
            tokenizer = self._tokenizers[key]
            device = self._device

        temp = float(fitted_temp) if fitted_temp is not None else 1.0
        t0 = time.perf_counter()
        raw_enc = tokenizer(
            text=evidence.strip(),
            text_pair=summary.strip(),
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=False,
        )
        truncated = len(raw_enc["input_ids"]) > 512

        encoded = tokenizer(
            text=evidence.strip(),
            text_pair=summary.strip(),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.inference_mode():
            logits_tensor = model(**encoded).logits.float().cpu()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logits = logits_tensor[0].numpy()
        raw_probs = _softmax(logits, 1.0)
        cal_probs = _softmax(logits, temp)
        pred_class = int(np.argmax(raw_probs))

        return {
            "id": key,
            "folder": folder,
            "seed": seed,
            "predicted_class": pred_class,
            "predicted_label": ID2LABEL[pred_class],
            "raw_confidence": round(float(raw_probs[pred_class]), 6),
            "calibrated_confidence": round(float(cal_probs[pred_class]), 6) if fitted_temp is not None else None,
            "temperature_used": temp,
            "supported_probability": round(float(raw_probs[1]), 6),
            "hallucinated_probability": round(float(raw_probs[0]), 6),
            "logits": [round(float(logits[0]), 6), round(float(logits[1]), 6)],
            "token_count": int(encoded["input_ids"].shape[1]),
            "truncated": truncated,
            "inference_time_ms": elapsed_ms,
            "device": device,
        }

    def predict_consensus(self, evidence: str, summary: str) -> Dict[str, Any]:
        status = get_consensus_status()
        if not status["live_consensus_available"]:
            raise RuntimeError(status["note"])

        t_total = time.perf_counter()
        individual: List[Dict[str, Any]] = []
        for key, folder, seed, temp in MODEL_SPECS:
            individual.append(self._predict_single(key, folder, seed, temp, evidence, summary))
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        votes_sup = sum(1 for r in individual if r["predicted_class"] == 1)
        votes_hal = 3 - votes_sup
        final_class = 1 if votes_sup >= 2 else 0
        final_label = ID2LABEL[final_class]
        agreement = max(votes_sup, votes_hal)
        is_unanimous = agreement == 3
        mean_raw_conf = round(float(np.mean([r["raw_confidence"] for r in individual])), 6)

        if not is_unanimous:
            review_rec = "Manual Review Recommended (Split 2/3 Vote)"
        elif mean_raw_conf < 0.65:
            review_rec = "Manual Review Recommended (Unanimous but Low Confidence)"
        elif final_class == 0:
            review_rec = "Flag for Verification (Unanimous Hallucination Vote)"
        else:
            review_rec = "Standard Review (Unanimous Supported Vote)"

        return {
            "final_predicted_class": final_class,
            "final_predicted_label": final_label,
            "votes_supported": votes_sup,
            "votes_hallucinated": votes_hal,
            "agreement_count": agreement,
            "agreement_type": "Unanimous (3/3)" if is_unanimous else "Split (2/3)",
            "mean_raw_confidence": mean_raw_conf,
            "review_recommendation": review_rec,
            "total_inference_time_ms": total_ms,
            "individual_results": individual,
            "calibration_note": "Fitted temperature T=1.6773 is applied only to seed 42 (verifier_final). Seeds 123 and 7 use raw probabilities (T=1.0).",
        }


live_consensus_engine = LiveConsensusEngine()


def get_consensus_status() -> Dict[str, Any]:
    """Report independent availability of all three seed checkpoints."""
    models_dir = get_settings().resolved_models_dir
    models_status: List[Dict[str, Any]] = []
    ready_count = 0
    for key, folder, seed, temp in MODEL_SPECS:
        p = models_dir / folder
        report = validate_checkpoint_directory(p) if p.is_dir() else {"valid": False, "missing": ["directory"]}
        valid = bool(report["valid"])
        if valid:
            ready_count += 1
        models_status.append(
            {
                "id": key,
                "folder": folder,
                "seed": seed,
                "available": valid,
                "fitted_temperature": temp,
                "temperature_note": (
                    "Fitted on seed-42 validation set (T=1.6773)"
                    if temp is not None
                    else "Not independently calibrated (defaults to T=1.0)"
                ),
                "validation": report,
            }
        )

    return {
        "live_consensus_available": ready_count == 3,
        "loaded_checkpoint_count": ready_count,
        "required_checkpoint_count": 3,
        "models": models_status,
        "voting_rule": "Majority vote across 3 seeds (>=2 Supported => Supported; >=2 Hallucinated => Hallucinated)",
        "note": (
            "All 3 fine-tuned checkpoints (seed 42, 123, 7) are validated and ready for live majority-vote consensus."
            if ready_count == 3
            else "Live 3-model consensus is disabled until verifier_final, verifier_seed123, and verifier_seed7 are all present. Historical 3-seed majority-vote consensus is fully available."
        ),
    }


def get_historical_consensus_results() -> Dict[str, Any]:
    """Compute exact 3-seed majority-vote consensus dynamically across all 10 conditions."""
    svc = get_results_service()
    preds_by_seed = svc.load_all_predictions()

    rows: List[Dict[str, Any]] = []
    for cond in CONDITION_ORDER:
        p42 = preds_by_seed["42"][cond]["preds"]
        p123 = preds_by_seed["123"][cond]["preds"]
        p7 = preds_by_seed["7"][cond]["preds"]
        c42 = preds_by_seed["42"][cond]["confidences"]
        c123 = preds_by_seed["123"][cond]["confidences"]
        c7 = preds_by_seed["7"][cond]["confidences"]
        y = preds_by_seed["42"][cond]["labels"]

        vote_sum = p42 + p123 + p7
        maj_preds = (vote_sum >= 2).astype(np.int64)

        # Probability assigned by each model to the majority-voted class
        p42_pos = np.where(p42 == 1, c42, 1.0 - c42)
        p123_pos = np.where(p123 == 1, c123, 1.0 - c123)
        p7_pos = np.where(p7 == 1, c7, 1.0 - c7)
        avg_pos = (p42_pos + p123_pos + p7_pos) / 3.0
        maj_conf = np.where(maj_preds == 1, avg_pos, 1.0 - avg_pos)

        unan_mask = (vote_sum == 0) | (vote_sum == 3)
        split_mask = ~unan_mask
        correct_mask = maj_preds == y

        unanimous = int(np.sum(unan_mask))
        unanimous_correct = int(np.sum(unan_mask & correct_mask))
        unanimous_incorrect = int(np.sum(unan_mask & (~correct_mask)))
        split = int(np.sum(split_mask))
        split_correct = int(np.sum(split_mask & correct_mask))
        split_incorrect = int(np.sum(split_mask & (~correct_mask)))

        rows.append(
            {
                "condition": cond,
                "label": CONDITION_LABELS.get(cond, cond),
                "n_samples": int(len(y)),
                "consensus_accuracy": float(accuracy_score(y, maj_preds)),
                "consensus_macro_f1": float(f1_score(y, maj_preds, average="macro", zero_division=0)),
                "consensus_mean_confidence": float(np.mean(maj_conf)),
                "consensus_ece": float(compute_ece(y, maj_preds, maj_conf, 10)),
                "unanimous_count": unanimous,
                "unanimous_correct": unanimous_correct,
                "unanimous_incorrect": unanimous_incorrect,
                "unanimous_rate": float(unanimous / len(y)),
                "split_count": split,
                "split_correct": split_correct,
                "split_incorrect": split_incorrect,
                "split_rate": float(split / len(y)),
                "predicted_supported": int(np.sum(maj_preds == 1)),
                "predicted_hallucinated": int(np.sum(maj_preds == 0)),
                "individual_accuracies": {
                    "seed42": float(accuracy_score(y, p42)),
                    "seed123": float(accuracy_score(y, p123)),
                    "seed7": float(accuracy_score(y, p7)),
                },
            }
        )

    return {
        "scope": "HISTORICAL 3-seed majority-vote consensus computed from results/seed42, seed123, seed7_predictions.json",
        "conditions": rows,
    }


def compare_consensus_perturbation(
    evidence: str,
    summary: str,
    perturbation_type: str,
    severity: str,
    seed: int = 42,
) -> Dict[str, Any]:
    pert = apply_perturbation(evidence, perturbation_type, severity, seed=seed)
    orig = live_consensus_engine.predict_consensus(evidence, summary)
    mod = live_consensus_engine.predict_consensus(pert["perturbed_evidence"], summary)
    return {
        "perturbation": pert,
        "original_consensus": orig,
        "modified_consensus": mod,
        "consensus_flipped": orig["final_predicted_class"] != mod["final_predicted_class"],
        "confidence_diff": round(mod["mean_raw_confidence"] - orig["mean_raw_confidence"], 6),
    }
