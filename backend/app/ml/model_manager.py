"""Singleton model manager for fine-tuned DeBERTa-v3-base checkpoints.

Supports Kaggle-exported checkpoints:
  - models/verifier_final   (seed 42 — only checkpoint with fitted T = 1.6773)
  - models/verifier_seed123 (seed 123)
  - models/verifier_seed7   (seed 7)
  - models/deberta-v3-ragtruth (legacy alias)
  - MODEL_PATH / HF_MODEL_REPO environment variables

IMPORTANT:
- Never substitutes the base microsoft/deberta-v3-base model with a randomly initialized head.
- Validates config.json, weights (model.safetensors or pytorch_model.bin), tokenizer_config.json,
  and tokenizer assets (spm.model or tokenizer.json) before loading.
- Loads once per worker using model.eval() and torch.inference_mode().
- Applies fitted temperature T = 1.6773 only for seed 42 (unless explicitly overridden).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("verirag.model_manager")

ID2LABEL: Dict[int, str] = {0: "Hallucinated", 1: "Supported"}
RAW_ID2LABEL: Dict[int, str] = {0: "REFUTED", 1: "SUPPORTED"}

SEED42_FITTED_TEMPERATURE = 1.6772661099928385

WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
TOKENIZER_FILES = ("spm.model", "tokenizer.json", "vocab.txt")

CONFIDENCE_DISCLAIMER = (
    "Model confidence represents a softmax classification probability score from the "
    "binary sequence classifier and does not independently establish factual correctness. "
    "Under degraded or irrelevant evidence, high confidence may still correspond to an incorrect prediction."
)


def validate_checkpoint_directory(directory: Path) -> Dict[str, Any]:
    """Check whether a directory contains all required fine-tuned model & tokenizer assets."""
    if not directory.is_dir():
        return {"valid": False, "missing": ["directory"], "assets": {}}

    has_config = (directory / "config.json").is_file()
    weights = [w for w in WEIGHT_FILES if (directory / w).is_file()]
    has_tok_cfg = (directory / "tokenizer_config.json").is_file()
    tok_assets = [t for t in TOKENIZER_FILES if (directory / t).is_file()]
    has_special = (directory / "special_tokens_map.json").is_file()

    missing: List[str] = []
    if not has_config:
        missing.append("config.json")
    if not weights:
        missing.append("model.safetensors or pytorch_model.bin")
    if not has_tok_cfg:
        missing.append("tokenizer_config.json")
    if not tok_assets:
        missing.append("spm.model or tokenizer.json")

    num_labels = None
    if has_config:
        try:
            cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            num_labels = cfg.get("num_labels")
            if num_labels is not None and num_labels != 2:
                missing.append(f"num_labels=2 (found {num_labels})")
        except Exception:
            missing.append("valid config.json")

    return {
        "valid": len(missing) == 0,
        "missing": missing,
        "num_labels": num_labels,
        "assets": {
            "config.json": has_config,
            "weights": weights,
            "tokenizer_config.json": has_tok_cfg,
            "tokenizer_assets": tok_assets,
            "special_tokens_map.json": has_special,
        },
    }


def _infer_seed_from_dir(directory: Path, fallback_seed: str) -> str:
    meta_path = directory / "verirag_metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("seed"):
                return str(meta["seed"])
        except Exception:
            pass
    name = directory.name.lower()
    if "seed123" in name:
        return "123"
    if "seed7" in name:
        return "7"
    if "verifier_final" in name or "seed42" in name:
        return "42"
    return fallback_seed


def _review_recommendation(predicted_label: str, confidence: float) -> str:
    if confidence < 0.60:
        return "High Priority Review (Low Confidence)"
    if confidence < 0.75:
        return "Manual Review Recommended"
    if predicted_label == "Hallucinated":
        return "Flag for Verification (Potential Hallucination)"
    return "Standard Review (High-Confidence Supported)"


class ModelManager:
    """Thread-safe singleton loader for the fine-tuned DeBERTa-v3-base verifier."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._load_attempted = False
        self._load_error: Optional[str] = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cpu"
        self._model_identifier: str = "unavailable"
        self._checkpoint_source: str = "none"
        self._checkpoint_path: Optional[str] = None
        self._training_seed: str = "42"
        self._max_length: int = 512
        self._memory_mb: Optional[float] = None
        self._load_time_ms: Optional[float] = None
        self._validation_report: Optional[Dict[str, Any]] = None

    def _discover_local_checkpoints(self) -> List[Path]:
        settings = get_settings()
        repo_root = Path(settings.repo_root).resolve()
        candidates: List[Path] = []
        if settings.model_path:
            raw_mp = Path(settings.model_path)
            candidates.append(raw_mp if raw_mp.is_absolute() else (repo_root / raw_mp))
        # Single-model phase: prioritize seed-42 verifier_final only
        candidates.append(settings.resolved_models_dir / "verifier_final")
        return candidates

    def _find_valid_local_checkpoint(self) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
        seen = set()
        for cand in self._discover_local_checkpoints():
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.is_dir():
                report = validate_checkpoint_directory(resolved)
                if report["valid"]:
                    return resolved, report
        return None, None

    def load_if_available(self, force: bool = False) -> bool:
        """Attempt to validate and load the fine-tuned checkpoint once per worker."""
        with self._lock:
            if self._loaded and not force:
                return True
            if self._load_attempted and not force:
                return self._loaded

            self._load_attempted = True
            settings = get_settings()
            self._training_seed = settings.model_seed
            self._max_length = settings.max_seq_length

            local_ckpt, validation_report = self._find_valid_local_checkpoint()
            hf_repo = settings.hf_model_repo.strip()

            target: Optional[str] = None
            source_kind = "none"
            if local_ckpt is not None:
                target = str(local_ckpt)
                source_kind = "local_checkpoint"
                self._training_seed = _infer_seed_from_dir(local_ckpt, settings.model_seed)
                self._validation_report = validation_report
            elif hf_repo:
                target = hf_repo
                source_kind = "huggingface_hub"

            if not target:
                self._loaded = False
                self._model_identifier = "microsoft/deberta-v3-base (fine-tuned checkpoint not found)"
                self._checkpoint_source = "none"
                self._checkpoint_path = None
                self._load_error = (
                    "No valid fine-tuned DeBERTa-v3-base checkpoint (verifier_final / verifier_seed123 / verifier_seed7) "
                    "was found in models/. Historical research results remain fully accessible. To enable live inference, "
                    "run: python scripts/import_model.py --source /path/to/verifier_final --seed 42"
                )
                logger.warning("No fine-tuned checkpoint detected. Live inference disabled (historical mode).")
                return False

            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                if settings.device_preference == "cuda" and torch.cuda.is_available():
                    device = "cuda"
                elif settings.device_preference == "cpu":
                    device = "cpu"
                else:
                    device = "cuda" if torch.cuda.is_available() else "cpu"

                logger.info(
                    "Loading fine-tuned checkpoint from %s (%s, seed=%s) on device=%s",
                    target,
                    source_kind,
                    self._training_seed,
                    device,
                )
                t_load = time.perf_counter()
                tokenizer = AutoTokenizer.from_pretrained(
                    target,
                    local_files_only=(source_kind == "local_checkpoint"),
                    use_fast=True,
                )
                use_st = source_kind == "local_checkpoint" and (Path(target) / "model.safetensors").is_file()
                model = AutoModelForSequenceClassification.from_pretrained(
                    target,
                    local_files_only=(source_kind == "local_checkpoint"),
                    use_safetensors=use_st,
                )
                model.to(device)
                model.eval()
                self._load_time_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

                # Estimate parameter memory footprint in MB
                param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
                self._memory_mb = round(param_bytes / (1024 * 1024), 2)

                self._tokenizer = tokenizer
                self._model = model
                self._device = device
                self._checkpoint_path = target
                self._model_identifier = target if source_kind == "huggingface_hub" else Path(target).name
                self._checkpoint_source = source_kind
                self._loaded = True
                self._load_error = None
                logger.info(
                    "Loaded fine-tuned checkpoint: %s (seed=%s, %.1f MB params)",
                    self._model_identifier,
                    self._training_seed,
                    self._memory_mb,
                )
                return True
            except Exception as exc:  # pragma: no cover
                self._loaded = False
                self._model = None
                self._tokenizer = None
                self._load_error = f"Failed to load checkpoint '{target}': {exc}"
                logger.error("Checkpoint load failure: %s", exc)
                return False

    @property
    def is_available(self) -> bool:
        return self._loaded and self._model is not None and self._tokenizer is not None

    @property
    def effective_default_temperature(self) -> float:
        """Apply seed-42 fitted T=1.6773 only for the seed-42 checkpoint."""
        if self._training_seed == "42":
            return SEED42_FITTED_TEMPERATURE
        return 1.0

    def count_tokens(self, evidence: str, summary: str) -> Tuple[int, bool, str]:
        if self._tokenizer is not None:
            encoded = self._tokenizer(
                text=evidence.strip(),
                text_pair=summary.strip(),
                truncation=False,
                add_special_tokens=True,
                return_attention_mask=False,
            )
            count = len(encoded["input_ids"])
            return count, count > self._max_length, "deberta_tokenizer"
        approx = int(round((len(evidence.split()) + len(summary.split())) * 1.3)) + 3
        return approx, approx > self._max_length, "whitespace_estimate"

    def get_status(self) -> Dict[str, Any]:
        settings = get_settings()
        local_ckpt, report = self._find_valid_local_checkpoint()
        # Deduplicate discovered checkpoint names while preserving order
        seen_names: set[str] = set()
        discovered_names: List[str] = []
        for p in self._discover_local_checkpoints():
            resolved = p.resolve()
            if resolved.is_dir() and validate_checkpoint_directory(resolved)["valid"] and resolved.name not in seen_names:
                seen_names.add(resolved.name)
                discovered_names.append(resolved.name)
        active_report = self._validation_report or report
        if active_report is not None and active_report.get("num_labels") is None and self._model is not None:
            active_report = dict(active_report)
            active_report["num_labels"] = int(getattr(self._model.config, "num_labels", 2))
        return {
            "available": self.is_available,
            "backend_online": True,
            "research_data_available": settings.resolved_results_dir.is_dir(),
            "ai_model_loaded": self.is_available,
            "live_inference_available": self.is_available,
            "model_architecture": "microsoft/deberta-v3-base",
            "model_identifier": self._model_identifier,
            "checkpoint_source": self._checkpoint_source,
            "checkpoint_path": self._checkpoint_path,
            "device": self._device,
            "max_length": self._max_length,
            "training_seed": self._training_seed,
            "model_memory_mb": self._memory_mb,
            "load_time_ms": self._load_time_ms,
            "default_temperature": self.effective_default_temperature,
            "temperature_note": (
                "Fitted seed-42 temperature (T=1.6773) applies only to verifier_final / seed 42."
                if self._training_seed == "42"
                else "No fitted temperature stored for this seed; defaulting to T=1.0."
            ),
            "label_mapping": ID2LABEL,
            "raw_label_mapping": RAW_ID2LABEL,
            "local_checkpoint_detected": local_ckpt is not None,
            "discovered_checkpoints": discovered_names,
            "validation_report": active_report,
            "local_models_dir": str(settings.resolved_models_dir),
            "configured_model_path": settings.model_path or None,
            "configured_hf_repo": settings.hf_model_repo or None,
            "message": None if self.is_available else self._load_error,
            "import_instructions": (
                "Export /kaggle/working/verifier_final containing config.json, "
                "model.safetensors (or pytorch_model.bin), tokenizer_config.json, and tokenizer.json (or spm.model), "
                "then run: python scripts/import_model.py --source /path/to/verifier_final --seed 42"
            ),
        }

    def get_info(self) -> Dict[str, Any]:
        status = self.get_status()
        status.update(
            {
                "dataset": "RAGTruth",
                "domain": "CNN/DailyMail Summarization",
                "total_selected_responses": 3500,
                "training_pool": 2918,
                "test_responses": 582,
                "test_source_articles": 97,
                "training_seeds": [42, 123, 7],
                "experimental_conditions": 10,
                "training_epochs": 6,
                "input_format": "[CLS] Evidence / Source Article [SEP] Generated Summary / Answer [SEP]",
                "loss_function": "Class-Weighted CrossEntropyLoss (balanced)",
                "calibration_method": "Post-hoc Temperature Scaling (T = 1.6773, fitted on seed-42 validation set)",
                "precision": "float32 (bf16 optional on supported GPUs; fp16 disabled for DeBERTa-v3 stability)",
            }
        )
        return status

    def predict(
        self,
        evidence: str,
        summary: str,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        temp = float(temperature) if temperature is not None else self.effective_default_temperature
        raw_token_count, truncated, _ = self.count_tokens(evidence, summary)

        if not self.is_available:
            return {
                "model_available": False,
                "predicted_class": None,
                "predicted_label": None,
                "raw_confidence": None,
                "calibrated_confidence": None,
                "supported_probability": None,
                "hallucinated_probability": None,
                "calibrated_supported_probability": None,
                "calibrated_hallucinated_probability": None,
                "logits": None,
                "temperature_applied": temp,
                "inference_time_ms": 0.0,
                "token_count": min(raw_token_count, self._max_length),
                "max_length": self._max_length,
                "truncated": truncated,
                "model_identifier": self._model_identifier,
                "training_seed": self._training_seed,
                "review_recommendation": "Model Unavailable — Load Checkpoint",
                "confidence_disclaimer": CONFIDENCE_DISCLAIMER,
                "error_detail": self._load_error,
            }

        import torch

        t0 = time.perf_counter()
        encoded = self._tokenizer(
            text=evidence.strip(),
            text_pair=summary.strip(),
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self._device) for k, v in encoded.items()}

        with torch.inference_mode():
            outputs = self._model(**encoded)
            logits_tensor = outputs.logits.float().cpu()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logits = logits_tensor[0].numpy()

        raw_probs = _softmax(logits, temperature=1.0)
        cal_probs = _softmax(logits, temperature=temp)

        pred_class = int(np.argmax(raw_probs))
        pred_label = ID2LABEL[pred_class]
        raw_conf = float(raw_probs[pred_class])
        cal_conf = float(cal_probs[pred_class])

        return {
            "model_available": True,
            "predicted_class": pred_class,
            "predicted_label": pred_label,
            "raw_confidence": round(raw_conf, 6),
            "calibrated_confidence": round(cal_conf, 6),
            "supported_probability": round(float(raw_probs[1]), 6),
            "hallucinated_probability": round(float(raw_probs[0]), 6),
            "calibrated_supported_probability": round(float(cal_probs[1]), 6),
            "calibrated_hallucinated_probability": round(float(cal_probs[0]), 6),
            "logits": [round(float(logits[0]), 6), round(float(logits[1]), 6)],
            "temperature_applied": temp,
            "inference_time_ms": round(elapsed_ms, 2),
            "token_count": int(encoded["input_ids"].shape[1]),
            "max_length": self._max_length,
            "truncated": truncated,
            "model_identifier": self._model_identifier,
            "training_seed": self._training_seed,
            "review_recommendation": _review_recommendation(pred_label, cal_conf),
            "confidence_disclaimer": CONFIDENCE_DISCLAIMER,
            "error_detail": None,
        }


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


model_manager = ModelManager()
