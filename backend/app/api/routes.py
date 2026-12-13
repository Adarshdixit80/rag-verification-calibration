"""REST API routes for VeriRAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import FileResponse, PlainTextResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.db import get_db
from app.database.models import PredictionRecord
from app.ml.model_manager import model_manager
from app.schemas.api import (
    CalibrateRequest,
    CompareRequest,
    HistoryItemResponse,
    PerturbRequest,
    PerturbResponse,
    RunAllConditionsRequest,
    SelectivePredictionRequest,
    VerifyRequest,
    VerifyResponse,
)
from app.services.examples import RESEARCH_EXAMPLES
from app.services.consensus_service import (
    compare_consensus_perturbation,
    get_consensus_status,
    get_historical_consensus_results,
    live_consensus_engine,
)
from app.services.export_service import (
    export_summary_csv,
    export_summary_json,
    export_summary_pdf,
)
from app.services.metrics import (
    scale_binary_confidence,
    softmax_with_temperature,
)
from app.services.perturbation_service import ALL_CONDITIONS, apply_perturbation
from app.services.results_service import (
    CONDITION_LABELS,
    CONDITION_ORDER,
    get_results_service,
)

router = APIRouter(prefix="/api")

ALLOWED_RELIABILITY_PNGS = {
    "reliability_diagrams.png",
    "reliability_diagrams_3seeds.png",
    "reliability_diagrams_all.png",
}


# ---------------------------------------------------------------------------
# Health & Model Status
# ---------------------------------------------------------------------------


@router.get("/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "model_available": model_manager.is_available,
        "model_identifier": model_manager.get_status()["model_identifier"],
    }


@router.get("/model/status", tags=["Model"])
def model_status() -> Dict[str, Any]:
    return model_manager.get_status()


@router.get("/model/info", tags=["Model"])
def model_info() -> Dict[str, Any]:
    return model_manager.get_info()


# ---------------------------------------------------------------------------
# Dashboard & Curated Examples
# ---------------------------------------------------------------------------


@router.get("/dashboard", tags=["Results"])
def get_dashboard() -> Dict[str, Any]:
    return get_results_service().get_dashboard_payload()


@router.get("/examples", tags=["Verification"])
def get_examples() -> Dict[str, Any]:
    return {
        "examples": RESEARCH_EXAMPLES,
        "audit_samples_count": len(get_results_service().get_audit_samples()),
    }


# ---------------------------------------------------------------------------
# Live Verification & Perturbation Playground
# ---------------------------------------------------------------------------


@router.post("/verify", response_model=VerifyResponse, tags=["Verification"])
def verify_summary(req: VerifyRequest, db: Session = Depends(get_db)) -> VerifyResponse:
    result = model_manager.predict(req.evidence, req.summary, temperature=req.temperature)

    saved_id: Optional[int] = None
    if req.save_to_history and result["model_available"]:
        record = PredictionRecord(
            condition=req.condition,
            evidence_text=req.evidence.strip(),
            summary_text=req.summary.strip(),
            predicted_label=result["predicted_label"] or "Unknown",
            predicted_class=int(result["predicted_class"] or 0),
            raw_confidence=float(result["raw_confidence"] or 0.0),
            calibrated_confidence=result["calibrated_confidence"],
            supported_probability=float(result["supported_probability"] or 0.0),
            hallucinated_probability=float(result["hallucinated_probability"] or 0.0),
            temperature_used=float(result["temperature_applied"]),
            inference_time_ms=float(result["inference_time_ms"]),
            token_count=int(result["token_count"]),
            truncated=bool(result["truncated"]),
            model_identifier=str(result["model_identifier"]),
            training_seed=str(result["training_seed"]),
            review_recommendation=str(result["review_recommendation"]),
            notes=req.notes.strip(),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        saved_id = record.id

    result["saved_record_id"] = saved_id
    return VerifyResponse(**result)


@router.post("/perturb", response_model=PerturbResponse, tags=["Perturbation"])
def perturb_evidence(req: PerturbRequest) -> PerturbResponse:
    try:
        out = apply_perturbation(
            evidence=req.evidence,
            perturbation_type=req.perturbation_type,
            severity=req.severity,
            seed=req.seed,
        )
        return PerturbResponse(**out)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/compare", tags=["Perturbation"])
def compare_evidence(req: CompareRequest) -> Dict[str, Any]:
    try:
        pert = apply_perturbation(
            evidence=req.evidence,
            perturbation_type=req.perturbation_type,
            severity=req.severity,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    original_pred = model_manager.predict(req.evidence, req.summary, temperature=req.temperature)
    modified_pred = model_manager.predict(pert["perturbed_evidence"], req.summary, temperature=req.temperature)

    prediction_changed: Optional[bool] = None
    confidence_diff: Optional[float] = None
    if original_pred["model_available"] and modified_pred["model_available"]:
        prediction_changed = original_pred["predicted_class"] != modified_pred["predicted_class"]
        if original_pred["raw_confidence"] is not None and modified_pred["raw_confidence"] is not None:
            confidence_diff = round(modified_pred["raw_confidence"] - original_pred["raw_confidence"], 6)

    return {
        "perturbation": pert,
        "original_prediction": original_pred,
        "modified_prediction": modified_pred,
        "prediction_changed": prediction_changed,
        "confidence_diff": confidence_diff,
        "interpretation": (
            "Single-pair comparison reflects individual prediction sensitivity, not aggregate dataset accuracy, "
            "Macro-F1, or ECE. A prediction flip after removing supporting evidence may be a justified rejection."
        ),
    }


@router.post("/run-all-conditions", tags=["Perturbation"])
def run_all_conditions(req: RunAllConditionsRequest) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    clean_pred: Optional[Dict[str, Any]] = None

    for cond_name, p_type, sev in ALL_CONDITIONS:
        pert = apply_perturbation(
            evidence=req.evidence,
            perturbation_type=p_type,
            severity=sev if sev != "none" else "low",
            seed=req.seed,
        )
        pert["condition"] = cond_name
        pred = model_manager.predict(pert["perturbed_evidence"], req.summary, temperature=req.temperature)
        if cond_name == "clean":
            clean_pred = pred

        pred_changed: Optional[bool] = None
        conf_diff: Optional[float] = None
        if clean_pred and clean_pred["model_available"] and pred["model_available"]:
            pred_changed = clean_pred["predicted_class"] != pred["predicted_class"]
            if clean_pred["raw_confidence"] is not None and pred["raw_confidence"] is not None:
                conf_diff = round(pred["raw_confidence"] - clean_pred["raw_confidence"], 6)

        results.append(
            {
                "condition": cond_name,
                "label": CONDITION_LABELS.get(cond_name, cond_name),
                "perturbation_type": p_type,
                "severity": sev,
                "modified_sentence_count": pert["modified_sentence_count"],
                "modified_percentage": pert["modified_percentage"],
                "perturbed_evidence": pert["perturbed_evidence"],
                "original_token_count": pert["original_token_count"],
                "perturbed_token_count": pert["perturbed_token_count"],
                "original_truncated": pert["original_truncated"],
                "perturbed_truncated": pert["perturbed_truncated"],
                "sentence_diffs": pert["sentence_diffs"],
                "prediction": pred,
                "prediction_changed": pred_changed,
                "confidence_diff": conf_diff,
            }
        )

    return {
        "model_available": model_manager.is_available,
        "seed": req.seed,
        "conditions": results,
        "note": (
            "Executed using the exact perturbation operators from src/perturbations.py. "
            "Do not compute accuracy, Macro-F1, or ECE from a single input example."
        ),
    }


# ---------------------------------------------------------------------------
# Experimental Results & Calibration
# ---------------------------------------------------------------------------


@router.get("/results", tags=["Results"])
def get_all_results() -> Dict[str, Any]:
    svc = get_results_service()
    return {
        "conditions": svc.get_condition_summary(),
        "artifact_inventory": svc.get_artifact_inventory(),
    }


@router.get("/results/{condition}", tags=["Results"])
def get_condition_results(condition: str) -> Dict[str, Any]:
    detail = get_results_service().get_condition_detail(condition)
    if detail is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown condition '{condition}'. Valid options: {', '.join(CONDITION_ORDER)}",
        )
    return detail


@router.get("/calibration", tags=["Calibration"])
def get_calibration() -> Dict[str, Any]:
    return get_results_service().get_calibration_payload()


@router.post("/calibrate", tags=["Calibration"])
def apply_temperature_calibration(req: CalibrateRequest) -> Dict[str, Any]:
    settings = get_settings()
    is_exploratory = abs(req.temperature - settings.default_temperature) > 1e-3 and abs(req.temperature - 1.0) > 1e-3
    response: Dict[str, Any] = {
        "temperature": req.temperature,
        "fitted_temperature_seed42": settings.default_temperature,
        "is_exploratory": is_exploratory,
        "preserves_predicted_class": True,
        "formula": "softmax(logits / T)",
        "educational_note": (
            "Positive temperature scaling divides logits by T > 0, strictly preserving the argmax class "
            "and binary confidence ranking. It improves probability calibration (e.g., lower ECE) without "
            "increasing classification accuracy."
        ),
    }

    if req.logits is not None:
        raw_probs = softmax_with_temperature(req.logits, 1.0)
        cal_probs = softmax_with_temperature(req.logits, req.temperature)
        response["logits"] = req.logits
        response["raw_probabilities"] = {
            "hallucinated": round(raw_probs[0], 6),
            "supported": round(raw_probs[1], 6),
            "confidence": round(max(raw_probs), 6),
            "predicted_label": "Supported" if raw_probs[1] >= raw_probs[0] else "Hallucinated",
        }
        response["calibrated_probabilities"] = {
            "hallucinated": round(cal_probs[0], 6),
            "supported": round(cal_probs[1], 6),
            "confidence": round(max(cal_probs), 6),
            "predicted_label": "Supported" if cal_probs[1] >= cal_probs[0] else "Hallucinated",
        }

    # Also compute dataset-level reliability impact using saved predictions
    rel = get_results_service().get_reliability_payload(
        condition=req.condition, seed=req.seed, n_bins=10, temperature=req.temperature
    )
    if "error" not in rel:
        raw_rel = get_results_service().get_reliability_payload(
            condition=req.condition, seed=req.seed, n_bins=10, temperature=1.0
        )
        response["condition_evaluation"] = {
            "condition": req.condition,
            "seed": req.seed,
            "raw_metrics": raw_rel["metrics"],
            "scaled_metrics": rel["metrics"],
            "raw_bins": raw_rel["bins"],
            "scaled_bins": rel["bins"],
        }
    return response


@router.get("/reliability", tags=["Calibration"])
def get_reliability(
    condition: str = Query(default="clean"),
    seed: str = Query(default="all"),
    bins: int = Query(default=10, ge=5, le=20),
    temperature: float = Query(default=1.0, ge=0.05, le=5.0),
) -> Dict[str, Any]:
    out = get_results_service().get_reliability_payload(
        condition=condition, seed=seed, n_bins=bins, temperature=temperature
    )
    if "error" in out:
        raise HTTPException(status_code=404, detail=out["error"])
    return out


@router.get("/reliability/figures/{filename}", tags=["Calibration"])
def get_reliability_figure(filename: str) -> FileResponse:
    if filename not in ALLOWED_RELIABILITY_PNGS:
        raise HTTPException(status_code=404, detail="Requested figure not found.")
    path = get_settings().resolved_results_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Archived figure '{filename}' is missing.")
    return FileResponse(path, media_type="image/png", filename=filename)


@router.get("/baselines", tags=["Comparison"])
def get_baselines() -> Dict[str, Any]:
    return get_results_service().get_baselines_payload()


@router.get("/ablation", tags=["Comparison"])
def get_ablation() -> Dict[str, Any]:
    return get_results_service().get_ablation_payload()


@router.get("/metrics", tags=["Results"])
def get_metrics_definitions() -> Dict[str, Any]:
    return {
        "metrics": [
            {"key": "accuracy", "name": "Accuracy", "range": "[0, 1]", "direction": "Higher is better", "definition": "Fraction of predictions matching ground-truth labels. Can be misleading under class imbalance (75.09% Supported)."},
            {"key": "macro_f1", "name": "Macro-F1", "range": "[0, 1]", "direction": "Higher is better", "definition": "Unweighted mean of F1 scores for Supported and Hallucinated classes. Penalizes majority-class collapse."},
            {"key": "ece", "name": "Expected Calibration Error (ECE)", "range": "[0, 1]", "direction": "Lower is better", "definition": "Weighted average absolute difference between bin confidence and observed accuracy across uniform confidence bins."},
            {"key": "brier_score", "name": "Brier Score", "range": "[0, 1]", "direction": "Lower is better", "definition": "Mean squared error between predicted probability and binary outcome. Proper scoring rule."},
            {"key": "nll", "name": "Negative Log-Likelihood (NLL)", "range": "[0, ∞)", "direction": "Lower is better", "definition": "Cross-entropy loss between predicted probability distribution and true labels. Heavily penalizes overconfident errors."},
            {"key": "coverage", "name": "Coverage", "range": "[0, 1]", "direction": "Context-dependent", "definition": "Fraction of total samples retained (not deferred to human review) at a given confidence threshold."},
            {"key": "selective_accuracy", "name": "Selective Accuracy", "range": "[0, 1]", "direction": "Higher is better", "definition": "Accuracy computed only on retained samples above the threshold. Undefined when coverage is 0."},
            {"key": "selective_risk", "name": "Selective Risk", "range": "[0, 1]", "direction": "Lower is better", "definition": "Error rate (1 − selective accuracy) on retained predictions."},
        ]
    }


@router.get("/experiments", tags=["Results"])
def get_experiments() -> Dict[str, Any]:
    return get_results_service().get_experiments_payload()


@router.post("/selective-prediction", tags=["Selective Prediction"])
def selective_prediction(req: SelectivePredictionRequest) -> Dict[str, Any]:
    if req.condition not in CONDITION_ORDER:
        raise HTTPException(status_code=400, detail=f"Invalid condition '{req.condition}'.")
    if req.seed not in ("42", "123", "7", "all"):
        raise HTTPException(status_code=400, detail=f"Invalid seed '{req.seed}'. Use '42', '123', '7', or 'all'.")
    return get_results_service().compute_selective_prediction(
        condition=req.condition,
        seed=req.seed,
        threshold=req.threshold,
        mode=req.mode,
        target_coverage=req.target_coverage,
    )


# ---------------------------------------------------------------------------
# Prediction History (SQLite / PostgreSQL via SQLAlchemy)
# ---------------------------------------------------------------------------


@router.get("/history", response_model=List[HistoryItemResponse], tags=["History"])
def list_history(
    search: Optional[str] = Query(default=None),
    predicted_label: Optional[str] = Query(default=None),
    min_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    max_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> List[PredictionRecord]:
    query = db.query(PredictionRecord)
    if predicted_label:
        query = query.filter(PredictionRecord.predicted_label == predicted_label)
    if min_confidence is not None:
        query = query.filter(PredictionRecord.raw_confidence >= min_confidence)
    if max_confidence is not None:
        query = query.filter(PredictionRecord.raw_confidence <= max_confidence)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            (PredictionRecord.evidence_text.ilike(term))
            | (PredictionRecord.summary_text.ilike(term))
            | (PredictionRecord.notes.ilike(term))
            | (PredictionRecord.condition.ilike(term))
        )
    return query.order_by(desc(PredictionRecord.created_at)).limit(limit).all()


@router.get("/history/{record_id}", response_model=HistoryItemResponse, tags=["History"])
def get_history_item(record_id: int, db: Session = Depends(get_db)) -> PredictionRecord:
    record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
    if record is None:
        raise HTTPException(status_code=404, detail="History record not found.")
    return record


@router.delete("/history/{record_id}", tags=["History"])
def delete_history_item(record_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
    if record is None:
        raise HTTPException(status_code=404, detail="History record not found.")
    db.delete(record)
    db.commit()
    return {"deleted": True, "id": record_id}


# ---------------------------------------------------------------------------
# Exports (CSV, JSON, PDF)
# ---------------------------------------------------------------------------


@router.get("/export/csv", tags=["Export"])
def export_csv() -> Response:
    csv_text = export_summary_csv(get_results_service())
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="verirag_experiment_results.csv"'},
    )


@router.get("/export/json", tags=["Export"])
def export_json() -> Response:
    json_text = export_summary_json(get_results_service())
    return Response(
        content=json_text,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="verirag_experiment_results.json"'},
    )


@router.get("/export/pdf", tags=["Export"])
def export_pdf() -> Response:
    pdf_bytes = export_summary_pdf(get_results_service())
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="verirag_experiment_results.pdf"'},
    )


# ---------------------------------------------------------------------------
# Research Paper PDF (report/RAG-21.pdf)
# ---------------------------------------------------------------------------


@router.get("/paper/status", tags=["Paper"])
def get_paper_status() -> Dict[str, Any]:
    pdf_path = Path(get_settings().repo_root) / "report" / "RAG-21.pdf"
    exists = pdf_path.is_file()
    return {
        "filename": "RAG-21.pdf",
        "path": "report/RAG-21.pdf",
        "available": exists,
        "size_bytes": pdf_path.stat().st_size if exists else 0,
        "url": "/api/paper/pdf" if exists else None,
        "message": None if exists else "Place your research paper PDF at report/RAG-21.pdf to enable embedded reading and download.",
    }


@router.get("/paper/pdf", tags=["Paper"])
def get_paper_pdf() -> FileResponse:
    pdf_path = Path(get_settings().repo_root) / "report" / "RAG-21.pdf"
    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Research paper PDF not found at report/RAG-21.pdf.",
        )
    return FileResponse(pdf_path, media_type="application/pdf", filename="RAG-21.pdf")


# ---------------------------------------------------------------------------
# Multi-Model Consensus (Historical 3-Seed + Live Readiness)
# ---------------------------------------------------------------------------


@router.get("/consensus/status", tags=["Consensus"])
def consensus_status() -> Dict[str, Any]:
    return get_consensus_status()


@router.get("/consensus/results", tags=["Consensus"])
def consensus_results() -> Dict[str, Any]:
    return get_historical_consensus_results()


@router.post("/consensus/verify", tags=["Consensus"])
def consensus_verify(req: VerifyRequest) -> Dict[str, Any]:
    status = get_consensus_status()
    if not status["live_consensus_available"]:
        raise HTTPException(status_code=503, detail=status["note"])
    return live_consensus_engine.predict_consensus(req.evidence, req.summary)


@router.post("/consensus/compare", tags=["Consensus"])
def consensus_compare(req: CompareRequest) -> Dict[str, Any]:
    status = get_consensus_status()
    if not status["live_consensus_available"]:
        raise HTTPException(status_code=503, detail=status["note"])
    return compare_consensus_perturbation(
        evidence=req.evidence,
        summary=req.summary,
        perturbation_type=req.perturbation_type,
        severity=req.severity,
        seed=req.seed,
    )

