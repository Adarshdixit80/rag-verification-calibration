"""Pydantic request and response schemas for the VeriRAG API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

PerturbationType = Literal["clean", "deletion", "contradiction", "irrelevance"]
SeverityLevel = Literal["low", "medium", "high"]
ConditionName = Literal[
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


class VerifyRequest(BaseModel):
    evidence: str = Field(..., min_length=1, max_length=20000, description="Source article or retrieved evidence.")
    summary: str = Field(..., min_length=1, max_length=20000, description="Generated summary or answer to verify.")
    temperature: Optional[float] = Field(default=None, ge=0.05, le=5.0, description="Optional temperature scaling T.")
    condition: str = Field(default="clean", max_length=64)
    save_to_history: bool = Field(default=False, description="Explicit user consent to persist submitted text and result.")
    notes: str = Field(default="", max_length=500)


class VerifyResponse(BaseModel):
    model_available: bool
    predicted_class: Optional[int] = None
    predicted_label: Optional[str] = None
    raw_confidence: Optional[float] = None
    calibrated_confidence: Optional[float] = None
    supported_probability: Optional[float] = None
    hallucinated_probability: Optional[float] = None
    calibrated_supported_probability: Optional[float] = None
    calibrated_hallucinated_probability: Optional[float] = None
    logits: Optional[List[float]] = None
    temperature_applied: float
    inference_time_ms: float
    token_count: int
    max_length: int
    truncated: bool
    model_identifier: str
    training_seed: str
    review_recommendation: str
    confidence_disclaimer: str
    saved_record_id: Optional[int] = None
    error_detail: Optional[str] = None


class PerturbRequest(BaseModel):
    evidence: str = Field(..., min_length=1, max_length=20000)
    perturbation_type: PerturbationType = "irrelevance"
    severity: SeverityLevel = "medium"
    seed: int = Field(default=42, ge=0, le=999999)


class SentenceDiffItem(BaseModel):
    index: int
    text: str
    status: Literal["unchanged", "deleted", "modified", "inserted"]
    original_text: Optional[str] = None


class PerturbResponse(BaseModel):
    condition: str
    perturbation_type: str
    severity: str
    seed: int
    original_evidence: str
    perturbed_evidence: str
    original_sentence_count: int
    perturbed_sentence_count: int
    modified_sentence_count: int
    modified_percentage: float
    original_token_count: int
    perturbed_token_count: int
    original_truncated: bool
    perturbed_truncated: bool
    sentence_diffs: List[SentenceDiffItem]
    note: str


class CompareRequest(BaseModel):
    evidence: str = Field(..., min_length=1, max_length=20000)
    summary: str = Field(..., min_length=1, max_length=20000)
    perturbation_type: PerturbationType = "irrelevance"
    severity: SeverityLevel = "medium"
    seed: int = Field(default=42, ge=0, le=999999)
    temperature: Optional[float] = Field(default=None, ge=0.05, le=5.0)


class RunAllConditionsRequest(BaseModel):
    evidence: str = Field(..., min_length=1, max_length=20000)
    summary: str = Field(..., min_length=1, max_length=20000)
    seed: int = Field(default=42, ge=0, le=999999)
    temperature: Optional[float] = Field(default=None, ge=0.05, le=5.0)


class CalibrateRequest(BaseModel):
    logits: Optional[List[float]] = Field(default=None, min_length=2, max_length=2)
    temperature: float = Field(default=1.6772661099928385, ge=0.05, le=5.0)
    condition: str = Field(default="clean")
    seed: str = Field(default="42")


class SelectivePredictionRequest(BaseModel):
    condition: str = Field(default="clean")
    seed: str = Field(default="all")  # '42', '123', '7', or 'all' (pooled)
    threshold: float = Field(default=0.70, ge=0.50, le=1.00)
    mode: Literal["threshold", "coverage"] = "threshold"
    target_coverage: Optional[float] = Field(default=None, gt=0.0, le=1.0)


class HistoryItemResponse(BaseModel):
    id: int
    created_at: datetime
    condition: str
    evidence_text: str
    summary_text: str
    predicted_label: str
    predicted_class: int
    raw_confidence: float
    calibrated_confidence: Optional[float] = None
    supported_probability: float
    hallucinated_probability: float
    temperature_used: float
    inference_time_ms: float
    token_count: int
    truncated: bool
    model_identifier: str
    training_seed: str
    review_recommendation: str
    notes: str

    model_config = {"from_attributes": True}
