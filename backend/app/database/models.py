"""ORM models for prediction history and verification records."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db import Base


class PredictionRecord(Base):
    """Persisted verification result (only stored when user consents)."""

    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
    condition: Mapped[str] = mapped_column(String(64), default="clean", nullable=False, index=True)
    evidence_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    summary_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_confidence: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    calibrated_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    supported_probability: Mapped[float] = mapped_column(Float, nullable=False)
    hallucinated_probability: Mapped[float] = mapped_column(Float, nullable=False)
    temperature_used: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    inference_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    truncated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    model_identifier: Mapped[str] = mapped_column(String(256), default="", nullable=False)
    training_seed: Mapped[str] = mapped_column(String(32), default="42", nullable=False)
    review_recommendation: Mapped[str] = mapped_column(String(64), default="Standard Review", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
