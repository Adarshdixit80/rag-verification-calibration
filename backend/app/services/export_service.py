"""Export utilities for CSV, JSON, and PDF experiment result downloads."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.services.results_service import ResultsService


def _fmt4(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.4f}"
    except (TypeError, ValueError):
        return str(val)


def export_summary_csv(service: ResultsService) -> str:
    rows = service.get_condition_summary()
    buf = io.StringIO()
    fieldnames = [
        "condition",
        "label",
        "n_seeds",
        "n_samples_per_seed",
        "mean_accuracy",
        "std_accuracy",
        "mean_macro_f1",
        "std_macro_f1",
        "mean_confidence",
        "mean_ece",
        "std_ece",
        "mean_brier",
        "mean_nll",
        "archived_seed42_ece",
        "temp_scaling_ece_after_seed42",
        "temp_scaling_best_T",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: (_fmt4(r.get(k)) if k not in ("condition", "label", "n_seeds", "n_samples_per_seed") else r.get(k)) for k in fieldnames})
    return buf.getvalue()


def export_summary_json(service: ResultsService) -> str:
    payload = {
        "title": "VeriRAG — RAG Verification and Reliability Analysis Results",
        "paper": "Calibration and Reliability of RAG Verification Systems under Evidence Perturbations",
        "summary_3seed": service.get_condition_summary(),
        "baselines": service.get_baselines_payload(),
        "calibration": service.get_calibration_payload()["temperature_scaling_comparison_seed42"],
    }
    return json.dumps(payload, indent=2)


def export_summary_pdf(service: ResultsService) -> bytes:
    rows = service.get_condition_summary()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(letter), topMargin=32, bottomMargin=32, leftMargin=28, rightMargin=28)
    styles = getSampleStyleSheet()
    elements: List[Any] = []

    elements.append(Paragraph("VeriRAG — Experimental Results Summary", styles["Title"]))
    elements.append(
        Paragraph(
            "Calibration and Reliability of RAG Verification Systems under Evidence Perturbations (DeBERTa-v3-base, RAGTruth, 3 Seeds: 42, 123, 7; n=582 test summaries)",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 14))

    header = [
        "Condition",
        "Mean Acc",
        "Std Acc",
        "Mean F1",
        "Std F1",
        "Mean Conf",
        "Mean ECE",
        "Brier",
        "NLL",
        "ECE (s42 T=1.6773)",
    ]
    data: List[List[str]] = [header]
    for r in rows:
        data.append(
            [
                r["label"],
                _fmt4(r["mean_accuracy"]),
                _fmt4(r["std_accuracy"]),
                _fmt4(r["mean_macro_f1"]),
                _fmt4(r["std_macro_f1"]),
                _fmt4(r["mean_confidence"]),
                _fmt4(r["mean_ece"]),
                _fmt4(r["mean_brier"]),
                _fmt4(r["mean_nll"]),
                _fmt4(r["temp_scaling_ece_after_seed42"]),
            ]
        )

    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(table)
    elements.append(Spacer(1, 12))
    elements.append(
        Paragraph(
            "Provenance: 3-seed metrics computed from results/seed42_predictions.json, seed123_predictions.json, seed7_predictions.json. "
            "Post-scaling ECE column comes from archived seed-42 validation-fitted temperature scaling (results/temperature_scaling_comparison.json).",
            styles["Italic"],
        )
    )

    doc.build(elements)
    return buf.getvalue()
