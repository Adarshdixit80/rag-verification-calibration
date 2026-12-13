"""Comprehensive pytest suite for VeriRAG backend API, metrics, perturbations, and regression checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
for p in (str(BACKEND_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.database.db import init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services.metrics import (  # noqa: E402
    compute_ece,
    compute_reliability_bins,
    compute_selective_prediction_stats,
    scale_binary_confidence,
    softmax_with_temperature,
)
from app.services.perturbation_service import apply_perturbation  # noqa: E402
from app.services.results_service import get_results_service  # noqa: E402


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Regression Checks Against Original 3-Seed Experimental Outputs
# ---------------------------------------------------------------------------


def test_regression_clean_3seed():
    clean = get_results_service().get_condition_detail("clean")
    assert clean is not None
    assert round(clean["mean_accuracy"], 4) == 0.6638
    assert round(clean["mean_macro_f1"], 4) == 0.5817
    assert round(clean["mean_confidence"], 4) == 0.7090
    assert round(clean["mean_ece"], 4) == 0.0506
    assert round(clean["mean_brier"], 4) == 0.2112
    assert round(clean["mean_nll"], 4) == 0.6104


def test_regression_irrelevance_low_3seed():
    row = get_results_service().get_condition_detail("irrelevance_low")
    assert row is not None
    assert round(row["mean_accuracy"], 4) == 0.5069
    assert round(row["mean_macro_f1"], 4) == 0.4970
    assert round(row["mean_confidence"], 4) == 0.6850
    assert round(row["mean_ece"], 4) == 0.1806


def test_regression_irrelevance_medium_3seed():
    row = get_results_service().get_condition_detail("irrelevance_medium")
    assert row is not None
    assert round(row["mean_accuracy"], 4) == 0.4227
    assert round(row["mean_macro_f1"], 4) == 0.4224
    assert round(row["mean_confidence"], 4) == 0.6927
    assert round(row["mean_ece"], 4) == 0.2700
    assert round(row["mean_brier"], 4) == 0.3334
    assert round(row["mean_nll"], 4) == 0.8886


def test_regression_irrelevance_high_3seed():
    row = get_results_service().get_condition_detail("irrelevance_high")
    assert row is not None
    assert round(row["mean_accuracy"], 4) == 0.4450
    assert round(row["mean_macro_f1"], 4) == 0.4280
    assert round(row["mean_confidence"], 4) == 0.6907
    assert round(row["mean_ece"], 4) == 0.2457


# ---------------------------------------------------------------------------
# 2. Metrics, Temperature Scaling, Reliability Bins & Selective Prediction
# ---------------------------------------------------------------------------


def test_temperature_scaling_preserves_class_and_ranking():
    logits_a = [-0.5, 1.8]
    logits_b = [-0.2, 0.7]
    for T in (0.25, 1.0, 1.6773, 3.5):
        pa = softmax_with_temperature(logits_a, T)
        pb = softmax_with_temperature(logits_b, T)
        assert abs(sum(pa) - 1.0) < 1e-9
        assert np.argmax(pa) == 1
        assert np.argmax(pb) == 1
        assert pa[1] > pb[1]  # strictly preserves binary ranking

    # Increasing T > 1 softens overconfident probabilities toward 0.5
    assert scale_binary_confidence(0.90, 1.6773) < 0.90
    assert scale_binary_confidence(0.90, 0.5) > 0.90


def test_ece_perfect_and_empty_bins():
    labels = np.array([1, 1, 0, 0])
    preds = np.array([1, 1, 0, 0])
    confs = np.array([1.0, 1.0, 1.0, 1.0])
    assert compute_ece(labels, preds, confs, n_bins=10) == pytest.approx(0.0)
    bins = compute_reliability_bins(labels, preds, confs, n_bins=10)
    empty = [b for b in bins if b["is_empty"]]
    assert len(empty) == 9
    assert all(b["observed_accuracy"] is None for b in empty)


def test_zero_coverage_selective_accuracy_is_undefined():
    labels = np.array([1, 0, 1])
    preds = np.array([1, 0, 0])
    confs = np.array([0.6, 0.65, 0.7])
    stats = compute_selective_prediction_stats(labels, preds, confs, threshold=0.95, mode="threshold")
    assert stats["retained"] == 0
    assert stats["coverage"] == 0.0
    assert stats["selective_accuracy"] is None
    assert stats["selective_risk"] is None


# ---------------------------------------------------------------------------
# 3. Evidence Perturbation Operators (Exact Repo Reuse + Determinism)
# ---------------------------------------------------------------------------


SAMPLE_ARTICLE = (
    "Nikolaj Coster-Waldau is a Danish actor who worked with the Fox Broadcasting Company. "
    "He then landed a major role in a film released in 1994. "
    "The production earned over 50 million dollars at the box office. "
    "Critics praised the performance in April 1995. "
    "It remains one of his most recognizable early works."
)


@pytest.mark.parametrize("p_type", ["deletion", "contradiction", "irrelevance"])
@pytest.mark.parametrize("sev", ["low", "medium", "high"])
def test_perturbation_determinism_and_shape(p_type: str, sev: str):
    r1 = apply_perturbation(SAMPLE_ARTICLE, p_type, sev, seed=42)
    r2 = apply_perturbation(SAMPLE_ARTICLE, p_type, sev, seed=42)
    assert r1["perturbed_evidence"] == r2["perturbed_evidence"]
    assert r1["modified_sentence_count"] >= 1
    assert r1["modified_percentage"] > 0.0


# ---------------------------------------------------------------------------
# 4. API Endpoint Integration Tests
# ---------------------------------------------------------------------------


def test_system_and_dashboard_endpoints(client: TestClient):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/model/status").status_code == 200
    assert client.get("/api/model/info").status_code == 200
    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    body = dash.json()
    assert len(body["conditions"]) == 10
    assert body["metadata"]["total_selected_responses"] == 3500
    assert body["metadata"]["test_responses"] == 582


def test_verify_and_perturbation_endpoints(client: TestClient):
    ex = client.get("/api/examples").json()["examples"][0]
    v = client.post("/api/verify", json={"evidence": ex["evidence"], "summary": ex["summary"]})
    assert v.status_code == 200
    v_body = v.json()
    assert "model_available" in v_body
    # When checkpoint is missing, never fake a prediction
    if not v_body["model_available"]:
        assert v_body["predicted_label"] is None
        assert v_body["error_detail"] is not None

    p = client.post(
        "/api/perturb",
        json={"evidence": SAMPLE_ARTICLE, "perturbation_type": "irrelevance", "severity": "medium", "seed": 42},
    )
    assert p.status_code == 200
    assert p.json()["condition"] == "irrelevance_medium"

    cmp_res = client.post(
        "/api/compare",
        json={"evidence": SAMPLE_ARTICLE, "summary": "Test summary.", "perturbation_type": "deletion", "severity": "low", "seed": 42},
    )
    assert cmp_res.status_code == 200

    all_res = client.post("/api/run-all-conditions", json={"evidence": SAMPLE_ARTICLE, "summary": "Test summary.", "seed": 42})
    assert all_res.status_code == 200
    assert len(all_res.json()["conditions"]) == 10


def test_calibration_reliability_baselines_selective_endpoints(client: TestClient):
    assert client.get("/api/calibration").status_code == 200
    cal = client.post("/api/calibrate", json={"logits": [-0.4, 1.5], "temperature": 1.6773, "condition": "clean", "seed": "42"})
    assert cal.status_code == 200
    assert cal.json()["raw_probabilities"]["predicted_label"] == cal.json()["calibrated_probabilities"]["predicted_label"]

    rel = client.get("/api/reliability?condition=clean&seed=42&bins=10")
    assert rel.status_code == 200
    assert len(rel.json()["bins"]) == 10

    for fname in ("reliability_diagrams.png", "reliability_diagrams_3seeds.png", "reliability_diagrams_all.png"):
        fig = client.get(f"/api/reliability/figures/{fname}")
        assert fig.status_code == 200
        assert fig.headers["content-type"] == "image/png"

    assert client.get("/api/baselines").status_code == 200
    assert client.get("/api/ablation").status_code == 200
    assert client.get("/api/metrics").status_code == 200
    assert client.get("/api/experiments").status_code == 200
    assert client.get("/api/results/clean").status_code == 200
    assert client.get("/api/results/nonexistent").status_code == 404

    sel = client.post(
        "/api/selective-prediction",
        json={"condition": "irrelevance_high", "seed": "all", "threshold": 0.98, "mode": "threshold"},
    )
    assert sel.status_code == 200
    assert "stats" in sel.json()


def test_exports_and_history_endpoints(client: TestClient):
    csv_res = client.get("/api/export/csv")
    assert csv_res.status_code == 200
    assert "mean_macro_f1" in csv_res.text

    json_res = client.get("/api/export/json")
    assert json_res.status_code == 200
    assert "summary_3seed" in json_res.json()

    pdf_res = client.get("/api/export/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert len(pdf_res.content) > 1000

    assert client.get("/api/history").status_code == 200
    assert client.delete("/api/history/999999").status_code == 404
