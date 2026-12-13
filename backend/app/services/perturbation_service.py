"""Adapter reusing the exact evidence perturbation engine from src/perturbations.py."""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple

from app.core.config import get_settings
from app.ml.model_manager import model_manager

# Ensure original research repository root is importable without modifying src/
_repo_root = str(get_settings().repo_root)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from src.perturbations import (  # noqa: E402
    DISTRACTOR_SENTENCES,
    contradict_evidence,
    delete_evidence,
    make_irrelevant,
    split_sentences,
)

ALL_CONDITIONS: List[Tuple[str, str, str]] = [
    ("clean", "clean", "none"),
    ("deletion_low", "deletion", "low"),
    ("deletion_medium", "deletion", "medium"),
    ("deletion_high", "deletion", "high"),
    ("contradiction_low", "contradiction", "low"),
    ("contradiction_medium", "contradiction", "medium"),
    ("contradiction_high", "contradiction", "high"),
    ("irrelevance_low", "irrelevance", "low"),
    ("irrelevance_medium", "irrelevance", "medium"),
    ("irrelevance_high", "irrelevance", "high"),
]

_DISTRACTOR_SET = set(s.strip() for s in DISTRACTOR_SENTENCES)


def apply_perturbation(
    evidence: str,
    perturbation_type: str,
    severity: str = "medium",
    seed: int = 42,
) -> Dict[str, Any]:
    """Apply an exact repository perturbation operator and compute sentence-level diffs."""
    p_type = perturbation_type.strip().lower()
    sev = severity.strip().lower()
    orig_sents = split_sentences(evidence)

    if p_type == "clean":
        perturbed = evidence.strip()
        condition = "clean"
        sev = "none"
    elif p_type == "deletion":
        perturbed = delete_evidence(evidence, severity=sev, seed=seed)
        condition = f"deletion_{sev}"
    elif p_type == "contradiction":
        perturbed = contradict_evidence(evidence, severity=sev, method="rule", seed=seed)
        condition = f"contradiction_{sev}"
    elif p_type == "irrelevance":
        perturbed = make_irrelevant(evidence, severity=sev, seed=seed)
        condition = f"irrelevance_{sev}"
    else:
        raise ValueError(f"Unsupported perturbation type: {perturbation_type}")

    pert_sents = split_sentences(perturbed)
    diffs, modified_count = _compute_sentence_diffs(orig_sents, pert_sents, p_type)
    total_orig = len(orig_sents)
    mod_pct = round((modified_count / total_orig) * 100.0, 2) if total_orig > 0 else 0.0

    orig_tokens, orig_trunc, _ = model_manager.count_tokens(evidence, "")
    pert_tokens, pert_trunc, _ = model_manager.count_tokens(perturbed, "")

    note = (
        "Evidence modification changes the premise available to the verifier. "
        "Do not assume the original summary label remains valid after deletion, contradiction, or irrelevance; "
        "a rejection after removing supporting facts may be a justified abstention/correction."
    )

    return {
        "condition": condition,
        "perturbation_type": p_type,
        "severity": sev,
        "seed": seed,
        "original_evidence": evidence.strip(),
        "perturbed_evidence": perturbed,
        "original_sentence_count": total_orig,
        "perturbed_sentence_count": len(pert_sents),
        "modified_sentence_count": modified_count,
        "modified_percentage": mod_pct,
        "original_token_count": orig_tokens,
        "perturbed_token_count": pert_tokens,
        "original_truncated": orig_trunc,
        "perturbed_truncated": pert_trunc,
        "sentence_diffs": diffs,
        "note": note,
    }


def _compute_sentence_diffs(
    orig_sents: List[str],
    pert_sents: List[str],
    p_type: str,
) -> Tuple[List[Dict[str, Any]], int]:
    """Produce structured sentence diff items for UI highlighting."""
    diffs: List[Dict[str, Any]] = []
    modified_count = 0

    if p_type == "clean":
        for idx, s in enumerate(orig_sents):
            diffs.append({"index": idx, "text": s, "status": "unchanged", "original_text": s})
        return diffs, 0

    if p_type == "deletion":
        remaining = list(pert_sents)
        for idx, s in enumerate(orig_sents):
            if remaining and s == remaining[0]:
                remaining.pop(0)
                diffs.append({"index": idx, "text": s, "status": "unchanged", "original_text": s})
            else:
                modified_count += 1
                diffs.append({"index": idx, "text": s, "status": "deleted", "original_text": s})
        return diffs, modified_count

    if p_type == "irrelevance":
        for idx, ps in enumerate(pert_sents):
            orig = orig_sents[idx] if idx < len(orig_sents) else None
            if ps.strip() in _DISTRACTOR_SET and ps != orig:
                modified_count += 1
                diffs.append({"index": idx, "text": ps, "status": "inserted", "original_text": orig})
            else:
                diffs.append({"index": idx, "text": ps, "status": "unchanged", "original_text": orig})
        return diffs, modified_count

    # Contradiction (same sentence count, compare pairwise)
    max_len = max(len(orig_sents), len(pert_sents))
    for idx in range(max_len):
        orig = orig_sents[idx] if idx < len(orig_sents) else None
        ps = pert_sents[idx] if idx < len(pert_sents) else None
        if orig == ps and ps is not None:
            diffs.append({"index": idx, "text": ps, "status": "unchanged", "original_text": orig})
        elif ps is not None and orig is not None:
            modified_count += 1
            diffs.append({"index": idx, "text": ps, "status": "modified", "original_text": orig})
        elif orig is not None and ps is None:
            modified_count += 1
            diffs.append({"index": idx, "text": orig, "status": "deleted", "original_text": orig})
        elif ps is not None:
            modified_count += 1
            diffs.append({"index": idx, "text": ps, "status": "inserted", "original_text": None})

    return diffs, modified_count
