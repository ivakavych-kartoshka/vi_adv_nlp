"""Evaluation metrics for Robustness (Macro-F1, Delta-F1) and Evidence Grounding (Span IoU)."""

from __future__ import annotations

from typing import Dict, List


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    n = max(len(y_true), 1)
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / n

    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    macro_f1 = sum(f1s) / max(len(f1s), 1)
    return {"accuracy": acc, "macro_f1": macro_f1}


def compute_evidence_iou(gold_spans: List[str], pred_spans: List[str]) -> float:
    """Token-level IoU between ground-truth evidence spans and predicted rationale spans."""
    gold_toks = set(" ".join(gold_spans).lower().split())
    pred_toks = set(" ".join(pred_spans).lower().split())
    if not gold_toks and not pred_toks:
        return 1.0
    union = gold_toks | pred_toks
    if not union:
        return 0.0
    return len(gold_toks & pred_toks) / len(union)
