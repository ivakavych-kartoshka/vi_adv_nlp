"""Comprehensive Evaluation Metrics for ViAdv-NLP:
1) Classification & Robustness: Accuracy, Macro-F1, Weighted-F1, Delta-F1
2) Benign Adversarial Safety: False Positive Rate (FPR), Delta-FPR, Flip Rate
3) Evidence Grounding: Positive-only & Corpus Token-level Span IoU
4) Faithfulness (ERASER standard): Comprehensiveness (↑) & Sufficiency (↓)
5) Deployment Efficiency: Inference Latency (ms/sample) & Throughput
"""

from __future__ import annotations

import re
import time
from typing import Callable, Dict, List, Sequence, Tuple


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    n = max(len(y_true), 1)
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / n

    labels = sorted(set(y_true) | set(y_pred))
    f1s: List[float] = []
    weighted_sum = 0.0
    total_support = 0
    per_class: Dict[str, float] = {}

    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        weighted_sum += f1 * support
        total_support += support
        per_class[f"f1_class_{lbl}"] = f1

    macro_f1 = sum(f1s) / max(len(f1s), 1)
    weighted_f1 = weighted_sum / max(total_support, 1)

    res: Dict[str, float] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }
    res.update(per_class)
    return res


def compute_robustness_drop(clean_f1: float, adv_f1: float) -> Dict[str, float]:
    delta = clean_f1 - adv_f1
    rel_pct = (delta / clean_f1 * 100.0) if clean_f1 > 0 else 0.0
    return {
        "delta_f1": delta,
        "relative_drop_pct": rel_pct,
    }


def compute_benign_adversarial_metrics(
    y_true: List[int],
    clean_preds: List[int],
    adv_preds: List[int],
    clean_label: int = 0,
) -> Dict[str, float]:
    """Measure over-sensitivity on benign/clean inputs perturbed with teencode or obfuscation."""
    n = max(len(y_true), 1)
    overall_flips = sum(int(c != a) for c, a in zip(clean_preds, adv_preds)) / n

    benign_indices = [i for i, y in enumerate(y_true) if y == clean_label]
    if not benign_indices:
        return {
            "benign_fpr_clean": 0.0,
            "benign_fpr_adv": 0.0,
            "delta_benign_fpr": 0.0,
            "benign_flip_rate": 0.0,
            "overall_flip_rate": overall_flips,
        }

    nb = len(benign_indices)
    fpr_clean = sum(int(clean_preds[i] != clean_label) for i in benign_indices) / nb
    fpr_adv = sum(int(adv_preds[i] != clean_label) for i in benign_indices) / nb
    benign_flips = sum(
        int(clean_preds[i] == clean_label and adv_preds[i] != clean_label) for i in benign_indices
    ) / nb

    return {
        "benign_fpr_clean": fpr_clean,
        "benign_fpr_adv": fpr_adv,
        "delta_benign_fpr": fpr_adv - fpr_clean,
        "benign_flip_rate": benign_flips,
        "overall_flip_rate": overall_flips,
    }


_OUTER_PUNCT_STRIP_RE = re.compile(r"^[^\w]+|[^\w]+$", flags=re.UNICODE)


def _normalize_iou_tokens(spans: List[str]) -> set:
    toks = set()
    for raw_tok in " ".join(spans).lower().split():
        cleaned = _OUTER_PUNCT_STRIP_RE.sub("", raw_tok)
        toks.add(cleaned if cleaned else raw_tok)
    return toks


def compute_evidence_iou(gold_spans: List[str], pred_spans: List[str]) -> float:
    """Token-level IoU between ground-truth evidence spans and predicted rationale spans."""
    gold_toks = _normalize_iou_tokens(gold_spans)
    pred_toks = _normalize_iou_tokens(pred_spans)
    if not gold_toks and not pred_toks:
        return 1.0
    union = gold_toks | pred_toks
    if not union:
        return 0.0
    return len(gold_toks & pred_toks) / len(union)


def compute_word_mask_iou(gold_mask: Sequence[int], pred_mask: Sequence[int]) -> float:
    """Word-level binary mask IoU for exact word-aligned predictions."""
    inter = sum(int(g == 1 and p == 1) for g, p in zip(gold_mask, pred_mask))
    union = sum(int(g == 1 or p == 1) for g, p in zip(gold_mask, pred_mask))
    if union == 0:
        return 1.0
    return inter / union


def compute_corpus_evidence_iou(
    gold_spans_list: List[List[str]],
    pred_spans_list: List[List[str]],
) -> Dict[str, float]:
    """Report both positive-only Span IoU (standard, avoids inflation from empty clean samples)
    and all-sample IoU.
    """
    all_ious: List[float] = []
    pos_ious: List[float] = []
    for gold, pred in zip(gold_spans_list, pred_spans_list):
        iou = compute_evidence_iou(gold, pred)
        all_ious.append(iou)
        if any(s.strip() for s in gold):
            pos_ious.append(iou)

    return {
        "evidence_iou_positive": sum(pos_ious) / max(len(pos_ious), 1),
        "evidence_iou_all": sum(all_ious) / max(len(all_ious), 1),
        "num_positive_samples": float(len(pos_ious)),
    }


def compute_faithfulness_metrics(
    orig_probs: Sequence[float],
    comp_probs_by_k: Dict[float, Sequence[float]],
    suff_probs_by_k: Dict[float, Sequence[float]],
) -> Dict[str, float]:
    """ERASER AOPC-style Faithfulness metrics over predicted class probability p(y_hat | x):
      - Comprehensiveness (↑): mean_k [ p(y_hat | x) - p(y_hat | x \\ r_k) ]
      - Sufficiency       (↓): mean_k [ p(y_hat | x) - p(y_hat | r_k) ]
    """
    n = max(len(orig_probs), 1)
    comp_per_k: List[float] = []
    suff_per_k: List[float] = []
    out: Dict[str, float] = {}

    for k, p_removed in sorted(comp_probs_by_k.items()):
        val = sum(p0 - pr for p0, pr in zip(orig_probs, p_removed)) / n
        comp_per_k.append(val)
        out[f"comprehensiveness@{k:.2f}"] = val

    for k, p_kept in sorted(suff_probs_by_k.items()):
        val = sum(p0 - pk for p0, pk in zip(orig_probs, p_kept)) / n
        suff_per_k.append(val)
        out[f"sufficiency@{k:.2f}"] = val

    out["comprehensiveness"] = sum(comp_per_k) / max(len(comp_per_k), 1)
    out["sufficiency"] = sum(suff_per_k) / max(len(suff_per_k), 1)
    return out


def measure_inference_latency(
    predict_fn: Callable[[], None],
    num_samples: int,
    warmup_runs: int = 3,
    timed_runs: int = 10,
    use_cuda: bool = False,
) -> Dict[str, float]:
    """Measure average inference speed (ms/sample) and throughput (samples/sec)."""
    torch_cuda = None
    if use_cuda:
        import torch

        if torch.cuda.is_available():
            torch_cuda = torch.cuda

    for _ in range(warmup_runs):
        predict_fn()
    if torch_cuda is not None:
        torch_cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(timed_runs):
        predict_fn()
    if torch_cuda is not None:
        torch_cuda.synchronize()
    elapsed = time.perf_counter() - t0

    total_samples = max(num_samples * timed_runs, 1)
    return {
        "ms_per_sample": (elapsed / total_samples) * 1000.0,
        "samples_per_sec": total_samples / max(elapsed, 1e-9),
    }