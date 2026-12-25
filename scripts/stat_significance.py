"""Statistical Significance Testing for ViAdv-NLP:
  1) Paired Bootstrap Resampling (B=10,000) for Macro-F1 difference (95% CI + two-sided p-value)
  2) McNemar's Test (continuity-corrected chi-square) on paired predictions
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import compute_classification_metrics


def fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = np.unique(np.concatenate([y_true, y_pred]))
    if len(labels) == 0:
        return 0.0
    f1s = []
    for lbl in labels:
        tp = int(np.sum((y_true == lbl) & (y_pred == lbl)))
        fp = int(np.sum((y_true != lbl) & (y_pred == lbl)))
        fn = int(np.sum((y_true == lbl) & (y_pred != lbl)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(labels)


def paired_bootstrap_f1(
    y_true: List[int],
    pred_a: List[int],
    pred_b: List[int],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)
    n = len(yt)

    obs_a = fast_macro_f1(yt, pa)
    obs_b = fast_macro_f1(yt, pb)
    obs_diff = obs_b - obs_a

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = fast_macro_f1(yt[idx], pb[idx]) - fast_macro_f1(yt[idx], pa[idx])

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value under null H0: diff == 0 (shifted distribution)
    centered = diffs - diffs.mean()
    p_val = float(np.mean(np.abs(centered) >= abs(obs_diff)))

    return {
        "f1_model_a": round(obs_a * 100, 2),
        "f1_model_b": round(obs_b * 100, 2),
        "diff_b_minus_a": round(obs_diff * 100, 2),
        "ci95_low": round(float(ci_low) * 100, 2),
        "ci95_high": round(float(ci_high) * 100, 2),
        "bootstrap_p": round(p_val, 5),
    }


def paired_bootstrap_cluster_f1(
    y_true: List[int],
    preds_a_by_split: List[List[int]],
    preds_b_by_split: List[List[int]],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster-level paired bootstrap resampling utterance IDs jointly across multiple attack splits."""
    yt_1d = np.asarray(y_true, dtype=np.int64)
    n = len(yt_1d)
    k = len(preds_a_by_split)
    assert k > 0 and k == len(preds_b_by_split)
    yt_mat = np.broadcast_to(yt_1d, (k, n))
    pa_mat = np.asarray(preds_a_by_split, dtype=np.int64)
    pb_mat = np.asarray(preds_b_by_split, dtype=np.int64)

    obs_a = fast_macro_f1(yt_mat.ravel(), pa_mat.ravel())
    obs_b = fast_macro_f1(yt_mat.ravel(), pb_mat.ravel())
    obs_diff = obs_b - obs_a

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = (
            fast_macro_f1(yt_mat[:, idx].ravel(), pb_mat[:, idx].ravel())
            - fast_macro_f1(yt_mat[:, idx].ravel(), pa_mat[:, idx].ravel())
        )

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    centered = diffs - diffs.mean()
    p_val = float(np.mean(np.abs(centered) >= abs(obs_diff)))

    return {
        "f1_model_a": round(obs_a * 100, 2),
        "f1_model_b": round(obs_b * 100, 2),
        "diff_b_minus_a": round(obs_diff * 100, 2),
        "ci95_low": round(float(ci_low) * 100, 2),
        "ci95_high": round(float(ci_high) * 100, 2),
        "bootstrap_p": round(p_val, 5),
    }


def mcnemar_test(y_true: List[int], pred_a: List[int], pred_b: List[int]) -> Dict[str, float]:
    n01 = sum(1 for y, a, b in zip(y_true, pred_a, pred_b) if a != y and b == y)  # B right, A wrong
    n10 = sum(1 for y, a, b in zip(y_true, pred_a, pred_b) if a == y and b != y)  # A right, B wrong
    disc = n01 + n10
    if disc == 0:
        return {"n01_b_wins": 0, "n10_a_wins": 0, "mcnemar_chi2": 0.0, "mcnemar_p": 1.0}
    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / disc if abs(n01 - n10) > 1 else 0.0
    # Survival function for chi-square with df=1 is erfc(sqrt(chi2 / 2))
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n01_b_wins": n01,
        "n10_a_wins": n10,
        "mcnemar_chi2": round(chi2, 4),
        "mcnemar_p": round(p_val, 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired significance testing between two evaluated models.")
    parser.add_argument("--pred_a", type=str, required=True, help="Baseline predictions.json (Model A)")
    parser.add_argument("--pred_b", type=str, required=True, help="Proposed predictions.json (Model B)")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    with open(args.pred_a, "r", encoding="utf-8") as fa, open(args.pred_b, "r", encoding="utf-8") as fb:
        data_a = json.load(fa)
        data_b = json.load(fb)

    common_splits = [k for k in data_a.keys() if k in data_b]
    report: Dict[str, Any] = {}

    print(f"=== Paired Significance: B ({args.pred_b}) vs A ({args.pred_a}) ===")
    print(f"{'Split':28s} | {'F1(A)':>7s} | {'F1(B)':>7s} | {'Diff':>7s} | {'Boot p':>8s} | {'McNemar p':>9s}")
    print("-" * 82)

    for sp in common_splits:
        y_true = data_a[sp]["y_true"]
        pa = data_a[sp]["y_pred"]
        pb = data_b[sp]["y_pred"]
        boot = paired_bootstrap_f1(y_true, pa, pb, n_resamples=args.resamples, seed=args.seed)
        mcn = mcnemar_test(y_true, pa, pb)
        report[sp] = {**boot, **mcn}
        sig = "**" if boot["bootstrap_p"] < 0.01 else ("*" if boot["bootstrap_p"] < 0.05 else "")
        print(
            f"{sp:28s} | {boot['f1_model_a']:6.2f}% | {boot['f1_model_b']:6.2f}% | "
            f"{boot['diff_b_minus_a']:+6.2f}% | {boot['bootstrap_p']:7.4f}{sig:1s} | {mcn['mcnemar_p']:9.4f}"
        )

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved significance report -> {out_p}")


if __name__ == "__main__":
    main()