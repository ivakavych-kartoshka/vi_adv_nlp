"""Matched-500 RQ4 Evaluation & End-to-End Latency Comparison on ViHSD.
Fixes the n_eval mismatch trap by evaluating all systems on the exact same first 500 samples
of vihsd_test.jsonl, asserting 100% y_true alignment, computing end-to-end GPU latency & slowdown,
and running paired bootstrap significance tests (B=10000, seed=42).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.stat_significance import paired_bootstrap_f1
from src.baselines.text_normalizer import ClassicalVietnameseNormalizer
from src.data.dataset import load_jsonl
from src.eval.metrics import compute_classification_metrics

S3_SPLITS: List[Tuple[str, str]] = [
    ("Drop", "diacritic_drop_s3"),
    ("Swap", "diacritic_swap_s3"),
    ("Teencode", "teencode_phonetic_s3"),
    ("Obfusc.", "obfuscation_leetspeak_s3"),
    ("Compound", "compound_attack_s3"),
]


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _is_collapsed(y_pred: List[int]) -> bool:
    return len(y_pred) > 0 and len(set(y_pred)) <= 1


def _measure_rulenorm_cpu_ms(texts: List[str], repeats: int = 3) -> float:
    if not texts:
        return 0.0
    norm = ClassicalVietnameseNormalizer()
    _ = [norm.normalize(t) for t in texts[: min(64, len(texts))]]
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = [norm.normalize(t) for t in texts]
    elapsed = time.perf_counter() - t0
    return (elapsed / max(len(texts) * repeats, 1)) * 1000.0


def _extract_total_latency(
    eval_data: Dict[str, Any],
    kind: str,
    seq2seq_lat_path: Optional[Path] = None,
    llm_norm_lat_path: Optional[Path] = None,
    rulenorm_cpu_ms: float = 0.0,
) -> Optional[float]:
    lat = eval_data.get("latency", {})
    if kind == "direct":
        val = lat.get("end_to_end_ms_per_sample", lat.get("ms_per_sample"))
        return float(val) if val is not None else None

    if kind == "rulenorm":
        if "end_to_end_ms_per_sample" in lat:
            return float(lat["end_to_end_ms_per_sample"])
        base = lat.get("ms_per_sample")
        if base is not None:
            return float(base) + rulenorm_cpu_ms
        return None

    if kind == "seq2seq_norm":
        cls_ms = float(lat.get("end_to_end_ms_per_sample", lat.get("ms_per_sample", 0.0)))
        if seq2seq_lat_path and seq2seq_lat_path.exists():
            sdata = _load_json(seq2seq_lat_path).get("ms_per_sample", {})
            s3_vals = [float(v) for k, v in sdata.items() if k.endswith("_s3")]
            norm_ms = _mean(s3_vals) if s3_vals else _mean([float(v) for v in sdata.values()])
            return norm_ms + cls_ms
        return None

    if kind == "llm_norm":
        cls_ms = float(lat.get("end_to_end_ms_per_sample", lat.get("ms_per_sample", 0.0)))
        if llm_norm_lat_path and llm_norm_lat_path.exists():
            ldata = _load_json(llm_norm_lat_path).get("ms_per_sample", {})
            s3_vals = [float(v) for k, v in ldata.items() if k.endswith("_s3")]
            norm_ms = _mean(s3_vals) if s3_vals else _mean([float(v) for v in ldata.values()])
            return norm_ms + cls_ms
        return None

    if kind == "llm_classify":
        adv = eval_data.get("adversarial", {})
        s3_lat = [float(adv[sp]["ms_per_sample"]) for _, sp in S3_SPLITS if sp in adv and "ms_per_sample" in adv[sp]]
        if s3_lat:
            return _mean(s3_lat)
        val = lat.get("ms_per_sample")
        return float(val) if val is not None else None

    return None


def _compute_split_f1_from_preds(
    preds_data: Dict[str, Any],
    split_key: str,
    y_true_ref: List[int],
    n_samples: int,
    sys_name: str,
) -> Tuple[Optional[float], Optional[List[int]], Optional[str]]:
    if split_key not in preds_data:
        return None, None, None
    sp = preds_data[split_key]
    yt = sp["y_true"]
    yp = sp["y_pred"]
    if len(yt) < n_samples or len(yp) < n_samples:
        raise AssertionError(f"{sys_name}/{split_key}: expected >= {n_samples} samples, got {len(yt)}")
    yt_slice = [int(x) for x in yt[:n_samples]]
    yp_slice = [int(x) for x in yp[:n_samples]]
    assert yt_slice == y_true_ref, f"y_true mismatch on {sys_name}/{split_key} (matched-{n_samples})"
    if _is_collapsed(yp_slice):
        return None, yp_slice, f"Single-class collapse in {sys_name}/{split_key}: unique_preds={sorted(set(yp_slice))}"
    m = compute_classification_metrics(yt_slice, yp_slice)
    return m["macro_f1"] * 100.0, yp_slice, None


def run_matched500_eval(
    runs_dir: Path,
    clean_test_path: Path,
    seq2seq_latency_json: Optional[Path] = None,
    llm_norm_latency_json: Optional[Path] = None,
    n_samples: int = 500,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    clean_records = load_jsonl(clean_test_path)[:n_samples]
    assert len(clean_records) == n_samples, f"Expected {n_samples} clean records, got {len(clean_records)}"
    y_true_ref = [int(r["label"]) for r in clean_records]
    rulenorm_cpu_ms = _measure_rulenorm_cpu_ms([r["text"] for r in clean_records])

    specs: List[Dict[str, Any]] = [
        {
            "name": "PhoBERT Standard s42",
            "eval_json": runs_dir / "phobert_standard_s42" / "eval_results.json",
            "pred_json": runs_dir / "phobert_standard_s42" / "eval_results_predictions.json",
            "lat_kind": "direct",
        },
        {
            "name": "+RuleNorm",
            "eval_json": runs_dir / "phobert_standard_s42" / "eval_results_norm.json",
            "pred_json": runs_dir / "phobert_standard_s42" / "eval_results_norm_predictions.json",
            "lat_kind": "rulenorm",
        },
        {
            "name": "+Seq2SeqNorm",
            "eval_json": runs_dir / "phobert_standard_s42" / "eval_results_seq2seq_norm.json",
            "pred_json": runs_dir / "phobert_standard_s42" / "eval_results_seq2seq_norm_predictions.json",
            "lat_kind": "seq2seq_norm",
        },
        {
            "name": "+LLM-Norm Qwen2.5",
            "eval_json": runs_dir / "phobert_standard_s42" / "eval_results_llm_norm.json",
            "pred_json": runs_dir / "phobert_standard_s42" / "eval_results_llm_norm_predictions.json",
            "lat_kind": "llm_norm",
        },
        {
            "name": "AdvTrain s42",
            "eval_json": runs_dir / "phobert_adv_train_s42" / "eval_results.json",
            "pred_json": runs_dir / "phobert_adv_train_s42" / "eval_results_predictions.json",
            "lat_kind": "direct",
        },
        {
            "name": "EvidRobust s42",
            "eval_json": runs_dir / "phobert_evidence_robust_s42" / "eval_results.json",
            "pred_json": runs_dir / "phobert_evidence_robust_s42" / "eval_results_predictions.json",
            "lat_kind": "direct",
        },
        {
            "name": "EvidRobust+RuleNorm s42",
            "eval_json": runs_dir / "phobert_evidence_robust_s42" / "eval_results_rulenorm.json",
            "pred_json": runs_dir / "phobert_evidence_robust_s42" / "eval_results_rulenorm_predictions.json",
            "lat_kind": "rulenorm",
        },
        {
            "name": "Qwen2.5-7B Zero-Shot",
            "eval_json": runs_dir / "llm_qwen25_7b_zeroshot.json",
            "pred_json": runs_dir / "llm_qwen25_7b_zeroshot_predictions.json",
            "lat_kind": "llm_classify",
        },
        {
            "name": "Qwen2.5-7B Few-Shot",
            "eval_json": runs_dir / "llm_qwen25_7b_fewshot.json",
            "pred_json": runs_dir / "llm_qwen25_7b_fewshot_predictions.json",
            "lat_kind": "llm_classify",
        },
        {
            "name": "Llama-3-8B Few-Shot",
            "eval_json": runs_dir / "llm_llama3_8b_fewshot.json",
            "pred_json": runs_dir / "llm_llama3_8b_fewshot_predictions.json",
            "lat_kind": "llm_classify",
        },
    ]

    rows: List[Dict[str, Any]] = []
    preds_by_sys: Dict[str, Dict[str, List[int]]] = {}
    excluded: List[Dict[str, str]] = []

    for sp in specs:
        ej: Path = sp["eval_json"]
        pj: Path = sp["pred_json"]
        if not ej.exists():
            continue
        edata = _load_json(ej)
        has_preds = pj.exists()
        pdata = _load_json(pj) if has_preds else None

        row: Dict[str, Any] = {
            "system": sp["name"],
            "n_eval": n_samples,
            "source_n_eval": edata.get("num_test_samples", n_samples),
            "predictions_verified": has_preds,
        }
        sys_preds: Dict[str, List[int]] = {}
        collapsed_reason: Optional[str] = None

        if pdata is not None:
            clean_f1, yp_c, err_c = _compute_split_f1_from_preds(pdata, "clean", y_true_ref, n_samples, sp["name"])
            if err_c:
                collapsed_reason = err_c
            if yp_c is not None:
                sys_preds["clean"] = yp_c
            row["Clean"] = round(clean_f1, 2) if clean_f1 is not None else ""

            s3_vals: List[float] = []
            for col_name, split_key in S3_SPLITS:
                f1_val, yp_a, err_a = _compute_split_f1_from_preds(pdata, split_key, y_true_ref, n_samples, sp["name"])
                if err_a and collapsed_reason is None:
                    collapsed_reason = err_a
                if yp_a is not None:
                    sys_preds[split_key] = yp_a
                row[col_name] = round(f1_val, 2) if f1_val is not None else ""
                if f1_val is not None:
                    s3_vals.append(f1_val)
            row["Avg S3"] = round(_mean(s3_vals), 2) if s3_vals else ""
        else:
            src_n = int(edata.get("num_test_samples", -1))
            assert src_n == n_samples, (
                f"{sp['name']}: predictions.json missing and num_test_samples={src_n} != {n_samples}"
            )
            row["Clean"] = round(edata.get("clean", {}).get("macro_f1", 0.0) * 100.0, 2)
            adv = edata.get("adversarial", {})
            s3_vals = []
            for col_name, split_key in S3_SPLITS:
                if split_key in adv:
                    v = adv[split_key]["macro_f1"] * 100.0
                    row[col_name] = round(v, 2)
                    s3_vals.append(v)
                else:
                    row[col_name] = ""
            row["Avg S3"] = round(_mean(s3_vals), 2) if s3_vals else ""

        if collapsed_reason:
            excluded.append({"system": sp["name"], "reason": collapsed_reason})
            continue

        lat_ms = _extract_total_latency(
            edata,
            sp["lat_kind"],
            seq2seq_lat_path=seq2seq_latency_json,
            llm_norm_lat_path=llm_norm_latency_json,
            rulenorm_cpu_ms=rulenorm_cpu_ms,
        )
        row["Latency (ms/sample)"] = round(lat_ms, 3) if lat_ms is not None else ""
        row["Slowdown vs Ours"] = ""
        rows.append(row)
        if sys_preds:
            preds_by_sys[sp["name"]] = sys_preds

    # Compute Slowdown vs EvidRobust s42
    ours_lat = next(
        (r["Latency (ms/sample)"] for r in rows if r["system"] == "EvidRobust s42" and r["Latency (ms/sample)"] != ""),
        None,
    )
    if ours_lat and float(ours_lat) > 0:
        for r in rows:
            if r["Latency (ms/sample)"] != "":
                r["Slowdown vs Ours"] = f"{float(r['Latency (ms/sample)']) / float(ours_lat):.2f}x"

    # Paired bootstrap B=10000 comparisons
    significance: Dict[str, Any] = {}
    ours_candidates = ["EvidRobust s42", "EvidRobust+RuleNorm s42"]
    baseline_candidates = ["+LLM-Norm Qwen2.5", "+Seq2SeqNorm"]
    for ours_name in ours_candidates:
        if ours_name not in preds_by_sys:
            continue
        for base_name in baseline_candidates:
            if base_name not in preds_by_sys:
                continue
            pair_key = f"{ours_name}__vs__{base_name}"
            pair_res: Dict[str, Any] = {}
            concat_y: List[int] = []
            concat_a: List[int] = []
            concat_b: List[int] = []
            for _, split_key in S3_SPLITS:
                if split_key in preds_by_sys[ours_name] and split_key in preds_by_sys[base_name]:
                    pa = preds_by_sys[base_name][split_key]
                    pb = preds_by_sys[ours_name][split_key]
                    boot = paired_bootstrap_f1(
                        y_true_ref, pa, pb, n_resamples=bootstrap_resamples, seed=seed
                    )
                    pair_res[split_key] = {
                        "delta": boot["diff_b_minus_a"],
                        "p_value": boot["bootstrap_p"],
                        "ci_95": [boot["ci95_low"], boot["ci95_high"]],
                        "f1_baseline": boot["f1_model_a"],
                        "f1_ours": boot["f1_model_b"],
                    }
                    concat_y.extend(y_true_ref)
                    concat_a.extend(pa)
                    concat_b.extend(pb)
            if concat_y:
                boot_all = paired_bootstrap_f1(
                    concat_y, concat_a, concat_b, n_resamples=bootstrap_resamples, seed=seed
                )
                pair_res["pooled_s3"] = {
                    "delta": boot_all["diff_b_minus_a"],
                    "p_value": boot_all["bootstrap_p"],
                    "ci_95": [boot_all["ci95_low"], boot_all["ci95_high"]],
                    "f1_baseline": boot_all["f1_model_a"],
                    "f1_ours": boot_all["f1_model_b"],
                }
            significance[pair_key] = pair_res

    payload = {
        "dataset": "vihsd",
        "n_eval": n_samples,
        "rulenorm_cpu_ms_per_sample": round(rulenorm_cpu_ms, 4),
        "bootstrap_resamples": bootstrap_resamples,
        "seed": seed,
        "rows": rows,
        "significance": significance,
        "excluded": excluded,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "rq4_matched500.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        _write_rq4_tables(rows, out_dir)

    return payload


def _write_rq4_tables(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    cols = [
        "system", "n_eval", "Clean", "Drop", "Swap", "Teencode", "Obfusc.",
        "Compound", "Avg S3", "Latency (ms/sample)", "Slowdown vs Ours",
    ]
    csv_path = out_dir / "table_rq4_matched500_latency.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})

    tex_path = out_dir / "table_rq4_matched500_latency.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write("\\begin{tabular}{lrrrrrrrrrr}\n\\toprule\n")
        f.write("System & $n$ & Clean & Drop & Swap & Teen. & Obf. & Comp. & Avg S3 & Lat.(ms) & Slowdown \\\\\n\\midrule\n")
        for r in rows:
            vals = [str(r.get(c, "-")) if r.get(c, "") != "" else "-" for c in cols]
            vals[0] = vals[0].replace("_", "\\_")
            f.write(" & ".join(vals) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\caption{Matched-500 RQ4 robustness and end-to-end latency comparison on ViHSD.}\n")
        f.write("\\end{table*}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Matched-500 RQ4 evaluation and paired bootstrap tests.")
    parser.add_argument("--runs_dir", type=str, default="runs/vihsd")
    parser.add_argument("--clean_test", type=str, default="data/raw/vihsd_test.jsonl")
    parser.add_argument("--seq2seq_latency_json", type=str, default="data/adv_seq2seq_norm/vihsd_seq2seq_norm_latency.json")
    parser.add_argument("--llm_norm_latency_json", type=str, default="data/adv_llm_norm/llm_norm_latency.json")
    parser.add_argument("--n_samples", type=int, default=500)
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="results_paper_ready")
    args = parser.parse_args()

    res = run_matched500_eval(
        runs_dir=Path(args.runs_dir),
        clean_test_path=Path(args.clean_test),
        seq2seq_latency_json=Path(args.seq2seq_latency_json),
        llm_norm_latency_json=Path(args.llm_norm_latency_json),
        n_samples=args.n_samples,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        out_dir=Path(args.out_dir),
    )
    print(f"Matched-{args.n_samples} evaluation complete: {len(res['rows'])} systems -> {args.out_dir}")


if __name__ == "__main__":
    main()
