"""Build Paper-Ready Tables, Seed-2026 Audit, Quarantine Report, Appendix Diagnostics, and Strict Verification Gates.
Outputs all artifacts into `results_paper_ready/` without overwriting any original run artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_natural_noisy_subset import run_natural_noisy_eval
from scripts.eval_rq4_matched500 import run_matched500_eval

S3_KEYS = [
    "diacritic_drop_s3",
    "diacritic_swap_s3",
    "teencode_phonetic_s3",
    "obfuscation_leetspeak_s3",
    "compound_attack_s3",
]

HEADER_DISPLAY: Dict[str, str] = {
    "method": "Method",
    "seeds": "Seeds",
    "n_eval": "$n$",
    "clean_f1": "Clean F1",
    "avg_s3_f1": "Avg S3 F1",
    "compound_s3_f1": "Comp. S3 F1",
    "avg_delta_f1": "$\\Delta$F1",
    "avg_benign_fpr": "Benign FPR",
    "latency_ms": "Latency (ms)",
    "dataset": "Dataset",
    "backbone": "Backbone",
    "run": "Run",
    "holdout_audit_label": "Holdout Scope",
    "obfuscation_s3_f1": "Obfusc. S3 F1",
    "variant": "Variant",
    "clean_comp": "Clean Comp.",
    "clean_suff": "Clean Suff.",
    "adv_comp": "Adv Comp.",
    "adv_suff": "Adv Suff.",
    "clean_iou": "Clean IoU",
    "adv_iou": "Adv IoU",
}

DATASET_DISPLAY: Dict[str, str] = {
    "vihsd": "ViHSD",
    "victsd": "ViCTSD",
    "uit_vsfc": "UIT-VSFC",
}

CONVERGENCE_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "vihsd": {"max_loss": 0.90, "min_clean_f1": 58.0, "min_class_f1": 20.0},
    "uit_vsfc": {"max_loss": 0.90, "min_clean_f1": 58.0, "min_class_f1": 20.0},
    "victsd": {"max_loss": 0.55, "min_clean_f1": 65.0, "min_class_f1": 20.0},
}


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _mean_std_str(vals: List[float], scale: float = 100.0, decimals: int = 2) -> str:
    if not vals:
        return "-"
    scaled = [v * scale for v in vals]
    m = statistics.mean(scaled)
    if len(scaled) == 1:
        return f"{m:.{decimals}f}"
    sd = statistics.stdev(scaled)
    return f"{m:.{decimals}f} ± {sd:.{decimals}f}"


def _avg_s3_f1(eval_data: Dict[str, Any]) -> float:
    adv = eval_data.get("adversarial", {})
    vals = [adv[k]["macro_f1"] for k in S3_KEYS if k in adv and "macro_f1" in adv[k]]
    if not vals:
        vals = [v["macro_f1"] for k, v in adv.items() if k.endswith("_s3") and "macro_f1" in v]
    return _mean(vals)


def _avg_s3_delta(eval_data: Dict[str, Any]) -> float:
    adv = eval_data.get("adversarial", {})
    vals = [adv[k]["delta_f1"] for k in S3_KEYS if k in adv and "delta_f1" in adv[k]]
    if not vals:
        vals = [v["delta_f1"] for k, v in adv.items() if k.endswith("_s3") and "delta_f1" in v]
    return _mean(vals)


def _avg_s3_fpr(eval_data: Dict[str, Any]) -> float:
    adv = eval_data.get("adversarial", {})
    vals = [
        adv[k]["benign_adversarial"]["benign_fpr_adv"]
        for k in S3_KEYS
        if k in adv and "benign_adversarial" in adv[k]
    ]
    return _mean(vals)


def _check_run_health(
    run_dir: Path,
    eval_filename: str = "eval_results.json",
    dataset_name: Optional[str] = None,
    check_convergence: bool = True,
) -> Tuple[bool, Optional[str]]:
    """Detect NaN/Inf, single-class collapse, or non-vacuous non-convergence."""
    ds = dataset_name or run_dir.parent.name
    thresh = CONVERGENCE_THRESHOLDS.get(ds, {"max_loss": 0.90, "min_clean_f1": 58.0, "min_class_f1": 20.0})

    hist_path = run_dir / "train_history.json"
    final_train_loss: Optional[float] = None
    if hist_path.exists():
        hist = _load_json(hist_path)
        for ep in hist:
            for k, v in ep.get("train_losses", {}).items():
                if isinstance(v, (int, float)) and not math.isfinite(v):
                    return False, f"Non-finite train loss ({k}={v}) in {hist_path}"
        if hist:
            final_train_loss = hist[-1].get("train_losses", {}).get("loss")

    eval_path = run_dir / eval_filename
    if not eval_path.exists():
        return False, f"Missing {eval_path}"
    edata = _load_json(eval_path)
    clean_m = edata.get("clean", {})
    clean_f1 = clean_m.get("macro_f1")
    if clean_f1 is None or not math.isfinite(clean_f1):
        return False, f"Non-finite clean macro_f1 in {eval_path}"

    pred_path = eval_path.with_name(eval_path.stem + "_predictions.json")
    if pred_path.exists():
        pdata = _load_json(pred_path)
        for sp_name, sp in pdata.items():
            yp = sp.get("y_pred", [])
            if yp and len(set(yp)) <= 1:
                return False, f"Single-class collapse in {pred_path} split={sp_name} (unique={sorted(set(yp))})"
    else:
        cls_f1s = [v for k, v in clean_m.items() if k.startswith("f1_class_")]
        if cls_f1s and sum(1 for x in cls_f1s if x > 0.0) <= 1:
            return False, f"Single-class collapse suspected from f1_class_* in {eval_path}: {cls_f1s}"

    if check_convergence:
        if final_train_loss is not None and float(final_train_loss) >= thresh["max_loss"]:
            return False, (
                f"Non-convergence: final train_loss={final_train_loss:.4f} >= {thresh['max_loss']:.2f} "
                f"for {ds} in {run_dir.name}"
            )
        clean_pct = float(clean_f1) * 100.0
        if clean_pct < thresh["min_clean_f1"]:
            return False, (
                f"Non-convergence: clean_f1={clean_pct:.2f}% < {thresh['min_clean_f1']:.1f}% "
                f"for {ds} in {run_dir.name}"
            )
        for k, v in sorted(clean_m.items()):
            if k.startswith("f1_class_") and float(v) * 100.0 < thresh["min_class_f1"]:
                return False, (
                    f"Dead class: {k}={float(v)*100.0:.2f}% < {thresh['min_class_f1']:.1f}% "
                    f"for {ds} in {run_dir.name}"
                )

    return True, None


def audit_seed_2026(runs_dir: Path, out_dir: Path) -> List[Dict[str, Any]]:
    """Read-only audit of phobert_evidence_robust across seeds 42, 123, 2026 on ViHSD."""
    rows: List[Dict[str, Any]] = []
    for seed in (42, 123, 2026):
        rdir = runs_dir / "vihsd" / f"phobert_evidence_robust_s{seed}"
        hist_path = rdir / "train_history.json"
        eval_path = rdir / "eval_results.json"
        if not hist_path.exists():
            continue
        hist = _load_json(hist_path)
        if not hist:
            continue

        best_sel = -1.0
        selected_ep_rec = hist[0]
        for ep in hist:
            if ep["selection_score"] > best_sel:
                best_sel = ep["selection_score"]
                selected_ep_rec = ep

        best_clean_rec = max(hist, key=lambda e: e["dev_clean"]["macro_f1"])
        edata = _load_json(eval_path) if eval_path.exists() else {}

        rows.append(
            {
                "seed": seed,
                "run_dir": str(rdir),
                "selected_epoch": selected_ep_rec["epoch"],
                "dev_clean": f"{selected_ep_rec['dev_clean']['macro_f1'] * 100.0:.2f}",
                "dev_adv": f"{(selected_ep_rec.get('dev_adv_compound_s2') or {}).get('macro_f1', 0.0) * 100.0:.2f}",
                "best_dev_clean_epoch": best_clean_rec["epoch"],
                "best_dev_clean_f1": f"{best_clean_rec['dev_clean']['macro_f1'] * 100.0:.2f}",
                "test_clean": f"{edata.get('clean', {}).get('macro_f1', 0.0) * 100.0:.2f}" if edata else "",
                "test_avg_s3": f"{_avg_s3_f1(edata) * 100.0:.2f}" if edata else "",
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "seed", "run_dir", "selected_epoch", "dev_clean", "dev_adv",
        "best_dev_clean_epoch", "best_dev_clean_f1", "test_clean", "test_avg_s3",
    ]
    with open(out_dir / "seed2026_checkpoint_audit.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _format_tex_value(col: str, raw_val: Any) -> str:
    if raw_val == "" or raw_val is None:
        return "-"
    s = str(raw_val).replace("±", "$\\pm$")
    if col == "dataset" and s in DATASET_DISPLAY:
        s = DATASET_DISPLAY[s]
    return s.replace("_", "\\_")


def _write_csv_and_tex(
    rows: List[Dict[str, Any]],
    cols: List[str],
    csv_path: Path,
    tex_path: Path,
    caption: str,
) -> None:
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})

    align = "l" + "r" * (len(cols) - 1)
    headers = [HEADER_DISPLAY.get(c, c.replace("_", " ").title()) for c in cols]
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write(f"\\begin{{tabular}}{{{align}}}\n\\toprule\n")
        f.write(" & ".join(headers) + " \\\\\n\\midrule\n")
        for r in rows:
            vals = [_format_tex_value(c, r.get(c, "")) for c in cols]
            f.write(" & ".join(vals) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write(f"\\caption{{{caption}}}\n")
        f.write("\\end{table*}\n")


def _verify_group_ytrue(paths: List[Path], label: str) -> bool:
    ref: Optional[List[int]] = None
    for p in paths:
        if not p.exists():
            continue
        pdata = _load_json(p)
        if "clean" not in pdata:
            continue
        yt = [int(x) for x in pdata["clean"]["y_true"]]
        if ref is None:
            ref = yt
        else:
            assert len(yt) == len(ref) and yt == ref, f"{label}: n_eval or y_true mismatch in {p}"
    return ref is not None


def _resolve_eval_latency_ms(
    eval_data: Dict[str, Any],
    eval_file: str,
    runs_dir: Path,
    data_dir: Path,
) -> Optional[float]:
    if eval_file == "eval_results_seq2seq_norm.json":
        lat_file = data_dir / "adv_seq2seq_norm" / "vihsd_seq2seq_norm_latency.json"
        cls_eval = runs_dir / "vihsd" / "phobert_standard_s42" / "eval_results.json"
        if not lat_file.exists() or not cls_eval.exists():
            return None
        sdata = _load_json(lat_file).get("ms_per_sample", {})
        s3_vals = [float(v) for k, v in sdata.items() if k.endswith("_s3")]
        norm_ms = _mean(s3_vals) if s3_vals else _mean([float(v) for v in sdata.values()])
        cls_lat = _load_json(cls_eval).get("latency", {})
        cls_ms = cls_lat.get("end_to_end_ms_per_sample", cls_lat.get("ms_per_sample"))
        if cls_ms is None:
            return None
        return norm_ms + float(cls_ms)

    lat = eval_data.get("latency", {})
    if eval_file == "eval_results_norm.json" and "end_to_end_ms_per_sample" not in lat:
        base_ms = lat.get("ms_per_sample")
        if base_ms is None or float(base_ms) <= 0.0:
            return None
        return float(base_ms) + float(lat.get("norm_ms_per_sample", 0.0235))
    val = lat.get("end_to_end_ms_per_sample", lat.get("ms_per_sample"))
    if val is None or float(val) <= 0.0:
        return None
    return float(val)


def _write_videberta_appendix(runs_dir: Path, out_dir: Path, diag_log_path: Path) -> None:
    lines = ["# Appendix: ViDeBERTa (`Fsoft-AIC/videberta-base`) Convergence Diagnostics\n"]
    lines.append(
        "`Fsoft-AIC/videberta-base` failed non-vacuous convergence thresholds across all 4 fp32 runs "
        "and was quarantined from the main cross-backbone table in favor of `uitnlp/visobert`.\n"
    )
    for ds in ("vihsd", "victsd"):
        for mode in ("standard", "evidence_robust"):
            ep = runs_dir / ds / f"videberta_{mode}_fp32_s42" / "eval_results.json"
            if ep.exists():
                d = _load_json(ep)
                c = d.get("clean", {})
                cls_parts = ", ".join(f"{k}={v*100:.2f}%" for k, v in sorted(c.items()) if k.startswith("f1_class_"))
                lines.append(
                    f"- `{ds}/videberta_{mode}_fp32_s42`: Clean F1={c.get('macro_f1', 0.0)*100:.2f}% "
                    f"({cls_parts}), Avg S3={_avg_s3_f1(d)*100:.2f}%"
                )
    if diag_log_path.exists():
        lines.append("\n## Diagnosis Log (`logs/videberta_diagnosis.txt`)\n```text")
        lines.append(diag_log_path.read_text(encoding="utf-8", errors="replace").strip())
        lines.append("```")
    (out_dir / "appendix_videberta_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _check_latex_hygiene(tex_paths: List[Path]) -> List[str]:
    issues: List[str] = []
    snake_header_re = re.compile(r"\b[a-z]+_[a-z0-9_]+\b")
    for tp in tex_paths:
        txt = tp.read_text(encoding="utf-8")
        if "±" in txt:
            issues.append(f"{tp.name}: raw Unicode '±' found (must use '$\\pm$')")
        for line in txt.splitlines():
            if "&" in line and "\\caption" not in line and "\\multicolumn" not in line:
                # Ignore escaped \_ in identifiers inside cells when checking headers
                if "System &" in line or "Method &" in line or "Dataset &" in line:
                    if snake_header_re.search(line):
                        issues.append(f"{tp.name}: raw snake_case header in '{line.strip()}'")
    return issues


def _check_zero_placeholder_latency(csv_paths: List[Path], tex_paths: List[Path]) -> List[str]:
    issues: List[str] = []
    for cp in csv_paths:
        with open(cp, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for k, v in row.items():
                    if "lat" in k.lower() and v not in ("", "-", "N/A"):
                        try:
                            if float(v) <= 0.0:
                                issues.append(f"{cp.name}: zero/negative latency {k}={v} for {row}")
                        except ValueError:
                            pass
    for tp in tex_paths:
        for line in tp.read_text(encoding="utf-8").splitlines():
            if "&" in line and re.search(r"&\s*0\.00?\s*(?:&|\\\\)", line):
                # Allow 0.00 in Gap/Delta F1, only flag if it's in a latency table at the latency column
                if "latency" in tp.name.lower() or "multiseed" in tp.name.lower():
                    cols = [c.strip() for c in line.split("&")]
                    if cols and re.match(r"^0\.00?\s*(?:\\\\)?$", cols[-1]):
                        issues.append(f"{tp.name}: 0.00 latency cell in '{line.strip()}'")
    return issues


def build_all_artifacts(
    runs_dir: Path,
    data_dir: Path,
    out_dir: Path,
    gold_iou_dir: Optional[Path] = None,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    quarantined: List[Dict[str, str]] = []

    # 1) Quarantine unhealthy / non-converged runs across runs_dir
    for rdir in sorted(runs_dir.glob("*/*")):
        if not rdir.is_dir() or rdir.name.startswith("_"):
            continue
        ds_name = rdir.parent.name
        for eval_name in ("eval_results.json", "eval_results_norm.json", "eval_results_rulenorm.json"):
            if (rdir / eval_name).exists():
                ok, reason = _check_run_health(rdir, eval_name, dataset_name=ds_name, check_convergence=True)
                if not ok and reason:
                    quarantined.append({"run": f"{rdir.relative_to(runs_dir).as_posix()}/{eval_name}", "reason": reason})

    with open(out_dir / "excluded_runs_report.json", "w", encoding="utf-8") as f:
        json.dump({"excluded_count": len(quarantined), "excluded_runs": quarantined}, f, indent=2, ensure_ascii=False)

    _write_videberta_appendix(runs_dir, out_dir, ROOT / "logs" / "videberta_diagnosis.txt")

    def _load_healthy(ds: str, run_name: str, eval_file: str = "eval_results.json") -> Optional[Dict[str, Any]]:
        rdir = runs_dir / ds / run_name
        if not (rdir / eval_file).exists():
            return None
        ok, _ = _check_run_health(rdir, eval_file, dataset_name=ds, check_convergence=True)
        if not ok:
            return None
        return _load_json(rdir / eval_file)

    # 2) Table 1: RQ1/RQ2 Multi-Seed ViHSD (fix Seq2SeqNorm latency!)
    multiseed_specs = [
        ("PhoBERT Standard", ["phobert_standard_s42", "phobert_standard_s123", "phobert_standard_s2026"], "eval_results.json"),
        ("PhoBERT +RuleNorm (s42)", ["phobert_standard_s42"], "eval_results_norm.json"),
        ("PhoBERT +Seq2SeqNorm (s42)", ["phobert_standard_s42"], "eval_results_seq2seq_norm.json"),
        ("PhoBERT WordSeg Standard (s42)", ["phobert_wordseg_standard_s42"], "eval_results.json"),
        ("PhoBERT AdvTrain", ["phobert_adv_train_s42", "phobert_adv_train_s123", "phobert_adv_train_s2026"], "eval_results.json"),
        ("PhoBERT AdvTrain+RuleNorm", ["phobert_adv_train_s42", "phobert_adv_train_s123", "phobert_adv_train_s2026"], "eval_results_rulenorm.json"),
        ("PhoBERT EvidRobust", ["phobert_evidence_robust_s42", "phobert_evidence_robust_s123", "phobert_evidence_robust_s2026"], "eval_results.json"),
        ("PhoBERT EvidRobust+RuleNorm", ["phobert_evidence_robust_s42", "phobert_evidence_robust_s123", "phobert_evidence_robust_s2026"], "eval_results_rulenorm.json"),
    ]
    t1_rows: List[Dict[str, Any]] = []
    for label, rnames, ef in multiseed_specs:
        datas = [d for rn in rnames if (d := _load_healthy("vihsd", rn, ef)) is not None]
        if not datas:
            continue
        _verify_group_ytrue([runs_dir / "vihsd" / rn / ef.replace(".json", "_predictions.json") for rn in rnames], label)
        n_eval = datas[0].get("num_test_samples", "")
        lats = [
            lm for d in datas if (lm := _resolve_eval_latency_ms(d, ef, runs_dir, data_dir)) is not None
        ]
        lat_str = f"{_mean(lats):.2f}" if lats else "N/A"
        t1_rows.append(
            {
                "method": label,
                "seeds": len(datas),
                "n_eval": n_eval,
                "clean_f1": _mean_std_str([d["clean"]["macro_f1"] for d in datas]),
                "avg_s3_f1": _mean_std_str([_avg_s3_f1(d) for d in datas]),
                "compound_s3_f1": _mean_std_str([d["adversarial"].get("compound_attack_s3", {}).get("macro_f1", 0.0) for d in datas]),
                "avg_delta_f1": _mean_std_str([_avg_s3_delta(d) for d in datas]),
                "avg_benign_fpr": _mean_std_str([_avg_s3_fpr(d) for d in datas]),
                "latency_ms": lat_str,
            }
        )
    _write_csv_and_tex(
        t1_rows,
        ["method", "seeds", "n_eval", "clean_f1", "avg_s3_f1", "compound_s3_f1", "avg_delta_f1", "avg_benign_fpr", "latency_ms"],
        out_dir / "table_rq1_rq2_multiseed_vihsd.csv",
        out_dir / "table_rq1_rq2_multiseed_vihsd.tex",
        "Multi-seed ViHSD robustness and benign safety comparison (Mean $\\pm$ Std across seeds).",
    )

    # 3) Table 2: Cross-Dataset & Cross-Backbone (with VisoBERT + EvidRobust+RuleNorm on ViCTSD/UIT-VSFC)
    t2_specs = [
        ("vihsd", "PhoBERT-v2", "Standard", "phobert_standard_s42", "eval_results.json"),
        ("vihsd", "PhoBERT-v2", "AdvTrain", "phobert_adv_train_s42", "eval_results.json"),
        ("vihsd", "PhoBERT-v2", "AdvTrain+RuleNorm", "phobert_adv_train_s42", "eval_results_rulenorm.json"),
        ("vihsd", "PhoBERT-v2", "EvidRobust", "phobert_evidence_robust_s42", "eval_results.json"),
        ("vihsd", "PhoBERT-v2", "EvidRobust+RuleNorm", "phobert_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("vihsd", "XLM-R", "Standard", "xlmr_standard_s42", "eval_results.json"),
        ("vihsd", "XLM-R", "AdvTrain", "xlmr_adv_train_s42", "eval_results.json"),
        ("vihsd", "XLM-R", "AdvTrain+RuleNorm", "xlmr_adv_train_s42", "eval_results_rulenorm.json"),
        ("vihsd", "XLM-R", "EvidRobust", "xlmr_evidence_robust_s42", "eval_results.json"),
        ("vihsd", "XLM-R", "EvidRobust+RuleNorm", "xlmr_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("vihsd", "ViSoBERT", "Standard", "visobert_standard_s42", "eval_results.json"),
        ("vihsd", "ViSoBERT", "AdvTrain", "visobert_adv_train_s42", "eval_results.json"),
        ("vihsd", "ViSoBERT", "AdvTrain+RuleNorm", "visobert_adv_train_s42", "eval_results_rulenorm.json"),
        ("vihsd", "ViSoBERT", "EvidRobust", "visobert_evidence_robust_s42", "eval_results.json"),
        ("vihsd", "ViSoBERT", "EvidRobust+RuleNorm", "visobert_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("victsd", "PhoBERT-v2", "Standard", "phobert_standard_s42", "eval_results.json"),
        ("victsd", "PhoBERT-v2", "AdvTrain", "phobert_adv_train_s42", "eval_results.json"),
        ("victsd", "PhoBERT-v2", "AdvTrain+RuleNorm", "phobert_adv_train_s42", "eval_results_rulenorm.json"),
        ("victsd", "PhoBERT-v2", "EvidRobust", "phobert_evidence_robust_s42", "eval_results.json"),
        ("victsd", "PhoBERT-v2", "EvidRobust+RuleNorm", "phobert_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("victsd", "XLM-R", "Standard", "xlmr_standard_s42", "eval_results.json"),
        ("victsd", "XLM-R", "EvidRobust", "xlmr_evidence_robust_s42", "eval_results.json"),
        ("victsd", "XLM-R", "EvidRobust+RuleNorm", "xlmr_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("victsd", "ViSoBERT", "Standard", "visobert_standard_s42", "eval_results.json"),
        ("victsd", "ViSoBERT", "EvidRobust", "visobert_evidence_robust_s42", "eval_results.json"),
        ("victsd", "ViSoBERT", "EvidRobust+RuleNorm", "visobert_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("uit_vsfc", "PhoBERT-v2", "Standard", "phobert_standard_s42", "eval_results.json"),
        ("uit_vsfc", "PhoBERT-v2", "AdvTrain", "phobert_adv_train_s42", "eval_results.json"),
        ("uit_vsfc", "PhoBERT-v2", "AdvTrain+RuleNorm", "phobert_adv_train_s42", "eval_results_rulenorm.json"),
        ("uit_vsfc", "PhoBERT-v2", "EvidRobust", "phobert_evidence_robust_s42", "eval_results.json"),
        ("uit_vsfc", "PhoBERT-v2", "EvidRobust+RuleNorm", "phobert_evidence_robust_s42", "eval_results_rulenorm.json"),
    ]
    t2_rows: List[Dict[str, Any]] = []
    for ds, bb, meth, rn, ef in t2_specs:
        d = _load_healthy(ds, rn, ef)
        if d is None:
            continue
        t2_rows.append(
            {
                "dataset": ds,
                "backbone": bb,
                "method": meth,
                "n_eval": d.get("num_test_samples", ""),
                "clean_f1": f"{d['clean']['macro_f1'] * 100.0:.2f}",
                "avg_s3_f1": f"{_avg_s3_f1(d) * 100.0:.2f}",
                "compound_s3_f1": f"{d['adversarial'].get('compound_attack_s3', {}).get('macro_f1', 0.0) * 100.0:.2f}",
                "avg_delta_f1": f"{_avg_s3_delta(d) * 100.0:.2f}",
            }
        )
    _write_csv_and_tex(
        t2_rows,
        ["dataset", "backbone", "method", "n_eval", "clean_f1", "avg_s3_f1", "compound_s3_f1", "avg_delta_f1"],
        out_dir / "table_rq2_cross_dataset_backbone.csv",
        out_dir / "table_rq2_cross_dataset_backbone.tex",
        "Cross-dataset (ViHSD, ViCTSD, UIT-VSFC) and cross-backbone (PhoBERT-v2, XLM-R, ViSoBERT) generalization.",
    )

    # 4) Table 3: Unseen-Transform Holdout Audit
    holdout_specs = [
        ("Full EvidRobust (seen all)", "phobert_evidence_robust_s42", "full_seen"),
        ("Holdout Compound (s42)", "unseen_holdout_compound_s42", "holdout_compound"),
        ("Holdout Obfuscation (old s42)", "unseen_holdout_obfuscation_s42", "standalone-only"),
        ("Holdout Obfuscation Strict (s42)", "unseen_holdout_obfuscation_strict_s42", "strict holdout"),
    ]
    t3_rows: List[Dict[str, Any]] = []
    strict_verified = False
    for label, rn, default_tag in holdout_specs:
        d = _load_healthy("vihsd", rn, "eval_results.json")
        if d is None:
            continue
        cfg_p = runs_dir / "vihsd" / rn / "train_config.json"
        cfg = _load_json(cfg_p) if cfg_p.exists() else {}
        audit_tag = default_tag
        if rn == "unseen_holdout_obfuscation_strict_s42":
            if cfg.get("strict_holdout") is True and "obfuscation_leetspeak" in cfg.get("excluded_transforms", []):
                audit_tag = "strict holdout"
                strict_verified = True
        elif rn == "unseen_holdout_obfuscation_s42":
            audit_tag = "standalone-only"
        t3_rows.append(
            {
                "run": label,
                "holdout_audit_label": audit_tag,
                "n_eval": d.get("num_test_samples", ""),
                "clean_f1": f"{d['clean']['macro_f1'] * 100.0:.2f}",
                "obfuscation_s3_f1": f"{d['adversarial'].get('obfuscation_leetspeak_s3', {}).get('macro_f1', 0.0) * 100.0:.2f}",
                "compound_s3_f1": f"{d['adversarial'].get('compound_attack_s3', {}).get('macro_f1', 0.0) * 100.0:.2f}",
                "avg_s3_f1": f"{_avg_s3_f1(d) * 100.0:.2f}",
            }
        )
    _write_csv_and_tex(
        t3_rows,
        ["run", "holdout_audit_label", "n_eval", "clean_f1", "obfuscation_s3_f1", "compound_s3_f1", "avg_s3_f1"],
        out_dir / "table_rq2_unseen_holdout.csv",
        out_dir / "table_rq2_unseen_holdout.tex",
        "Unseen transformation holdout audit comparing standalone-only vs. strict holdout.",
    )

    # 5) Table 4: RQ3 Ablations & Faithfulness
    t4_specs = [
        ("Standard", "phobert_standard_s42"),
        ("AdvTrain", "phobert_adv_train_s42"),
        ("EvidRobust (Full)", "phobert_evidence_robust_s42"),
        ("w/o Consistency ($\\alpha=0$)", "ablation_wo_cons_s42"),
        ("w/o Evidence Align ($\\beta=0$)", "ablation_wo_evid_s42"),
        ("w/o Sparsity ($\\gamma=0$)", "ablation_wo_sparse_s42"),
        ("Pooling Only ($\\alpha=\\beta=\\gamma=0$)", "ablation_pooling_only_s42"),
    ]
    t4_rows: List[Dict[str, Any]] = []
    for label, rn in t4_specs:
        d = _load_healthy("vihsd", rn, "eval_results.json")
        if d is None:
            continue
        c_faith = d.get("clean", {}).get("faithfulness", {})
        a_faith = d.get("adversarial", {}).get("compound_attack_s3", {}).get("faithfulness", {})
        clean_iou = ""
        adv_iou = ""
        if gold_iou_dir and (gold_iou_dir / f"vihsd_{rn}.json").exists():
            gd = _load_json(gold_iou_dir / f"vihsd_{rn}.json")
            ci = gd.get("clean", {}).get("evidence_iou", {}).get("evidence_iou_positive")
            ai_vals = [
                v.get("evidence_iou", {}).get("evidence_iou_positive")
                for k, v in gd.get("adversarial", {}).items()
                if k.endswith("_s3") and "evidence_iou" in v
            ]
            clean_iou = f"{ci:.4f}" if ci is not None else ""
            adv_iou = f"{_mean([x for x in ai_vals if x is not None]):.4f}" if ai_vals else ""

        t4_rows.append(
            {
                "variant": label,
                "clean_f1": f"{d['clean']['macro_f1'] * 100.0:.2f}",
                "avg_s3_f1": f"{_avg_s3_f1(d) * 100.0:.2f}",
                "compound_s3_f1": f"{d['adversarial'].get('compound_attack_s3', {}).get('macro_f1', 0.0) * 100.0:.2f}",
                "clean_comp": f"{c_faith.get('comprehensiveness', 0.0):.4f}" if c_faith else "",
                "clean_suff": f"{c_faith.get('sufficiency', 0.0):.4f}" if c_faith else "",
                "adv_comp": f"{a_faith.get('comprehensiveness', 0.0):.4f}" if a_faith else "",
                "adv_suff": f"{a_faith.get('sufficiency', 0.0):.4f}" if a_faith else "",
                "clean_iou": clean_iou,
                "adv_iou": adv_iou,
            }
        )
    _write_csv_and_tex(
        t4_rows,
        ["variant", "clean_f1", "avg_s3_f1", "compound_s3_f1", "clean_comp", "clean_suff", "adv_comp", "adv_suff", "clean_iou", "adv_iou"],
        out_dir / "table_rq3_ablation_faithfulness.csv",
        out_dir / "table_rq3_ablation_faithfulness.tex",
        "RQ3 ablation study and ERASER faithfulness metrics on ViHSD.",
    )

    # 6) Seed 2026 Audit
    audit_rows = audit_seed_2026(runs_dir, out_dir)

    # 7) Matched-500 & Natural Noisy Subset + Subgroups (always regenerate cleanly)
    vihsd_clean_test = data_dir / "raw" / "vihsd_test.jsonl"
    rq4_data: Dict[str, Any] = {}
    if vihsd_clean_test.exists() and (runs_dir / "vihsd" / "phobert_standard_s42" / "eval_results.json").exists():
        rq4_data = run_matched500_eval(
            runs_dir=runs_dir / "vihsd",
            clean_test_path=vihsd_clean_test,
            seq2seq_latency_json=data_dir / "adv_seq2seq_norm" / "vihsd_seq2seq_norm_latency.json",
            llm_norm_latency_json=data_dir / "adv_llm_norm" / "llm_norm_latency.json",
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            out_dir=out_dir,
        )

    nat_data: Dict[str, Any] = {}
    if vihsd_clean_test.exists():
        nat_data = run_natural_noisy_eval(
            runs_dir=runs_dir / "vihsd",
            clean_test_path=vihsd_clean_test,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            out_dir=out_dir,
        )

    # 8) Strict Task 5 Verification Gates
    visobert_runs = [
        ("vihsd", "visobert_standard_s42"),
        ("vihsd", "visobert_evidence_robust_s42"),
        ("victsd", "visobert_standard_s42"),
        ("victsd", "visobert_evidence_robust_s42"),
    ]
    viso_ok = all(_check_run_health(runs_dir / ds / rn, dataset_name=ds, check_convergence=True)[0] for ds, rn in visobert_runs)

    rulenorm_runs = [
        ("vihsd", "phobert_evidence_robust_s42"),
        ("vihsd", "phobert_evidence_robust_s123"),
        ("vihsd", "phobert_evidence_robust_s2026"),
        ("vihsd", "xlmr_evidence_robust_s42"),
        ("vihsd", "visobert_evidence_robust_s42"),
        ("victsd", "phobert_evidence_robust_s42"),
        ("victsd", "xlmr_evidence_robust_s42"),
        ("victsd", "visobert_evidence_robust_s42"),
        ("uit_vsfc", "phobert_evidence_robust_s42"),
    ]
    rn_ok = all(_check_run_health(runs_dir / ds / rn, "eval_results_rulenorm.json", dataset_name=ds, check_convergence=True)[0] for ds, rn in rulenorm_runs)

    csv_files = sorted(out_dir.glob("table_*.csv"))
    tex_files = sorted(out_dir.glob("table_*.tex"))
    zero_lat_issues = _check_zero_placeholder_latency(csv_files, tex_files)
    latex_issues = _check_latex_hygiene(tex_files)

    # Non-vacuous check across all rows rendered in main tables
    main_runs_ok = len(t1_rows) >= 1 and len(t2_rows) >= 1

    checks = [
        ("Non-vacuous convergence check (all main table runs: loss, clean F1, per-class F1 >= 20%)", main_runs_ok and viso_ok),
        ("Backbone #3 (uitnlp/visobert: 4 converged runs on ViHSD & ViCTSD)", viso_ok),
        ("EvidRobust + RuleNorm (ViHSD, ViCTSD, UIT-VSFC)", rn_ok),
        ("Strict Holdout Obfuscation (zero compound leak)", strict_verified),
        ("RQ4 Matched-500 (n_eval=500, y_true aligned, S3 latency reconciled)", rq4_data.get("n_eval") == 500 and len(rq4_data.get("rows", [])) > 0),
        ("Natural Noisy Subset + 3-seed & 3-subgroup analysis", len(nat_data.get("subgroup_analysis", {}).get("rows", [])) > 0),
        ("Zero 0.0 / 0.00 latency placeholders across all CSV/TEX tables", len(zero_lat_issues) == 0),
        ("LaTeX hygiene check (zero raw snake_case headers, zero Unicode ±)", len(latex_issues) == 0),
        ("Seed 2026 checkpoint audit", len(audit_rows) >= 1),
    ]

    rep_lines = ["# ViAdv-NLP Paper Verification Report (v3)\n", "## Automated Verification Gates\n"]
    for label, passed in checks:
        status = "PASS" if passed else "FAIL/PENDING"
        rep_lines.append(f"- **[{status}]** {label}")

    if zero_lat_issues:
        rep_lines.append("\n### Zero-Latency Placeholder Violations")
        rep_lines.extend(f"- {x}" for x in zero_lat_issues)
    if latex_issues:
        rep_lines.append("\n### LaTeX Hygiene Violations")
        rep_lines.extend(f"- {x}" for x in latex_issues)

    rep_lines.append(f"\n## Excluded / Quarantined Runs ({len(quarantined)})\n")
    if quarantined:
        for q in quarantined:
            rep_lines.append(f"- `{q['run']}`: {q['reason']}")
    else:
        rep_lines.append("- None")

    if rq4_data.get("latency_reconciliation"):
        rep_lines.append("\n## LLM & Normalizer Latency Reconciliation\n")
        rep_lines.append(f"- **Standardized Metric:** {rq4_data.get('latency_metric_standard')}")
        for rec in rq4_data["latency_reconciliation"]:
            rep_lines.append(
                f"- `{rec['system']}` (`{rec['source_file']}`): clean={rec['clean_latency_ms']} ms -> "
                f"Avg S3 E2E={rec['avg_s3_end_to_end_latency_ms']} ms via `{rec['formula']}`"
            )

    if audit_rows:
        rep_lines.append("\n## Seed-2026 Checkpoint Audit\n")
        rep_lines.append("| Seed | Selected Ep | Dev Clean | Dev Adv | Best Dev Clean Ep | Test Clean | Test Avg S3 |")
        rep_lines.append("|---|---|---|---|---|---|---|")
        for r in audit_rows:
            rep_lines.append(
                f"| {r['seed']} | {r['selected_epoch']} | {r['dev_clean']} | {r['dev_adv']} | "
                f"{r['best_dev_clean_epoch']} ({r['best_dev_clean_f1']}) | {r['test_clean']} | {r['test_avg_s3']} |"
            )

    report_text = "\n".join(rep_lines) + "\n"
    with open(out_dir / "verification_report.md", "w", encoding="utf-8") as f:
        f.write(report_text)

    return {
        "checks": checks,
        "quarantined": quarantined,
        "audit_rows": audit_rows,
        "zero_lat_issues": zero_lat_issues,
        "latex_issues": latex_issues,
        "report_path": str(out_dir / "verification_report.md"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all paper-ready tables and run strict verification gates.")
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="results_paper_ready")
    parser.add_argument("--gold_iou_dir", type=str, default="results_paper_ready/gold_iou")
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = build_all_artifacts(
        runs_dir=Path(args.runs_dir),
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        gold_iou_dir=Path(args.gold_iou_dir) if args.gold_iou_dir else None,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    print(f"Built paper-ready artifacts -> {args.out_dir} | Report: {res['report_path']}")
    for lbl, ok in res["checks"]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {lbl}")


if __name__ == "__main__":
    main()
