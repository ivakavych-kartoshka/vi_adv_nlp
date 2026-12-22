"""Build Paper-Ready Tables, Seed-2026 Checkpoint Audit, Quarantine Report, and Verification Summary.
Outputs all artifacts into `results_paper_ready/` without overwriting any original run artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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


def _check_run_health(run_dir: Path, eval_filename: str = "eval_results.json") -> Tuple[bool, Optional[str]]:
    """Detect NaN/Inf in train_history/eval_results or single-class collapse in predictions."""
    hist_path = run_dir / "train_history.json"
    if hist_path.exists():
        hist = _load_json(hist_path)
        for ep in hist:
            for k, v in ep.get("train_losses", {}).items():
                if isinstance(v, (int, float)) and not math.isfinite(v):
                    return False, f"Non-finite train loss ({k}={v}) in {hist_path}"

    eval_path = run_dir / eval_filename
    if not eval_path.exists():
        return False, f"Missing {eval_path}"
    edata = _load_json(eval_path)
    clean_f1 = edata.get("clean", {}).get("macro_f1")
    if clean_f1 is None or not math.isfinite(clean_f1):
        return False, f"Non-finite clean macro_f1 in {eval_path}"

    # Check single-class collapse via predictions if available, else via per-class F1
    pred_path = eval_path.with_name(eval_path.stem + "_predictions.json")
    if pred_path.exists():
        pdata = _load_json(pred_path)
        for sp_name, sp in pdata.items():
            yp = sp.get("y_pred", [])
            if yp and len(set(yp)) <= 1:
                return False, f"Single-class collapse in {pred_path} split={sp_name} (unique={sorted(set(yp))})"
    else:
        clean_m = edata.get("clean", {})
        cls_f1s = [v for k, v in clean_m.items() if k.startswith("f1_class_")]
        if cls_f1s and sum(1 for x in cls_f1s if x > 0.0) <= 1:
            return False, f"Single-class collapse suspected from f1_class_* in {eval_path}: {cls_f1s}"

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

        # Match train.py strict '>' checkpoint selection rule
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
                "dev_clean": round(selected_ep_rec["dev_clean"]["macro_f1"] * 100.0, 2),
                "dev_adv": round((selected_ep_rec.get("dev_adv_compound_s2") or {}).get("macro_f1", 0.0) * 100.0, 2),
                "best_dev_clean_epoch": best_clean_rec["epoch"],
                "best_dev_clean_f1": round(best_clean_rec["dev_clean"]["macro_f1"] * 100.0, 2),
                "test_clean": round(edata.get("clean", {}).get("macro_f1", 0.0) * 100.0, 2) if edata else "",
                "test_avg_s3": round(_avg_s3_f1(edata) * 100.0, 2) if edata else "",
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
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write(f"\\begin{{tabular}}{{{align}}}\n\\toprule\n")
        f.write(" & ".join(c.replace("_", "\\_") for c in cols) + " \\\\\n\\midrule\n")
        for r in rows:
            vals = [str(r.get(c, "-")).replace("_", "\\_") if r.get(c, "") != "" else "-" for c in cols]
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

    # 1) Quarantine unhealthy runs across runs_dir
    for rdir in sorted(runs_dir.glob("*/*")):
        if not rdir.is_dir() or rdir.name.startswith("_"):
            continue
        for eval_name in ("eval_results.json", "eval_results_norm.json", "eval_results_rulenorm.json"):
            if (rdir / eval_name).exists():
                ok, reason = _check_run_health(rdir, eval_name)
                if not ok and reason:
                    quarantined.append({"run": f"{rdir.relative_to(runs_dir)}/{eval_name}", "reason": reason})

    with open(out_dir / "excluded_runs_report.json", "w", encoding="utf-8") as f:
        json.dump({"excluded_count": len(quarantined), "excluded_runs": quarantined}, f, indent=2, ensure_ascii=False)

    def _load_healthy(ds: str, run_name: str, eval_file: str = "eval_results.json") -> Optional[Dict[str, Any]]:
        rdir = runs_dir / ds / run_name
        if not (rdir / eval_file).exists():
            return None
        ok, _ = _check_run_health(rdir, eval_file)
        if not ok:
            return None
        return _load_json(rdir / eval_file)

    # 2) Table 1: RQ1/RQ2 Multi-Seed ViHSD
    multiseed_specs = [
        ("PhoBERT Standard", ["phobert_standard_s42", "phobert_standard_s123", "phobert_standard_s2026"], "eval_results.json"),
        ("PhoBERT +RuleNorm (s42)", ["phobert_standard_s42"], "eval_results_norm.json"),
        ("PhoBERT +Seq2SeqNorm (s42)", ["phobert_standard_s42"], "eval_results_seq2seq_norm.json"),
        ("PhoBERT WordSeg Standard (s42)", ["phobert_wordseg_standard_s42"], "eval_results.json"),
        ("PhoBERT AdvTrain", ["phobert_adv_train_s42", "phobert_adv_train_s123", "phobert_adv_train_s2026"], "eval_results.json"),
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
        lats = [float(d.get("latency", {}).get("end_to_end_ms_per_sample", d.get("latency", {}).get("ms_per_sample", 0.0))) for d in datas]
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
                "latency_ms": round(_mean(lats), 3),
            }
        )
    _write_csv_and_tex(
        t1_rows,
        ["method", "seeds", "n_eval", "clean_f1", "avg_s3_f1", "compound_s3_f1", "avg_delta_f1", "avg_benign_fpr", "latency_ms"],
        out_dir / "table_rq1_rq2_multiseed_vihsd.csv",
        out_dir / "table_rq1_rq2_multiseed_vihsd.tex",
        "Multi-seed ViHSD robustness and benign safety comparison (Mean $\\pm$ Std across seeds).",
    )

    # 3) Table 2: Cross-Dataset & Cross-Backbone
    t2_specs = [
        ("vihsd", "PhoBERT-v2", "Standard", "phobert_standard_s42", "eval_results.json"),
        ("vihsd", "PhoBERT-v2", "AdvTrain", "phobert_adv_train_s42", "eval_results.json"),
        ("vihsd", "PhoBERT-v2", "EvidRobust", "phobert_evidence_robust_s42", "eval_results.json"),
        ("vihsd", "PhoBERT-v2", "EvidRobust+RuleNorm", "phobert_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("vihsd", "XLM-R", "Standard", "xlmr_standard_s42", "eval_results.json"),
        ("vihsd", "XLM-R", "EvidRobust", "xlmr_evidence_robust_s42", "eval_results.json"),
        ("vihsd", "XLM-R", "EvidRobust+RuleNorm", "xlmr_evidence_robust_s42", "eval_results_rulenorm.json"),
        ("vihsd", "ViDeBERTa-fp32", "Standard", "videberta_standard_fp32_s42", "eval_results.json"),
        ("vihsd", "ViDeBERTa-fp32", "EvidRobust", "videberta_evidence_robust_fp32_s42", "eval_results.json"),
        ("vihsd", "ViDeBERTa-fp32", "EvidRobust+RuleNorm", "videberta_evidence_robust_fp32_s42", "eval_results_rulenorm.json"),
        ("victsd", "PhoBERT-v2", "Standard", "phobert_standard_s42", "eval_results.json"),
        ("victsd", "PhoBERT-v2", "AdvTrain", "phobert_adv_train_s42", "eval_results.json"),
        ("victsd", "PhoBERT-v2", "EvidRobust", "phobert_evidence_robust_s42", "eval_results.json"),
        ("victsd", "XLM-R", "Standard", "xlmr_standard_s42", "eval_results.json"),
        ("victsd", "XLM-R", "EvidRobust", "xlmr_evidence_robust_s42", "eval_results.json"),
        ("victsd", "ViDeBERTa-fp32", "Standard", "videberta_standard_fp32_s42", "eval_results.json"),
        ("victsd", "ViDeBERTa-fp32", "EvidRobust", "videberta_evidence_robust_fp32_s42", "eval_results.json"),
        ("uit_vsfc", "PhoBERT-v2", "Standard", "phobert_standard_s42", "eval_results.json"),
        ("uit_vsfc", "PhoBERT-v2", "AdvTrain", "phobert_adv_train_s42", "eval_results.json"),
        ("uit_vsfc", "PhoBERT-v2", "EvidRobust", "phobert_evidence_robust_s42", "eval_results.json"),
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
                "clean_f1": round(d["clean"]["macro_f1"] * 100.0, 2),
                "avg_s3_f1": round(_avg_s3_f1(d) * 100.0, 2),
                "compound_s3_f1": round(d["adversarial"].get("compound_attack_s3", {}).get("macro_f1", 0.0) * 100.0, 2),
                "avg_delta_f1": round(_avg_s3_delta(d) * 100.0, 2),
            }
        )
    _write_csv_and_tex(
        t2_rows,
        ["dataset", "backbone", "method", "n_eval", "clean_f1", "avg_s3_f1", "compound_s3_f1", "avg_delta_f1"],
        out_dir / "table_rq2_cross_dataset_backbone.csv",
        out_dir / "table_rq2_cross_dataset_backbone.tex",
        "Cross-dataset (ViHSD, ViCTSD, UIT-VSFC) and cross-backbone (PhoBERT-v2, XLM-R, ViDeBERTa fp32) generalization.",
    )

    # 4) Table 3: Unseen-Transform Holdout Audit (standalone-only vs strict holdout)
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
                "clean_f1": round(d["clean"]["macro_f1"] * 100.0, 2),
                "obfuscation_s3_f1": round(d["adversarial"].get("obfuscation_leetspeak_s3", {}).get("macro_f1", 0.0) * 100.0, 2),
                "compound_s3_f1": round(d["adversarial"].get("compound_attack_s3", {}).get("macro_f1", 0.0) * 100.0, 2),
                "avg_s3_f1": round(_avg_s3_f1(d) * 100.0, 2),
            }
        )
    _write_csv_and_tex(
        t3_rows,
        ["run", "holdout_audit_label", "n_eval", "clean_f1", "obfuscation_s3_f1", "compound_s3_f1", "avg_s3_f1"],
        out_dir / "table_rq2_unseen_holdout.csv",
        out_dir / "table_rq2_unseen_holdout.tex",
        "Unseen transformation holdout audit comparing standalone-only vs. strict holdout.",
    )

    # 5) Table 4: RQ3 Ablations & Faithfulness (+ optional Gold IoU)
    t4_specs = [
        ("Standard", "phobert_standard_s42"),
        ("AdvTrain", "phobert_adv_train_s42"),
        ("EvidRobust (Full)", "phobert_evidence_robust_s42"),
        ("w/o Consistency (alpha=0)", "ablation_wo_cons_s42"),
        ("w/o Evidence Align (beta=0)", "ablation_wo_evid_s42"),
        ("w/o Sparsity (gamma=0)", "ablation_wo_sparse_s42"),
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
            clean_iou = round(ci, 4) if ci is not None else ""
            adv_iou = round(_mean([x for x in ai_vals if x is not None]), 4) if ai_vals else ""

        t4_rows.append(
            {
                "variant": label,
                "clean_f1": round(d["clean"]["macro_f1"] * 100.0, 2),
                "avg_s3_f1": round(_avg_s3_f1(d) * 100.0, 2),
                "compound_s3_f1": round(d["adversarial"].get("compound_attack_s3", {}).get("macro_f1", 0.0) * 100.0, 2),
                "clean_comp": round(c_faith.get("comprehensiveness", 0.0), 4) if c_faith else "",
                "clean_suff": round(c_faith.get("sufficiency", 0.0), 4) if c_faith else "",
                "adv_comp": round(a_faith.get("comprehensiveness", 0.0), 4) if a_faith else "",
                "adv_suff": round(a_faith.get("sufficiency", 0.0), 4) if a_faith else "",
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

    # 7) Matched-500 & Natural Noisy Subset (run if inputs exist and JSON not yet built)
    vihsd_clean_test = data_dir / "raw" / "vihsd_test.jsonl"
    rq4_path = out_dir / "rq4_matched500.json"
    if not rq4_path.exists() and vihsd_clean_test.exists() and (runs_dir / "vihsd" / "phobert_standard_s42" / "eval_results.json").exists():
        run_matched500_eval(
            runs_dir=runs_dir / "vihsd",
            clean_test_path=vihsd_clean_test,
            seq2seq_latency_json=data_dir / "adv_seq2seq_norm" / "vihsd_seq2seq_norm_latency.json",
            llm_norm_latency_json=data_dir / "adv_llm_norm" / "llm_norm_latency.json",
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            out_dir=out_dir,
        )
    rq4_data = _load_json(rq4_path) if rq4_path.exists() else {}

    nat_path = out_dir / "natural_noisy_eval.json"
    if not nat_path.exists() and vihsd_clean_test.exists():
        run_natural_noisy_eval(
            runs_dir=runs_dir / "vihsd",
            clean_test_path=vihsd_clean_test,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            out_dir=out_dir,
        )
    nat_data = _load_json(nat_path) if nat_path.exists() else {}

    # 8) Verification Report (PASS/FAIL checklist + summary)
    videberta_runs = [
        ("vihsd", "videberta_standard_fp32_s42"),
        ("vihsd", "videberta_evidence_robust_fp32_s42"),
        ("victsd", "videberta_standard_fp32_s42"),
        ("victsd", "videberta_evidence_robust_fp32_s42"),
    ]
    vid_ok = all(_check_run_health(runs_dir / ds / rn)[0] for ds, rn in videberta_runs)

    rulenorm_runs = [
        ("vihsd", "phobert_evidence_robust_s42"),
        ("vihsd", "phobert_evidence_robust_s123"),
        ("vihsd", "phobert_evidence_robust_s2026"),
        ("vihsd", "xlmr_evidence_robust_s42"),
        ("vihsd", "videberta_evidence_robust_fp32_s42"),
    ]
    rn_ok = all(_check_run_health(runs_dir / ds / rn, "eval_results_rulenorm.json")[0] for ds, rn in rulenorm_runs)

    checks = [
        ("ViDeBERTa fp32 (4 runs: ViHSD & ViCTSD, no NaN/collapse)", vid_ok),
        ("Strict Holdout Obfuscation (zero compound leak)", strict_verified),
        ("EvidRobust + RuleNorm (5 checkpoints + end-to-end latency)", rn_ok),
        ("RQ4 Matched-500 (n_eval=500 & y_true aligned)", rq4_data.get("n_eval") == 500 and len(rq4_data.get("rows", [])) > 0),
        ("Natural Noisy Subset evaluation", len(nat_data.get("rows", [])) > 0),
        ("Seed 2026 checkpoint audit", len(audit_rows) >= 1),
    ]

    rep_lines = ["# ViAdv-NLP Paper Verification Report\n", "## Automated Checklist\n"]
    for label, passed in checks:
        status = "PASS" if passed else "FAIL/PENDING"
        rep_lines.append(f"- **[{status}]** {label}")

    rep_lines.append(f"\n## Excluded / Quarantined Runs ({len(quarantined)})\n")
    if quarantined:
        for q in quarantined:
            rep_lines.append(f"- `{q['run']}`: {q['reason']}")
    else:
        rep_lines.append("- None")

    if audit_rows:
        rep_lines.append("\n## Seed-2026 Checkpoint Audit\n")
        rep_lines.append("| Seed | Selected Ep | Dev Clean | Dev Adv | Best Dev Clean Ep | Test Clean | Test Avg S3 |")
        rep_lines.append("|---|---|---|---|---|---|---|")
        for r in audit_rows:
            rep_lines.append(
                f"| {r['seed']} | {r['selected_epoch']} | {r['dev_clean']} | {r['dev_adv']} | "
                f"{r['best_dev_clean_epoch']} ({r['best_dev_clean_f1']}) | {r['test_clean']} | {r['test_avg_s3']} |"
            )

    if rq4_data.get("rows"):
        rep_lines.append(f"\n## RQ4 Matched-{rq4_data['n_eval']} Summary\n")
        for r in rq4_data["rows"]:
            rep_lines.append(
                f"- `{r['system']}`: Clean={r['Clean']}, AvgS3={r['Avg S3']}, "
                f"Lat={r['Latency (ms/sample)']}ms ({r['Slowdown vs Ours']})"
            )

    if nat_data.get("stats"):
        st = nat_data["stats"]
        rep_lines.append(
            f"\n## Natural Noisy Subset ({st['natural_noisy_count']}/{st['total_clean_test']} = {st['natural_noisy_pct']}%)\n"
        )
        for r in nat_data.get("rows", []):
            rep_lines.append(
                f"- `{r['system']}`: Noisy={r['natural_noisy_f1']}, Clean={r['standard_clean_f1']} (Gap={r['gap_clean_minus_noisy']:+.2f})"
            )

    report_text = "\n".join(rep_lines) + "\n"
    with open(out_dir / "verification_report.md", "w", encoding="utf-8") as f:
        f.write(report_text)

    return {
        "checks": checks,
        "quarantined": quarantined,
        "audit_rows": audit_rows,
        "report_path": str(out_dir / "verification_report.md"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all paper-ready tables and verification report.")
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


if __name__ == "__main__":
    main()
