"""Deterministic Natural Noisy Subset Evaluation & 3-Subgroup Analysis on Clean ViHSD Test Split.
Filters naturally occurring noisy Vietnamese social-media comments (without synthetic noise):
  1) no_diacritics          : Vietnamese sentences >= 4 alphabetic words with zero diacritics
  2) teencode               : Social-media teencode / abbreviations
  3) obfuscation_elongation : Leetspeak, separator obfuscation, or abnormal character elongation
Computes both single-seed and 3-seed (42, 123, 2026) mean +/- std results plus granular
per-subgroup Macro-F1, per-class F1, Class-2 over-prediction / benign-to-hate FPR, and paired bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.stat_significance import paired_bootstrap_f1
from src.data.dataset import load_jsonl
from src.eval.metrics import compute_classification_metrics

_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)
_ALPHA_WORD_RE = re.compile(r"[A-Za-zÀ-ỹ]+", flags=re.UNICODE)
_ASCII_WORD_RE = re.compile(r"^[a-zA-Z]{2,}$")
_OUTER_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$", flags=re.UNICODE)

NATURAL_TEENCODE_TOKENS = {
    "ko", "k0", "khum", "hk", "hem", "hok", "đc", "dc", "dk", "đk",
    "bít", "bik", "zì", "ngta", "zậy", "wa", "wá", "qá", "thiệc",
    "nhìu", "nhiu", "mún", "lun", "rùi", "vs", "nhg", "nhma", "cx", "cug",
    "đg", "mk", "bn", "mng", "lm", "fải", "fai", "thik", "thík", "nt",
    "bt", "trg", "sp", "clgt", "vcl", "vl", "vkl", "dm", "đm", "sml",
    "cmnr", "gato", "cmt", "tks", "oke", "okie", "ngừi", "chiện",
    "xèng", "hàg", "khùg", "chjt", "ch3t", "ng00", "r4c", "m4y", "t4o",
}

_OBFUS_SEP_RE = re.compile(r"(?<!\w)[A-Za-zÀ-ỹ](?:[\.\_\-\*\/][A-Za-zÀ-ỹ]){1,}(?!\w)", flags=re.UNICODE)
_STAR_MASK_RE = re.compile(r"\b[A-Za-zÀ-ỹ]+\*[A-Za-zÀ-ỹ*]+\b", flags=re.UNICODE)
_ELONGATED_RE = re.compile(r"([A-Za-zÀ-ỹ])\1{2,}", flags=re.UNICODE)
_MIXED_ALNUM_RE = re.compile(r"(?:[A-Za-zÀ-ỹ]+[0-9@]+[A-Za-zÀ-ỹ]*|[0-9@]+[A-Za-zÀ-ỹ]+)", flags=re.UNICODE)
_BENIGN_ALNUM_RE = re.compile(
    r"^(?:covid19|mp[34]|v\d+|q\d+|\d+[kmgbt]|24h|[23]d|[2345]g|f[012]|7eleven|iphone\d+|s\d+)$",
    flags=re.IGNORECASE,
)

SUBGROUP_ORDER = ("no_diacritics", "teencode", "obfuscation_elongation")


def detect_natural_noise_categories(text: str) -> List[str]:
    """Return deterministic list of natural noise categories triggered by `text`."""
    cats: List[str] = []

    alpha_words = _ALPHA_WORD_RE.findall(text)
    if len(alpha_words) >= 4 and not _VI_DIACRITIC_RE.search(text):
        if any(_ASCII_WORD_RE.match(w) for w in alpha_words):
            cats.append("no_diacritics")

    toks = []
    for raw in text.lower().split():
        cleaned = _OUTER_PUNCT_RE.sub("", raw)
        if cleaned:
            toks.append(cleaned)
    if any(t in NATURAL_TEENCODE_TOKENS for t in toks):
        cats.append("teencode")

    has_sep = bool(_OBFUS_SEP_RE.search(text) or _STAR_MASK_RE.search(text))
    has_elong = bool(_ELONGATED_RE.search(text))
    has_leet = any(_MIXED_ALNUM_RE.match(t) and not _BENIGN_ALNUM_RE.match(t) for t in toks)
    if has_sep or has_elong or has_leet:
        cats.append("obfuscation_elongation")

    return cats


def filter_natural_noisy_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    noisy_indices: List[int] = []
    clean_indices: List[int] = []
    cat_indices: Dict[str, List[int]] = {k: [] for k in SUBGROUP_ORDER}
    overlap_multi_count = 0
    overlap_excess = 0
    samples: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        cats = detect_natural_noise_categories(rec["text"])
        if cats:
            noisy_indices.append(idx)
            if len(cats) > 1:
                overlap_multi_count += 1
                overlap_excess += len(cats) - 1
            for c in cats:
                cat_indices[c].append(idx)
            samples.append(
                {
                    "index": idx,
                    "id": rec.get("id", str(idx)),
                    "label": int(rec["label"]),
                    "categories": cats,
                    "text": rec["text"],
                }
            )
        else:
            clean_indices.append(idx)

    total = max(len(records), 1)
    stats = {
        "total_clean_test": len(records),
        "natural_noisy_count": len(noisy_indices),
        "natural_noisy_pct": round(len(noisy_indices) / total * 100.0, 2),
        "standard_clean_count": len(clean_indices),
        "standard_clean_pct": round(len(clean_indices) / total * 100.0, 2),
        "multi_category_overlap_samples": overlap_multi_count,
        "subgroup_sum_minus_overlap_excess": sum(len(v) for v in cat_indices.values()) - overlap_excess,
        "overlap_excess": overlap_excess,
        "categories": {
            k: {"count": len(cat_indices[k]), "pct_of_total": round(len(cat_indices[k]) / total * 100.0, 2)}
            for k in SUBGROUP_ORDER
        },
    }

    picked: List[Dict[str, Any]] = []
    seen_idx = set()
    for target_cat in SUBGROUP_ORDER:
        for s in samples:
            if target_cat in s["categories"] and s["index"] not in seen_idx:
                picked.append(s)
                seen_idx.add(s["index"])
                if len([p for p in picked if target_cat in p["categories"]]) >= 7:
                    break
    for s in samples:
        if len(picked) >= 20:
            break
        if s["index"] not in seen_idx:
            picked.append(s)
            seen_idx.add(s["index"])

    return {
        "stats": stats,
        "noisy_indices": noisy_indices,
        "clean_indices": clean_indices,
        "cat_indices": cat_indices,
        "samples_20": picked[:20],
    }


def _load_clean_preds(pred_path: Path, y_true_all: List[int]) -> Optional[List[int]]:
    if not pred_path.exists():
        return None
    with open(pred_path, "r", encoding="utf-8") as f:
        pdata = json.load(f)
    if "clean" not in pdata:
        return None
    yt_pred = [int(x) for x in pdata["clean"]["y_true"]]
    yp = [int(x) for x in pdata["clean"]["y_pred"]]
    assert len(yt_pred) == len(y_true_all) and yt_pred == y_true_all, f"y_true mismatch in {pred_path}"
    if len(set(yp)) <= 1:
        return None
    return yp


def _slice_metrics(y_true_all: List[int], y_pred_all: List[int], indices: List[int]) -> Dict[str, Any]:
    yt = [y_true_all[i] for i in indices]
    yp = [y_pred_all[i] for i in indices]
    if not yt:
        return {
            "n": 0, "macro_f1": 0.0, "class_0_f1": 0.0, "class_1_f1": 0.0, "class_2_f1": 0.0,
            "pred_class2_count": 0, "benign_to_hate_fpr": 0.0, "benign_any_fpr": 0.0,
        }
    m = compute_classification_metrics(yt, yp)
    benign_idx = [j for j, y in enumerate(yt) if y == 0]
    nb = len(benign_idx)
    b2h = (sum(1 for j in benign_idx if yp[j] == 2) / nb * 100.0) if nb else 0.0
    bany = (sum(1 for j in benign_idx if yp[j] != 0) / nb * 100.0) if nb else 0.0
    return {
        "n": len(yt),
        "macro_f1": m["macro_f1"] * 100.0,
        "class_0_f1": m.get("f1_class_0", 0.0) * 100.0,
        "class_1_f1": m.get("f1_class_1", 0.0) * 100.0,
        "class_2_f1": m.get("f1_class_2", 0.0) * 100.0,
        "pred_class2_count": sum(1 for p in yp if p == 2),
        "benign_to_hate_fpr": b2h,
        "benign_any_fpr": bany,
    }


def _fmt_ms(vals: List[float]) -> str:
    if not vals:
        return "-"
    m = statistics.mean(vals)
    if len(vals) == 1:
        return f"{m:.2f}"
    return f"{m:.2f} ± {statistics.stdev(vals):.2f}"


def run_natural_noisy_eval(
    runs_dir: Path,
    clean_test_path: Path,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    records = load_jsonl(clean_test_path)
    y_true_all = [int(r["label"]) for r in records]
    filt = filter_natural_noisy_records(records)
    noisy_idx = filt["noisy_indices"]
    clean_idx = filt["clean_indices"]
    cat_idx = filt["cat_indices"]

    yt_noisy = [y_true_all[i] for i in noisy_idx]
    yt_clean = [y_true_all[i] for i in clean_idx]

    # Single-seed specs (main table + cross-backbone)
    model_specs = [
        ("PhoBERT Standard s42", runs_dir / "phobert_standard_s42" / "eval_results_predictions.json"),
        ("PhoBERT +RuleNorm s42", runs_dir / "phobert_standard_s42" / "eval_results_norm_predictions.json"),
        ("PhoBERT AdvTrain s42", runs_dir / "phobert_adv_train_s42" / "eval_results_predictions.json"),
        ("PhoBERT EvidRobust s42", runs_dir / "phobert_evidence_robust_s42" / "eval_results_predictions.json"),
        ("PhoBERT EvidRobust+RuleNorm s42", runs_dir / "phobert_evidence_robust_s42" / "eval_results_rulenorm_predictions.json"),
        ("XLM-R Standard s42", runs_dir / "xlmr_standard_s42" / "eval_results_predictions.json"),
        ("XLM-R EvidRobust s42", runs_dir / "xlmr_evidence_robust_s42" / "eval_results_predictions.json"),
        ("XLM-R EvidRobust+RuleNorm s42", runs_dir / "xlmr_evidence_robust_s42" / "eval_results_rulenorm_predictions.json"),
        ("ViSoBERT Standard s42", runs_dir / "visobert_standard_s42" / "eval_results_predictions.json"),
        ("ViSoBERT EvidRobust s42", runs_dir / "visobert_evidence_robust_s42" / "eval_results_predictions.json"),
        ("ViSoBERT EvidRobust+RuleNorm s42", runs_dir / "visobert_evidence_robust_s42" / "eval_results_rulenorm_predictions.json"),
    ]

    rows: List[Dict[str, Any]] = []
    preds_s42: Dict[str, List[int]] = {}
    for name, pred_path in model_specs:
        yp_all = _load_clean_preds(pred_path, y_true_all)
        if yp_all is None:
            continue
        preds_s42[name] = yp_all
        m_noisy = _slice_metrics(y_true_all, yp_all, noisy_idx)
        m_clean = _slice_metrics(y_true_all, yp_all, clean_idx)
        rows.append(
            {
                "system": name,
                "n_noisy": len(yt_noisy),
                "n_standard_clean": len(yt_clean),
                "natural_noisy_f1": round(m_noisy["macro_f1"], 2),
                "standard_clean_f1": round(m_clean["macro_f1"], 2),
                "gap_clean_minus_noisy": round(m_clean["macro_f1"] - m_noisy["macro_f1"], 2),
            }
        )

    significance: Dict[str, Any] = {}
    for ours in ("PhoBERT EvidRobust s42", "PhoBERT EvidRobust+RuleNorm s42"):
        if ours not in preds_s42:
            continue
        for base in ("PhoBERT Standard s42", "PhoBERT AdvTrain s42"):
            if base not in preds_s42:
                continue
            key = f"{ours}__vs__{base}"
            res_pair: Dict[str, Any] = {}
            if yt_noisy:
                b_n = paired_bootstrap_f1(
                    yt_noisy,
                    [preds_s42[base][i] for i in noisy_idx],
                    [preds_s42[ours][i] for i in noisy_idx],
                    n_resamples=bootstrap_resamples,
                    seed=seed,
                )
                res_pair["natural_noisy"] = {
                    "delta": b_n["diff_b_minus_a"],
                    "p_value": b_n["bootstrap_p"],
                    "ci_95": [b_n["ci95_low"], b_n["ci95_high"]],
                }
            if yt_clean:
                b_c = paired_bootstrap_f1(
                    yt_clean,
                    [preds_s42[base][i] for i in clean_idx],
                    [preds_s42[ours][i] for i in clean_idx],
                    n_resamples=bootstrap_resamples,
                    seed=seed,
                )
                res_pair["standard_clean"] = {
                    "delta": b_c["diff_b_minus_a"],
                    "p_value": b_c["bootstrap_p"],
                    "ci_95": [b_c["ci95_low"], b_c["ci95_high"]],
                }
            significance[key] = res_pair

    # Task 3: 3-seed mean +/- std & 3-subgroup granular analysis
    multiseed_groups = [
        ("PhoBERT Standard", ["phobert_standard_s42", "phobert_standard_s123", "phobert_standard_s2026"], "eval_results_predictions.json"),
        ("PhoBERT AdvTrain", ["phobert_adv_train_s42", "phobert_adv_train_s123", "phobert_adv_train_s2026"], "eval_results_predictions.json"),
        ("PhoBERT EvidRobust", ["phobert_evidence_robust_s42", "phobert_evidence_robust_s123", "phobert_evidence_robust_s2026"], "eval_results_predictions.json"),
        ("PhoBERT EvidRobust+RuleNorm", ["phobert_evidence_robust_s42", "phobert_evidence_robust_s123", "phobert_evidence_robust_s2026"], "eval_results_rulenorm_predictions.json"),
        ("XLM-R Standard (s42)", ["xlmr_standard_s42"], "eval_results_predictions.json"),
        ("XLM-R EvidRobust (s42)", ["xlmr_evidence_robust_s42"], "eval_results_predictions.json"),
        ("XLM-R EvidRobust+RuleNorm (s42)", ["xlmr_evidence_robust_s42"], "eval_results_rulenorm_predictions.json"),
        ("ViSoBERT Standard (s42)", ["visobert_standard_s42"], "eval_results_predictions.json"),
        ("ViSoBERT EvidRobust (s42)", ["visobert_evidence_robust_s42"], "eval_results_predictions.json"),
        ("ViSoBERT EvidRobust+RuleNorm (s42)", ["visobert_evidence_robust_s42"], "eval_results_rulenorm_predictions.json"),
    ]

    subgroup_defs = [
        ("Overall Natural Noisy", noisy_idx),
        ("no_diacritics", cat_idx["no_diacritics"]),
        ("teencode", cat_idx["teencode"]),
        ("obfuscation_elongation", cat_idx["obfuscation_elongation"]),
        ("Standard Clean", clean_idx),
    ]

    subgroup_rows: List[Dict[str, Any]] = []
    subgroup_sig: Dict[str, Any] = {}
    s42_group_preds: Dict[str, List[int]] = {}

    for label, rnames, pred_fname in multiseed_groups:
        seed_preds = []
        for rn in rnames:
            yp = _load_clean_preds(runs_dir / rn / pred_fname, y_true_all)
            if yp is not None:
                seed_preds.append(yp)
        if not seed_preds:
            continue
        s42_group_preds[label] = seed_preds[0]

        for sg_name, sg_indices in subgroup_defs:
            per_seed_m = [_slice_metrics(y_true_all, yp, sg_indices) for yp in seed_preds]
            subgroup_rows.append(
                {
                    "system": label,
                    "seeds": len(seed_preds),
                    "subgroup": sg_name,
                    "n": len(sg_indices),
                    "macro_f1": _fmt_ms([m["macro_f1"] for m in per_seed_m]),
                    "class_0_f1": _fmt_ms([m["class_0_f1"] for m in per_seed_m]),
                    "class_1_f1": _fmt_ms([m["class_1_f1"] for m in per_seed_m]),
                    "class_2_f1": _fmt_ms([m["class_2_f1"] for m in per_seed_m]),
                    "pred_class2_count": round(statistics.mean([m["pred_class2_count"] for m in per_seed_m]), 1),
                    "benign_to_hate_fpr": _fmt_ms([m["benign_to_hate_fpr"] for m in per_seed_m]),
                }
            )

    for ours in ("PhoBERT EvidRobust", "PhoBERT EvidRobust+RuleNorm"):
        if ours not in s42_group_preds:
            continue
        for base in ("PhoBERT Standard", "PhoBERT AdvTrain"):
            if base not in s42_group_preds:
                continue
            pair_k = f"{ours}__vs__{base}"
            subgroup_sig[pair_k] = {}
            for sg_name, sg_indices in subgroup_defs:
                if not sg_indices:
                    continue
                yt_sg = [y_true_all[i] for i in sg_indices]
                pa_sg = [s42_group_preds[base][i] for i in sg_indices]
                pb_sg = [s42_group_preds[ours][i] for i in sg_indices]
                b = paired_bootstrap_f1(yt_sg, pa_sg, pb_sg, n_resamples=bootstrap_resamples, seed=seed)
                subgroup_sig[pair_k][sg_name] = {
                    "n": len(sg_indices),
                    "delta": b["diff_b_minus_a"],
                    "p_value": b["bootstrap_p"],
                    "ci_95": [b["ci95_low"], b["ci95_high"]],
                }

    payload = {
        "stats": filt["stats"],
        "rows": rows,
        "significance": significance,
    }
    subgroup_payload = {
        "stats": filt["stats"],
        "rows": subgroup_rows,
        "paired_bootstrap_s42": subgroup_sig,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "natural_noisy_stats.json", "w", encoding="utf-8") as f:
            json.dump(filt["stats"], f, indent=2, ensure_ascii=False)
        with open(out_dir / "natural_noisy_samples20.jsonl", "w", encoding="utf-8") as f:
            for item in filt["samples_20"]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with open(out_dir / "natural_noisy_eval.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        with open(out_dir / "natural_noisy_subgroup_analysis.json", "w", encoding="utf-8") as f:
            json.dump(subgroup_payload, f, indent=2, ensure_ascii=False)
        _write_natural_noisy_tables(rows, out_dir)
        _write_subgroup_tables(subgroup_rows, out_dir)

    return {**payload, "subgroup_analysis": subgroup_payload}


def _tex_cell(val: Any) -> str:
    s = str(val).replace("±", "$\\pm$")
    return s.replace("_", "\\_")


def _write_natural_noisy_tables(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    cols = ["system", "n_noisy", "n_standard_clean", "natural_noisy_f1", "standard_clean_f1", "gap_clean_minus_noisy"]
    with open(out_dir / "table_natural_noisy_subset.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    with open(out_dir / "table_natural_noisy_subset.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n")
        f.write("System & $n_{\\text{noisy}}$ & $n_{\\text{clean}}$ & Nat. Noisy F1 & Std. Clean F1 & Gap \\\\\n\\midrule\n")
        for r in rows:
            sys_esc = _tex_cell(r["system"])
            f.write(
                f"{sys_esc} & {r['n_noisy']} & {r['n_standard_clean']} & "
                f"{r['natural_noisy_f1']:.2f} & {r['standard_clean_f1']:.2f} & {r['gap_clean_minus_noisy']:+.2f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\caption{Performance on naturally noisy vs. standard clean subsets of the original ViHSD test split.}\n")
        f.write("\\end{table}\n")


def _write_subgroup_tables(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    cols = [
        "system", "seeds", "subgroup", "n", "macro_f1",
        "class_0_f1", "class_1_f1", "class_2_f1", "pred_class2_count", "benign_to_hate_fpr",
    ]
    with open(out_dir / "table_natural_noisy_subgroups.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    sg_display = {
        "Overall Natural Noisy": "All Noisy",
        "no_diacritics": "No Diacritics",
        "teencode": "Teencode",
        "obfuscation_elongation": "Obfusc./Elong.",
        "Standard Clean": "Std. Clean",
    }
    with open(out_dir / "table_natural_noisy_subgroups.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        f.write("\\begin{tabular}{lrlrrrrrrr}\n\\toprule\n")
        f.write("System & Seeds & Subgroup & $n$ & Macro-F1 & C0 F1 & C1 F1 & C2 F1 & Pred C2 & B2H FPR (\\%) \\\\\n\\midrule\n")
        for r in rows:
            sg_lbl = sg_display.get(r["subgroup"], _tex_cell(r["subgroup"]))
            f.write(
                f"{_tex_cell(r['system'])} & {r['seeds']} & {sg_lbl} & {r['n']} & "
                f"{_tex_cell(r['macro_f1'])} & {_tex_cell(r['class_0_f1'])} & "
                f"{_tex_cell(r['class_1_f1'])} & {_tex_cell(r['class_2_f1'])} & "
                f"{r['pred_class2_count']:.1f} & {_tex_cell(r['benign_to_hate_fpr'])} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\caption{Multi-seed and per-subgroup breakdown on the ViHSD Natural Noisy Subset.}\n")
        f.write("\\end{table*}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models on Natural Noisy vs Standard Clean ViHSD test subsets.")
    parser.add_argument("--runs_dir", type=str, default="runs/vihsd")
    parser.add_argument("--clean_test", type=str, default="data/raw/vihsd_test.jsonl")
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="results_paper_ready")
    args = parser.parse_args()

    res = run_natural_noisy_eval(
        runs_dir=Path(args.runs_dir),
        clean_test_path=Path(args.clean_test),
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        out_dir=Path(args.out_dir),
    )
    st = res["stats"]
    print(
        f"Natural Noisy Subset: {st['natural_noisy_count']}/{st['total_clean_test']} "
        f"({st['natural_noisy_pct']}%) | Overlap={st['multi_category_overlap_samples']} | "
        f"Evaluated {len(res['rows'])} systems -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
