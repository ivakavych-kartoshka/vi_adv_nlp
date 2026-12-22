"""Deterministic Natural Noisy Subset Evaluation on Clean ViHSD Test Split.
Filters naturally occurring noisy Vietnamese social-media comments (without synthetic noise):
  1) no_diacritics          : Vietnamese sentences >= 4 alphabetic words with zero diacritics
  2) teencode               : Social-media teencode / abbreviations
  3) obfuscation_elongation : Leetspeak, separator obfuscation, or abnormal character elongation
Evaluates main models on (Natural Noisy Subset vs Standard Clean Subset) with paired bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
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

# Deterministic lexicon of unambiguous Vietnamese social-media teencode / abbreviations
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


def detect_natural_noise_categories(text: str) -> List[str]:
    """Return deterministic list of natural noise categories triggered by `text`."""
    cats: List[str] = []

    # 1) Unaccented Vietnamese on sufficiently long sentences (>= 4 alpha words)
    alpha_words = _ALPHA_WORD_RE.findall(text)
    if len(alpha_words) >= 4 and not _VI_DIACRITIC_RE.search(text):
        if any(_ASCII_WORD_RE.match(w) for w in alpha_words):
            cats.append("no_diacritics")

    # 2) Common teencode / abbreviations
    toks = []
    for raw in text.lower().split():
        cleaned = _OUTER_PUNCT_RE.sub("", raw)
        if cleaned:
            toks.append(cleaned)
    if any(t in NATURAL_TEENCODE_TOKENS for t in toks):
        cats.append("teencode")

    # 3) Obfuscation / leetspeak / abnormal character elongation
    has_sep = bool(_OBFUS_SEP_RE.search(text) or _STAR_MASK_RE.search(text))
    has_elong = bool(_ELONGATED_RE.search(text))
    has_leet = any(
        _MIXED_ALNUM_RE.match(t) and not _BENIGN_ALNUM_RE.match(t)
        for t in toks
    )
    if has_sep or has_elong or has_leet:
        cats.append("obfuscation_elongation")

    return cats


def filter_natural_noisy_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    noisy_indices: List[int] = []
    clean_indices: List[int] = []
    cat_counts = {"no_diacritics": 0, "teencode": 0, "obfuscation_elongation": 0}
    samples: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        cats = detect_natural_noise_categories(rec["text"])
        if cats:
            noisy_indices.append(idx)
            for c in cats:
                cat_counts[c] += 1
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
        "categories": {
            k: {"count": v, "pct_of_total": round(v / total * 100.0, 2)}
            for k, v in cat_counts.items()
        },
    }

    # Select up to 20 diverse deterministic examples covering all categories
    picked: List[Dict[str, Any]] = []
    seen_idx = set()
    for target_cat in ("no_diacritics", "teencode", "obfuscation_elongation"):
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
        "samples_20": picked[:20],
    }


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

    yt_noisy = [y_true_all[i] for i in noisy_idx]
    yt_clean = [y_true_all[i] for i in clean_idx]

    model_specs = [
        ("PhoBERT Standard s42", runs_dir / "phobert_standard_s42" / "eval_results_predictions.json"),
        ("PhoBERT +RuleNorm s42", runs_dir / "phobert_standard_s42" / "eval_results_norm_predictions.json"),
        ("PhoBERT AdvTrain s42", runs_dir / "phobert_adv_train_s42" / "eval_results_predictions.json"),
        ("PhoBERT EvidRobust s42", runs_dir / "phobert_evidence_robust_s42" / "eval_results_predictions.json"),
        ("PhoBERT EvidRobust+RuleNorm s42", runs_dir / "phobert_evidence_robust_s42" / "eval_results_rulenorm_predictions.json"),
        ("XLM-R Standard s42", runs_dir / "xlmr_standard_s42" / "eval_results_predictions.json"),
        ("XLM-R EvidRobust s42", runs_dir / "xlmr_evidence_robust_s42" / "eval_results_predictions.json"),
        ("XLM-R EvidRobust+RuleNorm s42", runs_dir / "xlmr_evidence_robust_s42" / "eval_results_rulenorm_predictions.json"),
        ("ViDeBERTa Standard fp32 s42", runs_dir / "videberta_standard_fp32_s42" / "eval_results_predictions.json"),
        ("ViDeBERTa EvidRobust fp32 s42", runs_dir / "videberta_evidence_robust_fp32_s42" / "eval_results_predictions.json"),
        ("ViDeBERTa EvidRobust+RuleNorm fp32 s42", runs_dir / "videberta_evidence_robust_fp32_s42" / "eval_results_rulenorm_predictions.json"),
    ]

    rows: List[Dict[str, Any]] = []
    noisy_preds_map: Dict[str, List[int]] = {}
    clean_preds_map: Dict[str, List[int]] = {}

    for name, pred_path in model_specs:
        if not pred_path.exists():
            continue
        with open(pred_path, "r", encoding="utf-8") as f:
            pdata = json.load(f)
        if "clean" not in pdata:
            continue
        yt_pred_file = [int(x) for x in pdata["clean"]["y_true"]]
        yp_all = [int(x) for x in pdata["clean"]["y_pred"]]
        assert len(yt_pred_file) == len(y_true_all), (
            f"{name}: expected {len(y_true_all)} samples, got {len(yt_pred_file)}"
        )
        assert yt_pred_file == y_true_all, f"{name}: y_true mismatch against {clean_test_path}"
        if len(set(yp_all)) <= 1:
            continue

        yp_noisy = [yp_all[i] for i in noisy_idx]
        yp_clean = [yp_all[i] for i in clean_idx]
        m_noisy = compute_classification_metrics(yt_noisy, yp_noisy) if yt_noisy else {"macro_f1": 0.0}
        m_clean = compute_classification_metrics(yt_clean, yp_clean) if yt_clean else {"macro_f1": 0.0}

        noisy_preds_map[name] = yp_noisy
        clean_preds_map[name] = yp_clean
        rows.append(
            {
                "system": name,
                "n_noisy": len(yt_noisy),
                "n_standard_clean": len(yt_clean),
                "natural_noisy_f1": round(m_noisy["macro_f1"] * 100.0, 2),
                "standard_clean_f1": round(m_clean["macro_f1"] * 100.0, 2),
                "gap_clean_minus_noisy": round((m_clean["macro_f1"] - m_noisy["macro_f1"]) * 100.0, 2),
            }
        )

    significance: Dict[str, Any] = {}
    for ours in ("PhoBERT EvidRobust s42", "PhoBERT EvidRobust+RuleNorm s42"):
        if ours not in noisy_preds_map:
            continue
        for base in ("PhoBERT Standard s42", "PhoBERT AdvTrain s42"):
            if base not in noisy_preds_map:
                continue
            key = f"{ours}__vs__{base}"
            res_pair: Dict[str, Any] = {}
            if yt_noisy:
                b_noisy = paired_bootstrap_f1(
                    yt_noisy, noisy_preds_map[base], noisy_preds_map[ours],
                    n_resamples=bootstrap_resamples, seed=seed,
                )
                res_pair["natural_noisy"] = {
                    "delta": b_noisy["diff_b_minus_a"],
                    "p_value": b_noisy["bootstrap_p"],
                    "ci_95": [b_noisy["ci95_low"], b_noisy["ci95_high"]],
                }
            if yt_clean:
                b_clean = paired_bootstrap_f1(
                    yt_clean, clean_preds_map[base], clean_preds_map[ours],
                    n_resamples=bootstrap_resamples, seed=seed,
                )
                res_pair["standard_clean"] = {
                    "delta": b_clean["diff_b_minus_a"],
                    "p_value": b_clean["bootstrap_p"],
                    "ci_95": [b_clean["ci95_low"], b_clean["ci95_high"]],
                }
            significance[key] = res_pair

    payload = {
        "stats": filt["stats"],
        "rows": rows,
        "significance": significance,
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
        _write_natural_noisy_tables(rows, out_dir)

    return payload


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
            sys_esc = str(r["system"]).replace("_", "\\_")
            f.write(
                f"{sys_esc} & {r['n_noisy']} & {r['n_standard_clean']} & "
                f"{r['natural_noisy_f1']:.2f} & {r['standard_clean_f1']:.2f} & {r['gap_clean_minus_noisy']:+.2f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\caption{Performance on naturally noisy vs. standard clean subsets of the original ViHSD test split.}\n")
        f.write("\\end{table}\n")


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
        f"({st['natural_noisy_pct']}%) | Evaluated {len(res['rows'])} systems -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
