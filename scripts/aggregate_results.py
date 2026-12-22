"""Aggregate all eval_results*.json and llm_results*.json under runs/ into CSV & Markdown tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def extract_row(json_path: Path, data: Dict[str, Any], runs_dir: Path) -> Dict[str, Any]:
    adv = data.get("adversarial", {})
    s3_keys = [k for k in adv.keys() if k.endswith("_s3")]
    target_keys = s3_keys if s3_keys else list(adv.keys())

    adv_f1s = [adv[k]["macro_f1"] for k in target_keys if "macro_f1" in adv[k]]
    deltas = [adv[k]["delta_f1"] for k in target_keys if "delta_f1" in adv[k]]
    fprs = [
        adv[k]["benign_adversarial"]["benign_fpr_adv"]
        for k in target_keys
        if "benign_adversarial" in adv[k]
    ]
    flips = [
        adv[k]["benign_adversarial"]["overall_flip_rate"]
        for k in target_keys
        if "benign_adversarial" in adv[k]
    ]

    comp_key = "compound_attack_s3" if "compound_attack_s3" in adv else (target_keys[-1] if target_keys else None)
    comp_f1 = adv[comp_key]["macro_f1"] if comp_key else 0.0
    comp_faith = adv[comp_key].get("faithfulness", {}) if comp_key else {}
    clean_faith = data.get("clean", {}).get("faithfulness", {})
    clean_iou = data.get("clean", {}).get("evidence_iou", {}).get("evidence_iou_positive")
    adv_iou = adv[comp_key].get("evidence_iou", {}).get("evidence_iou_positive") if comp_key else None

    return {
        "run": str(json_path.relative_to(runs_dir).with_suffix("")).replace("\\", "/"),
        "mode": data.get("mode", ""),
        "text_norm": data.get("apply_text_norm", False),
        "backbone": data.get("backbone", ""),
        "n_eval": data.get("num_test_samples", ""),
        "clean_f1": round(data.get("clean", {}).get("macro_f1", 0.0) * 100, 2),
        "avg_adv_f1": round(_mean(adv_f1s) * 100, 2),
        "compound_s3_f1": round(comp_f1 * 100, 2),
        "avg_delta_f1": round(_mean(deltas) * 100, 2),
        "avg_benign_fpr": round(_mean(fprs) * 100, 2),
        "avg_flip_rate": round(_mean(flips) * 100, 2),
        "clean_comp": round(clean_faith.get("comprehensiveness", 0.0), 4) if clean_faith else "",
        "clean_suff": round(clean_faith.get("sufficiency", 0.0), 4) if clean_faith else "",
        "adv_comp": round(comp_faith.get("comprehensiveness", 0.0), 4) if comp_faith else "",
        "adv_suff": round(comp_faith.get("sufficiency", 0.0), 4) if comp_faith else "",
        "clean_iou": round(clean_iou, 4) if clean_iou is not None else "",
        "adv_iou": round(adv_iou, 4) if adv_iou is not None else "",
        "ms_per_sample": round(data.get("latency", {}).get("ms_per_sample", 0.0), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--out_csv", type=str, default="runs/summary_table.csv")
    parser.add_argument("--out_md", type=str, default="runs/summary_table.md")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    json_files = sorted(
        list(runs_dir.rglob("eval_results*.json")) + list(runs_dir.rglob("llm_*.json"))
    )
    rows: List[Dict[str, Any]] = []
    for jp in json_files:
        if "latency" in jp.stem or "predictions" in jp.stem:
            continue
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "clean" in data:
            rows.append(extract_row(jp, data, runs_dir))

    if not rows:
        print("No evaluation JSON files found.")
        return

    fields = list(rows[0].keys())
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(fields) + " |\n")
        f.write("| " + " | ".join(["---"] * len(fields)) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[k]) for k in fields) + " |\n")

    print(f"Aggregated {len(rows)} runs -> {args.out_csv} & {args.out_md}")


if __name__ == "__main__":
    main()