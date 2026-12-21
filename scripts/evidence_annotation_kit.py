"""Evidence Span Annotation & Inter-Annotator Agreement (IAA) Kit for RQ3.
Supports:
  1) sample : Stratified sampling of test items into CSV template for 2 independent annotators
  2) iaa    : Compute token-level Cohen's Kappa, Token-F1, and Span IoU + export gold test JSONL
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_jsonl
from src.eval.metrics import compute_evidence_iou
from src.transforms.vi_adversarial import ViAdversarialTransformer, locate_evidence_word_mask


def parse_spans_cell(cell: str) -> List[str]:
    if not cell or not cell.strip():
        return []
    return [s.strip() for s in cell.split("|") if s.strip()]


def compute_token_cohens_kappa(masks_a: List[int], masks_b: List[int]) -> float:
    n = len(masks_a)
    if n == 0:
        return 0.0
    tp = sum(1 for a, b in zip(masks_a, masks_b) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(masks_a, masks_b) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(masks_a, masks_b) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(masks_a, masks_b) if a == 1 and b == 0)

    po = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    pe = p_yes + p_no
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1.0 - pe)


def cmd_sample(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    records = load_jsonl(args.input_jsonl)
    by_label: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_label[int(r["label"])].append(r)

    labels = sorted(by_label.keys())
    per_cls = max(1, args.num_samples // len(labels))
    sampled: List[Dict[str, Any]] = []
    for lbl in labels:
        pool = list(by_label[lbl])
        rng.shuffle(pool)
        sampled.extend(pool[:per_cls])

    # Top up if integer division left remainder
    used_ids = {r["id"] for r in sampled}
    if len(sampled) < args.num_samples:
        rem = [r for r in records if r["id"] not in used_ids]
        rng.shuffle(rem)
        sampled.extend(rem[: args.num_samples - len(sampled)])

    rng.shuffle(sampled)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["id", "label", "text", "annotator1_spans", "annotator2_spans", "gold_spans"]
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sampled:
            writer.writerow(
                {
                    "id": r["id"],
                    "label": r["label"],
                    "text": r["text"],
                    "annotator1_spans": "",
                    "annotator2_spans": "",
                    "gold_spans": "",
                }
            )
    print(f"Exported {len(sampled)} stratified samples -> {out_path}")
    print("Note: Separate multiple evidence spans in a cell with '|' (e.g., 'đồ rác | lừa đảo').")


def cmd_iaa(args: argparse.Namespace) -> None:
    rows: List[Dict[str, str]] = []
    with open(args.input_csv, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    flat_a: List[int] = []
    flat_b: List[int] = []
    pos_ious: List[float] = []
    gold_records: List[Dict[str, Any]] = []

    for r in rows:
        words = r["text"].split()
        s1 = parse_spans_cell(r.get("annotator1_spans", ""))
        s2 = parse_spans_cell(r.get("annotator2_spans", ""))
        sg = parse_spans_cell(r.get("gold_spans", ""))

        m1 = locate_evidence_word_mask(words, s1)
        m2 = locate_evidence_word_mask(words, s2)
        flat_a.extend(m1)
        flat_b.extend(m2)

        if s1 or s2:
            pos_ious.append(compute_evidence_iou(s1, s2))

        # Use adjudicated gold_spans if filled, else union/annotator1 fallback
        final_spans = sg if sg else (s1 if s1 == s2 else list(dict.fromkeys(s1 + s2)))
        gold_records.append(
            {
                "id": r["id"],
                "text": r["text"],
                "label": int(r["label"]),
                "evidence": final_spans,
            }
        )

    kappa = compute_token_cohens_kappa(flat_a, flat_b)
    tp = sum(1 for a, b in zip(flat_a, flat_b) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(flat_a, flat_b) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(flat_a, flat_b) if a == 1 and b == 0)
    tok_f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    mean_pos_iou = sum(pos_ious) / max(len(pos_ious), 1)

    report = {
        "num_samples": len(rows),
        "total_tokens": len(flat_a),
        "token_cohens_kappa": round(kappa, 4),
        "token_f1": round(tok_f1, 4),
        "positive_span_iou": round(mean_pos_iou, 4),
    }
    print("=== Inter-Annotator Agreement (IAA) Report ===")
    print(json.dumps(report, indent=2))

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for rec in gold_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out_jsonl.with_suffix(".iaa.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if args.build_adv_dir:
        adv_dir = Path(args.build_adv_dir)
        adv_dir.mkdir(parents=True, exist_ok=True)
        for m_idx, method in enumerate(ViAdversarialTransformer.METHODS):
            for sev in args.severities:
                t = ViAdversarialTransformer(seed=args.seed + m_idx * 10 + sev, profile="test")
                out_adv = adv_dir / f"{args.dataset_name}_gold_test_{method}_s{sev}.jsonl"
                with open(out_adv, "w", encoding="utf-8") as fout:
                    for rec in gold_records:
                        res = t.transform_aligned(rec["text"], rec["evidence"], method=method, severity=sev)
                        item = dict(rec)
                        item["adv_text"] = res.adv_text
                        item["clean_words"] = res.clean_words
                        item["adv_words"] = res.adv_words
                        item["adv_evidence"] = res.aligned_evidence_spans
                        item["transform_method"] = method
                        item["severity"] = sev
                        fout.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Generated disjoint (profile=test) gold adversarial splits -> {adv_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidence Span Annotation & IAA Kit.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("sample")
    p_s.add_argument("--input_jsonl", type=str, required=True)
    p_s.add_argument("--output_csv", type=str, required=True)
    p_s.add_argument("--num_samples", type=int, default=250)
    p_s.add_argument("--seed", type=int, default=42)

    p_i = sub.add_parser("iaa")
    p_i.add_argument("--input_csv", type=str, required=True)
    p_i.add_argument("--output_jsonl", type=str, required=True)
    p_i.add_argument("--dataset_name", type=str, default="vihsd")
    p_i.add_argument("--build_adv_dir", type=str, default=None)
    p_i.add_argument("--severities", nargs="+", type=int, default=[2, 3])
    p_i.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args)
    else:
        cmd_iaa(args)


if __name__ == "__main__":
    main()