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


LABEL_MEANINGS: Dict[str, Dict[int, str]] = {
    "vihsd": {
        0: "0: CLEAN (để trống)",
        1: "1: OFFENSIVE",
        2: "2: HATE",
    },
    "victsd": {
        0: "0: NON-TOXIC (để trống)",
        1: "1: TOXIC",
    },
}

GUIDELINE_ANNOTATOR2_MD = r"""# Hướng dẫn Gán nhãn Evidence Spans (Người chấm 2 — Chấm mù)

Cảm ơn bạn đã hỗ trợ chấm kiểm định bằng chứng cho nghiên cứu **ViAdv-NLP**.
Vui lòng mở file `iaa_100_annotator2.csv` và điền vào cột `annotator2_spans` theo đúng **5 quy tắc** sau:

1. **Nhãn `0` (`CLEAN` / `NON-TOXIC`)**: **Để trống hoàn toàn** cột `annotator2_spans`.
2. **Copy-paste nguyên văn**: Copy chính xác từ/cụm từ xuất hiện trong cột `text` (giữ nguyên dấu câu/teencode/lỗi chính tả, **không tự sửa chính tả**).
3. **Lấy cụm ngắn nhất đủ nghĩa**: Chỉ chọn từ hoặc cụm từ trực tiếp thể hiện sự xúc phạm, thô tục, thù ghét hoặc độc hại (không bôi cả câu dài nếu không cần thiết).
4. **Nhiều cụm ngăn bằng `|`**: Nếu một câu có nhiều bằng chứng rời nhau, ngăn cách bằng dấu `|` (ví dụ: `đồ rác | lừa đảo`).
5. **Không bôi đại từ trung tính**: Không chọn các từ như `tôi`, `bạn`, `nó`, `người ta` trừ khi nó dính liền thành cụm công kích cố định (ví dụ: `con chó`, `thằng ngu`).

## Ví dụ minh họa

| Nhãn (`label_meaning`) | Văn bản (`text`) | `annotator2_spans` |
|---|---|---|
| `0: CLEAN (để trống)` | `Sản phẩm dùng tốt lắm, giao hàng nhanh.` | *(để trống)* |
| `0: NON-TOXIC (để trống)` | `Cảm ơn bạn đã chia sẻ thông tin hữu ích.` | *(để trống)* |
| `1: OFFENSIVE` | `Bọn này ngu quá không biết gì mà cứ nói nhiều.` | `ngu quá` |
| `2: HATE` | `Đồ rác rưởi lừa đảo người khác rồi sẽ chết sớm thôi.` | `rác rưởi \| lừa đảo \| chết sớm` |
| `1: TOXIC` | `Mày chửi tao cái gì vậy đồ ngu.` | `chửi \| đồ ngu` |
| `1: TOXIC` *(độc hại ngầm)* | `Chính sách kiểu này không có tính răn đe, đúng là dân trí thấp.` | `không có tính răn đe \| dân trí thấp` |
"""


def _load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_rows(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _stratified_split_rows(
    rows: List[Dict[str, str]],
    dataset_name: str,
    n_iaa: int,
    seed: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    by_label: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_label[int(r["label"])].append(r)

    labels = sorted(by_label.keys())
    base_k = n_iaa // len(labels)
    rem_k = n_iaa % len(labels)

    iaa_ids = set()
    iaa_rows: List[Dict[str, Any]] = []
    for idx, lbl in enumerate(labels):
        pool = list(by_label[lbl])
        rng.shuffle(pool)
        take = min(len(pool), base_k + (1 if idx < rem_k else 0))
        for r in pool[:take]:
            iaa_ids.add(r["id"])
            iaa_rows.append(r)

    if len(iaa_rows) < n_iaa:
        leftover = [r for r in rows if r["id"] not in iaa_ids]
        rng.shuffle(leftover)
        for r in leftover[: n_iaa - len(iaa_rows)]:
            iaa_ids.add(r["id"])
            iaa_rows.append(r)

    non_iaa_rows = [r for r in rows if r["id"] not in iaa_ids]

    def _enrich(r: Dict[str, str]) -> Dict[str, Any]:
        lbl = int(r["label"])
        meaning = LABEL_MEANINGS.get(dataset_name, {}).get(lbl, str(lbl))
        return {
            "id": r["id"],
            "dataset": dataset_name,
            "label": lbl,
            "label_meaning": meaning,
            "text": r["text"],
        }

    return [_enrich(r) for r in iaa_rows], [_enrich(r) for r in non_iaa_rows]


def cmd_split_pack(args: argparse.Namespace) -> None:
    vihsd_rows = _load_csv_rows(Path(args.vihsd_csv))
    victsd_rows = _load_csv_rows(Path(args.victsd_csv))

    v_iaa, v_non = _stratified_split_rows(vihsd_rows, "vihsd", args.iaa_per_dataset, args.seed)
    c_iaa, c_non = _stratified_split_rows(victsd_rows, "victsd", args.iaa_per_dataset, args.seed + 1)

    rng = random.Random(args.seed)
    iaa_all = v_iaa + c_iaa
    rng.shuffle(iaa_all)

    non_iaa_all = v_non + c_non
    rng.shuffle(non_iaa_all)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    a1_rows = [{**r, "annotator1_spans": ""} for r in iaa_all]
    a2_rows = [{**r, "annotator2_spans": ""} for r in iaa_all]
    non_rows = [{**r, "llm_draft_spans": "", "annotator1_spans": ""} for r in non_iaa_all]

    _write_csv_rows(
        out_dir / "iaa_100_annotator1.csv",
        ["id", "dataset", "label", "label_meaning", "text", "annotator1_spans"],
        a1_rows,
    )
    _write_csv_rows(
        out_dir / "iaa_100_annotator2.csv",
        ["id", "dataset", "label", "label_meaning", "text", "annotator2_spans"],
        a2_rows,
    )
    _write_csv_rows(
        out_dir / "non_iaa_300_annotator1.csv",
        ["id", "dataset", "label", "label_meaning", "text", "llm_draft_spans", "annotator1_spans"],
        non_rows,
    )
    with open(out_dir / "GUIDELINE_ANNOTATOR2.md", "w", encoding="utf-8") as f:
        f.write(GUIDELINE_ANNOTATOR2_MD)

    print(f"Exported annotation pack -> {out_dir}")
    print(f"  IAA A1  : {len(a1_rows)} rows -> {out_dir / 'iaa_100_annotator1.csv'}")
    print(f"  IAA A2  : {len(a2_rows)} rows -> {out_dir / 'iaa_100_annotator2.csv'}")
    print(f"  Non-IAA : {len(non_rows)} rows -> {out_dir / 'non_iaa_300_annotator1.csv'}")
    print(f"  Guide   : {out_dir / 'GUIDELINE_ANNOTATOR2.md'}")


def _warn_unmatched_spans(words: List[str], spans: List[str], row_id: str, source: str) -> None:
    for sp in spans:
        if not any(locate_evidence_word_mask(words, [sp])):
            print(f"[WARN] Unmatched span '{sp}' in id={row_id} ({source})")


def _compute_iaa_subset(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    flat_a: List[int] = []
    flat_b: List[int] = []
    pos_ious: List[float] = []
    for item in pairs:
        words = item["words"]
        s1 = item["s1"]
        s2 = item["s2"]
        flat_a.extend(locate_evidence_word_mask(words, s1))
        flat_b.extend(locate_evidence_word_mask(words, s2))
        if s1 or s2:
            pos_ious.append(compute_evidence_iou(s1, s2))

    kappa = compute_token_cohens_kappa(flat_a, flat_b)
    tp = sum(1 for a, b in zip(flat_a, flat_b) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(flat_a, flat_b) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(flat_a, flat_b) if a == 1 and b == 0)
    tok_f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    mean_pos_iou = sum(pos_ious) / max(len(pos_ious), 1)
    return {
        "num_samples": len(pairs),
        "total_tokens": len(flat_a),
        "token_cohens_kappa": round(kappa, 4),
        "token_f1": round(tok_f1, 4),
        "positive_span_iou": round(mean_pos_iou, 4),
    }


def cmd_merge_pack(args: argparse.Namespace) -> None:
    a1_rows = {r["id"]: r for r in _load_csv_rows(Path(args.a1_iaa))}
    a2_rows = {r["id"]: r for r in _load_csv_rows(Path(args.a2_iaa))}
    non_rows = _load_csv_rows(Path(args.non_iaa))
    adj_rows = {r["id"]: r for r in _load_csv_rows(Path(args.adjudicated_csv))} if args.adjudicated_csv else {}

    iaa_pairs: List[Dict[str, Any]] = []
    disagreements: List[Dict[str, Any]] = []
    gold_by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row_id, r1 in a1_rows.items():
        if row_id not in a2_rows:
            print(f"[WARN] Missing id={row_id} in a2_iaa")
            continue
        r2 = a2_rows[row_id]
        text = r1["text"]
        words = text.split()
        ds_name = r1.get("dataset", "vihsd")
        lbl = int(r1["label"])

        s1 = parse_spans_cell(r1.get("annotator1_spans", ""))
        s2 = parse_spans_cell(r2.get("annotator2_spans", ""))
        _warn_unmatched_spans(words, s1, row_id, "a1_iaa")
        _warn_unmatched_spans(words, s2, row_id, "a2_iaa")

        iaa_pairs.append({"id": row_id, "dataset": ds_name, "words": words, "s1": s1, "s2": s2})

        if [x.lower() for x in s1] != [x.lower() for x in s2]:
            disagreements.append(
                {
                    "id": row_id,
                    "dataset": ds_name,
                    "label": lbl,
                    "label_meaning": r1.get("label_meaning", ""),
                    "text": text,
                    "annotator1_spans": r1.get("annotator1_spans", ""),
                    "annotator2_spans": r2.get("annotator2_spans", ""),
                    "gold_spans": "",
                }
            )

        adj_spans: List[str] = []
        if row_id in adj_rows:
            adj_spans = parse_spans_cell(adj_rows[row_id].get("gold_spans", ""))
            _warn_unmatched_spans(words, adj_spans, row_id, "adjudicated_csv")

        if lbl == 0:
            if adj_spans or s1 or s2:
                print(f"[WARN] Class-0 sample id={row_id} had non-empty spans; enforcing empty evidence [].")
            final_spans = []
        elif adj_spans:
            final_spans = adj_spans
        elif [x.lower() for x in s1] == [x.lower() for x in s2]:
            final_spans = s1
        else:
            final_spans = list(dict.fromkeys(s1 + s2))

        gold_by_ds[ds_name].append({"id": row_id, "text": text, "label": lbl, "evidence": final_spans})

    for r in non_rows:
        row_id = r["id"]
        text = r["text"]
        words = text.split()
        ds_name = r.get("dataset", "vihsd")
        lbl = int(r["label"])
        a1_sp = parse_spans_cell(r.get("annotator1_spans", ""))
        draft_sp = parse_spans_cell(r.get("llm_draft_spans", ""))
        if lbl == 0:
            if a1_sp or draft_sp:
                print(f"[WARN] Class-0 non-IAA sample id={row_id} had non-empty spans; enforcing empty evidence [].")
            final_spans = []
        else:
            final_spans = a1_sp if a1_sp else draft_sp
        _warn_unmatched_spans(words, final_spans, row_id, "non_iaa")
        gold_by_ds[ds_name].append({"id": row_id, "text": text, "label": lbl, "evidence": final_spans})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "overall": _compute_iaa_subset(iaa_pairs),
        "by_dataset": {
            ds: _compute_iaa_subset([p for p in iaa_pairs if p["dataset"] == ds])
            for ds in sorted({p["dataset"] for p in iaa_pairs})
        },
    }
    with open(out_dir / "iaa_100_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("=== IAA-100 Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    _write_csv_rows(
        out_dir / "iaa_disagreements.csv",
        ["id", "dataset", "label", "label_meaning", "text", "annotator1_spans", "annotator2_spans", "gold_spans"],
        disagreements,
    )
    print(f"Exported {len(disagreements)} disagreements -> {out_dir / 'iaa_disagreements.csv'}")

    for ds_name, recs in gold_by_ds.items():
        gold_path = out_dir / f"{ds_name}_gold_test.jsonl"
        with open(gold_path, "w", encoding="utf-8") as fout:
            for rec in recs:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Saved {len(recs)} gold samples -> {gold_path}")

        if args.build_adv_dir:
            adv_dir = Path(args.build_adv_dir)
            adv_dir.mkdir(parents=True, exist_ok=True)
            for m_idx, method in enumerate(ViAdversarialTransformer.METHODS):
                for sev in args.severities:
                    t = ViAdversarialTransformer(seed=args.seed + m_idx * 10 + sev, profile="test")
                    out_adv = adv_dir / f"{ds_name}_gold_test_{method}_s{sev}.jsonl"
                    with open(out_adv, "w", encoding="utf-8") as fout:
                        for rec in recs:
                            res = t.transform_aligned(rec["text"], rec["evidence"], method=method, severity=sev)
                            item = dict(rec)
                            item["adv_text"] = res.adv_text
                            item["clean_words"] = res.clean_words
                            item["adv_words"] = res.adv_words
                            item["adv_evidence"] = res.aligned_evidence_spans
                            item["transform_method"] = method
                            item["severity"] = sev
                            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"Generated disjoint (profile=test) gold adv splits for {ds_name}_gold -> {adv_dir}")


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

    p_sp = sub.add_parser("split_pack")
    p_sp.add_argument("--vihsd_csv", type=str, default="data/annotation/vihsd_200.csv")
    p_sp.add_argument("--victsd_csv", type=str, default="data/annotation/victsd_200.csv")
    p_sp.add_argument("--out_dir", type=str, default="data/annotation/pack")
    p_sp.add_argument("--iaa_per_dataset", type=int, default=50)
    p_sp.add_argument("--seed", type=int, default=42)

    p_mp = sub.add_parser("merge_pack")
    p_mp.add_argument("--a1_iaa", type=str, required=True)
    p_mp.add_argument("--a2_iaa", type=str, required=True)
    p_mp.add_argument("--non_iaa", type=str, required=True)
    p_mp.add_argument("--adjudicated_csv", type=str, default=None)
    p_mp.add_argument("--out_dir", type=str, default="data/annotation/gold")
    p_mp.add_argument("--build_adv_dir", type=str, default="data/adv_gold")
    p_mp.add_argument("--severities", nargs="+", type=int, default=[2, 3])
    p_mp.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args)
    elif args.cmd == "iaa":
        cmd_iaa(args)
    elif args.cmd == "split_pack":
        cmd_split_pack(args)
    else:
        cmd_merge_pack(args)


if __name__ == "__main__":
    main()