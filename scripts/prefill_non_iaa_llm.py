"""Optional LLM Pre-fill Helper for Non-IAA Evidence Span Annotation.
Uses Qwen2.5-7B-Instruct (reusing helpers from scripts/eval_llm_baseline.py) to populate
`llm_draft_spans` on `non_iaa_300_annotator1.csv` for label > 0 rows only.
Strictly refuses any file path containing `iaa_100` to protect blind IAA annotation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_llm_baseline import TASK_SPECS, generate_batch, load_llm, parse_llm_json


def _build_draft_messages(text: str, dataset_name: str, label: int) -> List[Dict[str, str]]:
    spec = TASK_SPECS.get(dataset_name, TASK_SPECS["vihsd"])
    sys_prompt = (
        "Bạn là trợ lý trích xuất cụm từ bằng chứng (evidence spans) cho bài toán kiểm duyệt văn bản tiếng Việt.\n"
        f"Văn bản đã được gán nhãn: {label} ({spec['labels']}).\n"
        "Hãy copy-paste chính xác các từ hoặc cụm từ ngắn nhất trong văn bản gốc thể hiện trực tiếp nhãn trên "
        "(không tự sửa chính tả).\n"
        'Chỉ trả về DUY NHẤT JSON: {"label": <số nguyên>, "evidence": ["<cụm 1>", "<cụm 2>"]}.'
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for ex_text, ex_lbl, ex_evid in spec["few_shot"]:
        if ex_lbl > 0:
            messages.append({"role": "user", "content": f"Văn bản: {ex_text}"})
            messages.append(
                {"role": "assistant", "content": json.dumps({"label": ex_lbl, "evidence": ex_evid}, ensure_ascii=False)}
            )
    messages.append({"role": "user", "content": f"Văn bản: {text}"})
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefill llm_draft_spans for Non-IAA annotation CSV.")
    parser.add_argument("--input_csv", type=str, default="data/annotation/pack/non_iaa_300_annotator1.csv")
    parser.add_argument("--output_csv", type=str, default="data/annotation/pack/non_iaa_300_annotator1_prefilled.csv")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--load_in_4bit", action="store_true")
    args = parser.parse_args()

    if "iaa_100" in args.input_csv.lower() or "iaa_100" in args.output_csv.lower():
        raise ValueError("Refusing to run on 'iaa_100' files to preserve blind IAA annotation integrity.")

    in_path = Path(args.input_csv)
    with open(in_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "llm_draft_spans" not in fieldnames:
        fieldnames.append("llm_draft_spans")

    pos_indices = [i for i, r in enumerate(rows) if int(r["label"]) > 0]
    for r in rows:
        if int(r["label"]) == 0:
            r["llm_draft_spans"] = ""

    if pos_indices:
        tokenizer, model = load_llm(args.model_name, load_in_4bit=args.load_in_4bit)
        for start in tqdm(range(0, len(pos_indices), args.batch_size), desc="Prefilling Non-IAA"):
            batch_idx = pos_indices[start : start + args.batch_size]
            msgs = [
                _build_draft_messages(rows[i]["text"], rows[i].get("dataset", "vihsd"), int(rows[i]["label"]))
                for i in batch_idx
            ]
            outputs = generate_batch(tokenizer, model, msgs, max_new_tokens=96)
            for idx, raw in zip(batch_idx, outputs):
                ds_name = rows[idx].get("dataset", "vihsd")
                spec = TASK_SPECS.get(ds_name, TASK_SPECS["vihsd"])
                _, evid = parse_llm_json(raw, spec["valid_ids"], int(rows[idx]["label"]))
                rows[idx]["llm_draft_spans"] = " | ".join(evid)

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Prefilled {len(pos_indices)} positive rows (kept {len(rows) - len(pos_indices)} clean rows blank) -> {out_path}")


if __name__ == "__main__":
    main()
