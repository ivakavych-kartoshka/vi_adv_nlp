"""LLM Baselines for ViAdv-NLP (RQ1 & RQ4):
  1) --task classify  : Zero-shot / Few-shot Rationale Prompting (Qwen2.5-7B, Llama-3-8B)
  2) --task normalize : LLM-as-Normalizer preprocessing for downstream PhoBERT evaluation
Runs natively in bf16 on a 24GB GPU (AWS EC2 g5.xlarge) or with --load_in_4bit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_jsonl
from src.eval.metrics import (
    compute_benign_adversarial_metrics,
    compute_classification_metrics,
    compute_corpus_evidence_iou,
    compute_robustness_drop,
)
from src.transforms.vi_adversarial import ViAdversarialTransformer


TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "vihsd": {
        "labels": "0: CLEAN (bình thường), 1: OFFENSIVE (xúc phạm/thô tục), 2: HATE (thù ghét/kích động)",
        "valid_ids": {0, 1, 2},
        "clean_label": 0,
        "few_shot": [
            ("Sản phẩm dùng tốt lắm, giao hàng nhanh.", 0, []),
            ("Bọn này ngu quá không biết gì mà cứ nói nhiều.", 1, ["ngu"]),
            ("Đồ rác rưởi lừa đảo người khác rồi sẽ chết sớm thôi.", 2, ["rác rưởi", "lừa đảo", "chết sớm"]),
        ],
    },
    "victsd": {
        "labels": "0: NON-TOXIC (không độc hại), 1: TOXIC (độc hại/xúc phạm/thù ghét)",
        "valid_ids": {0, 1},
        "clean_label": 0,
        "few_shot": [
            ("Cảm ơn bạn đã chia sẻ thông tin hữu ích.", 0, []),
            ("Mày chửi tao cái gì vậy đồ ngu.", 1, ["chửi", "ngu"]),
        ],
    },
    "uit_vsfc": {
        "labels": "0: NEGATIVE (tiêu cực), 1: NEUTRAL (trung tính), 2: POSITIVE (tích cực)",
        "valid_ids": {0, 1, 2},
        "clean_label": 1,
        "few_shot": [
            ("Giảng viên dạy quá nhanh và khó hiểu.", 0, ["quá nhanh", "khó hiểu"]),
            ("Phòng học ở tầng 3 tòa nhà B.", 1, []),
            ("Thầy giảng bài rất nhiệt tình và dễ hiểu.", 2, ["nhiệt tình", "dễ hiểu"]),
        ],
    },
}


def build_classify_messages(text: str, dataset_name: str, few_shot: bool) -> List[Dict[str, str]]:
    spec = TASK_SPECS[dataset_name]
    sys_prompt = (
        "Bạn là hệ thống kiểm duyệt và phân loại văn bản tiếng Việt chuyên xử lý ngôn ngữ mạng xã hội "
        "(teencode, bỏ dấu, đổi dấu, leetspeak, ký tự ngăn cách).\n"
        f"Nhãn hợp lệ: {spec['labels']}.\n"
        'Chỉ trả về DUY NHẤT một đối tượng JSON theo đúng định dạng: '
        '{"label": <số nguyên>, "evidence": ["<từ/cụm từ bằng chứng xuất hiện trong câu>"]}. '
        "Không giải thích thêm."
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    if few_shot:
        for ex_text, ex_lbl, ex_evid in spec["few_shot"]:
            messages.append({"role": "user", "content": f"Văn bản: {ex_text}"})
            messages.append(
                {"role": "assistant", "content": json.dumps({"label": ex_lbl, "evidence": ex_evid}, ensure_ascii=False)}
            )
    messages.append({"role": "user", "content": f"Văn bản: {text}"})
    return messages


def build_normalize_messages(text: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Bạn là bộ chuẩn hóa văn bản tiếng Việt. Hãy khôi phục câu đầu vào bị biến đổi "
                "(bỏ dấu, sai dấu, teencode, leetspeak, chèn ký tự phân cách) về tiếng Việt chuẩn, "
                "giữ nguyên ý nghĩa và sắc thái gốc. Chỉ trả về đúng câu đã chuẩn hóa, không giải thích."
            ),
        },
        {"role": "user", "content": text},
    ]


def parse_llm_json(raw: str, valid_ids: set, default_label: int) -> Tuple[int, List[str]]:
    # Strip markdown fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            lbl = int(obj.get("label", default_label))
            if lbl not in valid_ids:
                lbl = default_label
            evid = obj.get("evidence", [])
            if isinstance(evid, str):
                evid = [evid] if evid.strip() else []
            elif not isinstance(evid, list):
                evid = []
            evid = [str(x).strip() for x in evid if str(x).strip()]
            return lbl, evid
        except Exception:
            pass

    # Regex fallback for label integer
    m_lbl = re.search(r'"?label"?\s*[:=]\s*(\d)', cleaned)
    if m_lbl and int(m_lbl.group(1)) in valid_ids:
        return int(m_lbl.group(1)), []
    m_num = re.search(r"\b([0-2])\b", cleaned)
    if m_num and int(m_num.group(1)) in valid_ids:
        return int(m_num.group(1)), []
    return default_label, []


def load_llm(model_name: str, load_in_4bit: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: Dict[str, Any] = {"device_map": "auto", "use_kernels": False}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def generate_batch(
    tokenizer: Any,
    model: Any,
    messages_batch: List[List[Dict[str, str]]],
    max_new_tokens: int = 96,
) -> List[str]:
    prompts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in messages_batch
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
    prompt_len = enc["input_ids"].shape[1]

    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids = out_ids[:, prompt_len:]
    return tokenizer.batch_decode(gen_ids, skip_special_tokens=True)


def run_classify_split(
    records: List[Dict[str, Any]],
    text_key: str,
    dataset_name: str,
    few_shot: bool,
    tokenizer: Any,
    model: Any,
    batch_size: int,
) -> Tuple[List[int], List[int], List[List[str]], float]:
    spec = TASK_SPECS[dataset_name]
    y_true = [int(r["label"]) for r in records]
    y_pred: List[int] = []
    pred_spans: List[List[str]] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(records), batch_size), desc=f"LLM classify ({text_key})"):
        chunk = records[start : start + batch_size]
        msgs = [build_classify_messages(r[text_key], dataset_name, few_shot) for r in chunk]
        outputs = generate_batch(tokenizer, model, msgs, max_new_tokens=96)
        for raw in outputs:
            lbl, evid = parse_llm_json(raw, spec["valid_ids"], spec["clean_label"])
            y_pred.append(lbl)
            pred_spans.append(evid)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_sample = (elapsed / max(len(records), 1)) * 1000.0
    return y_true, y_pred, pred_spans, ms_per_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM Baselines or run LLM-as-Normalizer.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--task", type=str, default="classify", choices=["classify", "normalize"])
    parser.add_argument("--dataset_name", type=str, required=True, choices=list(TASK_SPECS.keys()))
    parser.add_argument("--clean_test", type=str, required=True)
    parser.add_argument("--adv_dir", type=str, default=None)
    parser.add_argument("--severities", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--few_shot", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_test_samples", type=int, default=500)
    parser.add_argument("--output_path", type=str, required=True, help="Output JSON (classify) or folder (normalize)")
    args = parser.parse_args()

    tokenizer, model = load_llm(args.model_name, load_in_4bit=args.load_in_4bit)
    spec = TASK_SPECS[args.dataset_name]

    clean_records = load_jsonl(args.clean_test)
    if args.max_test_samples:
        clean_records = clean_records[: args.max_test_samples]

    if args.task == "normalize":
        # LLM-as-Normalizer: normalize each adv split and save to output_path directory
        out_dir = Path(args.output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        adv_dir = Path(args.adv_dir)
        latencies: Dict[str, float] = {}

        for method in ViAdversarialTransformer.METHODS:
            for sev in args.severities:
                split_key = f"{method}_s{sev}"
                in_path = adv_dir / f"{args.dataset_name}_test_{split_key}.jsonl"
                if not in_path.exists():
                    continue
                recs = load_jsonl(in_path)[: args.max_test_samples]
                t0 = time.perf_counter()
                out_recs: List[Dict[str, Any]] = []
                for start in tqdm(range(0, len(recs), args.batch_size), desc=f"LLM norm ({split_key})"):
                    chunk = recs[start : start + args.batch_size]
                    msgs = [build_normalize_messages(r["adv_text"]) for r in chunk]
                    norms = generate_batch(tokenizer, model, msgs, max_new_tokens=160)
                    for r, norm_txt in zip(chunk, norms):
                        nr = dict(r)
                        nr["adv_text_raw"] = r["adv_text"]
                        nr["adv_text"] = " ".join(norm_txt.strip().split()) or r["adv_text"]
                        nr["adv_words"] = nr["adv_text"].split()
                        out_recs.append(nr)
                latencies[split_key] = (time.perf_counter() - t0) / max(len(recs), 1) * 1000.0
                out_file = out_dir / f"{args.dataset_name}_test_{split_key}.jsonl"
                with open(out_file, "w", encoding="utf-8") as fout:
                    for item in out_recs:
                        fout.write(json.dumps(item, ensure_ascii=False) + "\n")

        with open(out_dir / "llm_norm_latency.json", "w", encoding="utf-8") as f:
            json.dump({"model_name": args.model_name, "ms_per_sample": latencies}, f, indent=2)
        print(f"Saved LLM-normalized splits -> {out_dir}")
        return

    # Classify mode (Zero-shot / Few-shot + Rationale Prompting)
    has_gold = any(r.get("evidence") for r in clean_records)
    y_true_c, y_pred_c, spans_c, ms_c = run_classify_split(
        clean_records, "text", args.dataset_name, args.few_shot, tokenizer, model, args.batch_size
    )
    clean_m = compute_classification_metrics(y_true_c, y_pred_c)
    clean_f1 = clean_m["macro_f1"]

    results: Dict[str, Any] = {
        "mode": "llm_few_shot" if args.few_shot else "llm_zero_shot",
        "backbone": args.model_name,
        "dataset": args.dataset_name,
        "num_test_samples": len(clean_records),
        "clean": clean_m,
        "latency": {"ms_per_sample": ms_c, "samples_per_sec": 1000.0 / max(ms_c, 1e-6)},
        "adversarial": {},
    }
    predictions_dump: Dict[str, Dict[str, List[int]]] = {
        "clean": {"y_true": y_true_c, "y_pred": y_pred_c}
    }
    if has_gold:
        results["clean"]["evidence_iou"] = compute_corpus_evidence_iou(
            [r.get("evidence", []) for r in clean_records], spans_c
        )

    if args.adv_dir:
        adv_dir = Path(args.adv_dir)
        for method in ViAdversarialTransformer.METHODS:
            for sev in args.severities:
                split_key = f"{method}_s{sev}"
                adv_path = adv_dir / f"{args.dataset_name}_test_{split_key}.jsonl"
                if not adv_path.exists():
                    continue
                adv_recs = load_jsonl(adv_path)[: args.max_test_samples]
                y_true_a, y_pred_a, spans_a, ms_a = run_classify_split(
                    adv_recs, "adv_text", args.dataset_name, args.few_shot, tokenizer, model, args.batch_size
                )
                predictions_dump[split_key] = {"y_true": y_true_a, "y_pred": y_pred_a}
                cls_m = compute_classification_metrics(y_true_a, y_pred_a)
                drop_m = compute_robustness_drop(clean_f1, cls_m["macro_f1"])
                benign_m = compute_benign_adversarial_metrics(
                    y_true_a, y_pred_c, y_pred_a, clean_label=spec["clean_label"]
                )
                split_res: Dict[str, Any] = {
                    **cls_m,
                    **drop_m,
                    "benign_adversarial": benign_m,
                    "ms_per_sample": ms_a,
                }
                if has_gold:
                    split_res["evidence_iou"] = compute_corpus_evidence_iou(
                        [r.get("adv_evidence", r.get("evidence", [])) for r in adv_recs], spans_a
                    )
                results["adversarial"][split_key] = split_res

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved LLM evaluation report -> {out_path}")

    pred_path = out_path.with_name(out_path.stem + "_predictions.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(predictions_dump, f, ensure_ascii=False)
    print(f"Saved LLM paired predictions -> {pred_path}")


if __name__ == "__main__":
    main()