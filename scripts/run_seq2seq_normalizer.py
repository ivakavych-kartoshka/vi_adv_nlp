"""Neural Seq2Seq Vietnamese Text Normalization Baseline (Baseline #2b).
Restores missing/swapped diacritics and spelling errors in batch before downstream classification,
recording exact normalization latency (ms/sample) for fair comparison in RQ1 & RQ4.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_jsonl
from src.transforms.vi_adversarial import ViAdversarialTransformer


@torch.no_grad()
def normalize_records_batch(
    texts: List[str],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 256,
    num_beams: int = 2,
) -> tuple[List[str], float]:
    outputs: List[str] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(texts), batch_size), desc="Seq2Seq normalizing"):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        outputs.extend([" ".join(s.strip().split()) for s in decoded])

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_sample = (elapsed / max(len(texts), 1)) * 1000.0
    return outputs, ms_per_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Neural Seq2Seq Vietnamese Text Normalizer.")
    parser.add_argument("--model_name", type=str, default="bmd1905/vietnamese-correction-v2")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--adv_dir", type=str, default="data/adv")
    parser.add_argument("--output_dir", type=str, default="data/adv_seq2seq_norm")
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=2)
    parser.add_argument("--max_test_samples", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Seq2Seq normalizer: {args.model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()

    adv_dir = Path(args.adv_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    latencies: Dict[str, float] = {}
    for method in ViAdversarialTransformer.METHODS:
        for sev in args.severities:
            split_key = f"{method}_s{sev}"
            in_path = adv_dir / f"{args.dataset_name}_test_{split_key}.jsonl"
            if not in_path.exists():
                continue

            recs = load_jsonl(in_path)
            if args.max_test_samples:
                recs = recs[: args.max_test_samples]

            raw_texts = [r["adv_text"] for r in recs]
            norm_texts, ms = normalize_records_batch(
                raw_texts,
                tokenizer,
                model,
                device,
                batch_size=args.batch_size,
                max_length=args.max_length,
                num_beams=args.num_beams,
            )
            latencies[split_key] = round(ms, 3)

            out_path = out_dir / f"{args.dataset_name}_test_{split_key}.jsonl"
            with open(out_path, "w", encoding="utf-8") as fout:
                for r, nt in zip(recs, norm_texts):
                    nr = dict(r)
                    nr["adv_text_raw"] = r["adv_text"]
                    nr["adv_text"] = nt if nt else r["adv_text"]
                    nr["adv_words"] = nr["adv_text"].split()
                    fout.write(json.dumps(nr, ensure_ascii=False) + "\n")

            print(f"  [{split_key:26s}] {len(recs)} samples | {ms:.2f} ms/sample -> {out_path}")

    with open(out_dir / f"{args.dataset_name}_seq2seq_norm_latency.json", "w", encoding="utf-8") as f:
        json.dump({"model_name": args.model_name, "ms_per_sample": latencies}, f, indent=2)


if __name__ == "__main__":
    main()