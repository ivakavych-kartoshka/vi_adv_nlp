"""Compute subword token length distributions (mean, p95, p99, max, % <= 256)
across ViHSD, ViCTSD, and UIT-VSFC to empirically justify max_length=256.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from transformers import AutoTokenizer


def load_texts(path: Path) -> List[str]:
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            texts.append(str(obj.get("text", "")))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--backbone", type=str, default="vinai/phobert-base-v2")
    parser.add_argument("--out_json", type=str, default="results_paper_ready/dataset_length_stats.json")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.backbone)
    data_dir = Path(args.data_dir)
    out: Dict[str, Dict[str, float]] = {}

    for ds in ("vihsd", "victsd", "uit_vsfc"):
        all_lens: List[int] = []
        for split in ("train", "dev", "test"):
            p = data_dir / f"{ds}_{split}.jsonl"
            if not p.exists():
                continue
            for t in load_texts(p):
                ids = tok.encode(t, add_special_tokens=True)
                all_lens.append(len(ids))
        if not all_lens:
            continue
        arr = np.asarray(all_lens, dtype=np.int64)
        out[ds] = {
            "num_samples": int(len(arr)),
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 1),
            "p95": round(float(np.percentile(arr, 95)), 1),
            "p99": round(float(np.percentile(arr, 99)), 1),
            "max": int(arr.max()),
            "pct_le_256": round(float(np.mean(arr <= 256) * 100.0), 2),
        }
        print(f"{ds:10s}: n={out[ds]['num_samples']:6d} | p95={out[ds]['p95']:5.1f} | p99={out[ds]['p99']:5.1f} | max={out[ds]['max']:4d} | <=256: {out[ds]['pct_le_256']:.2f}%")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"backbone": args.backbone, "datasets": out}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
