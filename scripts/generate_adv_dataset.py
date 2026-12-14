"""CLI script to generate Vietnamese adversarial benchmark splits (.jsonl) from any clean JSONL dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.transforms.vi_adversarial import ViAdversarialTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Vietnamese adversarial linguistic benchmark.")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL with {'text', 'label', optional 'evidence'}")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL path")
    parser.add_argument("--method", type=str, default="compound_attack")
    parser.add_argument("--severity", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    transformer = ViAdversarialTransformer(seed=args.seed)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            evid = item.get("evidence", [])
            adv_text, adv_evid = transformer.transform_with_evidence_alignment(
                item["text"], evid, method=args.method, severity=args.severity
            )
            out_rec = dict(item)
            out_rec["adv_text"] = adv_text
            out_rec["adv_evidence"] = adv_evid
            out_rec["transform_method"] = args.method
            out_rec["severity"] = args.severity
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            count += 1

    print(f"Generated {count} adversarial samples -> {out_path}")


if __name__ == "__main__":
    main()
