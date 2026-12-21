"""Download and standardize ViHSD, ViCTSD, and UIT-VSFC into unified JSONL format,
and optionally pre-generate fixed adversarial test splits for reproducible evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.transforms.vi_adversarial import ViAdversarialTransformer

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "vihsd": {
        "hf_repo": "uitnlp/vihsd",
        "text_cols": ["free_text", "text", "comment", "Comment"],
        "label_cols": ["label_id", "label", "Label"],
        "num_labels": 3,
        "split_map": {"train": "train", "validation": "dev", "dev": "dev", "test": "test"},
    },
    "victsd": {
        "hf_repo": "tarudesu/ViCTSD",
        "text_cols": ["Comment", "comment", "text"],
        "label_cols": ["Toxicity", "toxicity", "label"],
        "num_labels": 2,
        "split_map": {"train": "train", "validation": "dev", "valid": "dev", "dev": "dev", "test": "test"},
    },
    "uit_vsfc": {
        "hf_repo": "uitnlp/vietnamese_students_feedback",
        "text_cols": ["sentence", "text"],
        "label_cols": ["sentiment", "label"],
        "num_labels": 3,
        "split_map": {"train": "train", "validation": "dev", "dev": "dev", "test": "test"},
    },
}


def _pick_col(row: Dict[str, Any], candidates: List[str]) -> Optional[Any]:
    for col in candidates:
        if col in row and row[col] is not None:
            return row[col]
    return None


def _clean_text(raw: Any) -> str:
    if raw is None:
        return ""
    return " ".join(str(raw).strip().split())


def _parse_label(raw: Any) -> Optional[int]:
    if raw is None or str(raw).strip() == "" or str(raw).lower() == "nan":
        return None
    try:
        return int(float(raw))
    except (ValueError, TypeError):
        return None


def _standardize_rows(
    rows: Iterable[Dict[str, Any]],
    dataset_name: str,
    split_name: str,
    spec: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Counter]:
    records: List[Dict[str, Any]] = []
    counts: Counter = Counter()

    for idx, row in enumerate(rows):
        text = _clean_text(_pick_col(row, spec["text_cols"]))
        label = _parse_label(_pick_col(row, spec["label_cols"]))
        if not text or label is None:
            continue
        records.append(
            {
                "id": f"{dataset_name}_{split_name}_{idx}",
                "text": text,
                "label": label,
                "evidence": [],
            }
        )
        counts[label] += 1

    return records, counts


def _write_jsonl(records: List[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for rec in records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_from_local_csv(local_dir: Path, dataset_name: str) -> Dict[str, List[Dict[str, Any]]]:
    """Fallback loader when CSV files are downloaded manually into local_dir."""
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for csv_file in sorted(local_dir.glob("*.csv")):
        stem = csv_file.stem.lower()
        if "train" in stem:
            split_key = "train"
        elif "dev" in stem or "val" in stem:
            split_key = "dev"
        elif "test" in stem:
            split_key = "test"
        else:
            continue
        with open(csv_file, "r", encoding="utf-8-sig", newline="") as fin:
            splits[split_key] = list(csv.DictReader(fin))
    if not splits:
        raise FileNotFoundError(f"No train/dev/test CSV files found in {local_dir} for {dataset_name}")
    return splits


def _load_uit_vsfc_direct() -> Dict[str, List[Dict[str, Any]]]:
    """Direct loader for UIT-VSFC when `datasets` disables dataset scripts."""
    import urllib.request

    urls = {
        "train": (
            "https://drive.google.com/uc?id=1nzak5OkrheRV1ltOGCXkT671bmjODLhP&export=download",
            "https://drive.google.com/uc?id=1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv&export=download",
        ),
        "validation": (
            "https://drive.google.com/uc?id=1sMJSR3oRfPc3fe1gK-V3W5F24tov_517&export=download",
            "https://drive.google.com/uc?id=1GiY1AOp41dLXIIkgES4422AuDwmbUseL&export=download",
        ),
        "test": (
            "https://drive.google.com/uc?id=1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n&export=download",
            "https://drive.google.com/uc?id=1vkQS5gI0is4ACU58-AbWusnemw7KZNfO&export=download",
        ),
    }
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, (sent_url, label_url) in urls.items():
        sents = urllib.request.urlopen(sent_url, timeout=30).read().decode("utf-8").splitlines()
        labels = urllib.request.urlopen(label_url, timeout=30).read().decode("utf-8").splitlines()
        splits[split_name] = [
            {"sentence": s, "sentiment": l}
            for s, l in zip(sents, labels)
        ]
    return splits


def prepare_one_dataset(
    dataset_name: str,
    out_dir: Path,
    local_dir: Optional[Path] = None,
) -> Path:
    from datasets import load_dataset

    spec = DATASET_SPECS[dataset_name]
    print(f"\n=== Preparing dataset: {dataset_name} ===")

    if local_dir is not None:
        raw_splits = _load_from_local_csv(local_dir, dataset_name)
    else:
        repo_id = spec["hf_repo"]
        print(f"Loading from HuggingFace: {repo_id}")
        try:
            ds = load_dataset(repo_id)
            raw_splits = {k: ds[k] for k in ds.keys()}
        except RuntimeError as exc:
            if dataset_name == "uit_vsfc" and "Dataset scripts are no longer supported" in str(exc):
                print("Dataset script unsupported in datasets>=4; falling back to direct UIT-VSFC download...")
                raw_splits = _load_uit_vsfc_direct()
            else:
                raise

    test_out_path = out_dir / f"{dataset_name}_test.jsonl"
    for raw_split, rows in raw_splits.items():
        std_split = spec["split_map"].get(raw_split.lower())
        if std_split is None:
            continue
        records, counts = _standardize_rows(rows, dataset_name, std_split, spec)
        out_path = out_dir / f"{dataset_name}_{std_split}.jsonl"
        _write_jsonl(records, out_path)
        dist_str = ", ".join(f"class_{k}={v}" for k, v in sorted(counts.items()))
        print(f"  [{std_split:5s}] {len(records):6d} samples ({dist_str}) -> {out_path}")

    return test_out_path


def build_fixed_adversarial_tests(
    test_jsonl: Path,
    dataset_name: str,
    adv_dir: Path,
    severities: List[int],
    base_seed: int = 42,
    profile: str = "test",
) -> None:
    if not test_jsonl.exists():
        print(f"Skipping adv test build: {test_jsonl} not found.")
        return

    with open(test_jsonl, "r", encoding="utf-8") as fin:
        clean_rows = [json.loads(line) for line in fin if line.strip()]

    print(f"Generating fixed adversarial test splits for {dataset_name} ({len(clean_rows)} samples, profile={profile})...")
    for m_idx, method in enumerate(ViAdversarialTransformer.METHODS):
        for sev in severities:
            seed = base_seed + m_idx * 10 + sev
            transformer = ViAdversarialTransformer(seed=seed, profile=profile)
            out_path = adv_dir / f"{dataset_name}_test_{method}_s{sev}.jsonl"
            adv_records: List[Dict[str, Any]] = []

            for item in clean_rows:
                res = transformer.transform_aligned(
                    item["text"],
                    evidence_spans=item.get("evidence", []),
                    method=method,
                    severity=sev,
                )
                rec = dict(item)
                rec["adv_text"] = res.adv_text
                rec["clean_words"] = res.clean_words
                rec["adv_words"] = res.adv_words
                rec["adv_evidence"] = res.aligned_evidence_spans
                rec["transform_method"] = method
                rec["severity"] = sev
                adv_records.append(rec)

            _write_jsonl(adv_records, out_path)
    print(f"  Saved {len(ViAdversarialTransformer.METHODS) * len(severities)} fixed splits -> {adv_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare standardized Vietnamese NLP datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["uit_vsfc"],
        choices=list(DATASET_SPECS.keys()),
        help="Datasets to download and prepare.",
    )
    parser.add_argument("--out_dir", type=str, default="data/raw")
    parser.add_argument("--adv_dir", type=str, default="data/adv")
    parser.add_argument("--local_dir", type=str, default=None, help="Optional folder with local CSVs (for 1 dataset).")
    parser.add_argument("--build_adv_tests", action="store_true", help="Pre-generate fixed adv test splits.")
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--profile", type=str, default="test", choices=["all", "train", "test"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    adv_dir = Path(args.adv_dir)
    local_dir = Path(args.local_dir) if args.local_dir else None

    for ds_name in args.datasets:
        test_path = prepare_one_dataset(ds_name, out_dir=out_dir, local_dir=local_dir)
        if args.build_adv_tests:
            build_fixed_adversarial_tests(
                test_jsonl=test_path,
                dataset_name=ds_name,
                adv_dir=adv_dir,
                severities=args.severities,
                base_seed=args.seed,
                profile=args.profile,
            )


if __name__ == "__main__":
    main()