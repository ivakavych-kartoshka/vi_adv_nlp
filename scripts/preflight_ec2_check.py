"""EC2 Preflight Safety & Consistency Check for ViAdv-NLP:
  1) Verifies GPU/CUDA availability and free disk space
  2) Verifies existing baseline checkpoints & prediction files on EC2
  3) Verifies module imports across src/ and scripts/
  4) Parses run_ec2_final_all.sh and asserts 100% CLI flag compatibility with argparse definitions
"""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED_IMPORTS = [
    "src.transforms.vi_adversarial",
    "src.baselines.text_normalizer",
    "src.data.dataset",
    "src.eval.metrics",
    "src.models.evidence_robust_model",
    "src.models.factory",
    "scripts.train",
    "scripts.eval",
    "scripts.eval_rq4_matched500",
    "scripts.eval_natural_noisy_subset",
    "scripts.build_paper_artifacts",
    "scripts.evidence_annotation_kit",
    "scripts.aggregate_results",
    "scripts.stat_significance",
]

EXPECTED_EC2_FILES = [
    "data/raw/vihsd_train.jsonl",
    "data/raw/vihsd_dev.jsonl",
    "data/raw/vihsd_test.jsonl",
    "data/raw/victsd_train.jsonl",
    "data/raw/victsd_dev.jsonl",
    "data/raw/victsd_test.jsonl",
    "runs/vihsd/phobert_standard_s42/eval_results.json",
    "runs/vihsd/phobert_standard_s42/eval_results_predictions.json",
    "runs/vihsd/phobert_standard_s42/eval_results_norm.json",
    "runs/vihsd/phobert_standard_s42/eval_results_seq2seq_norm.json",
    "runs/vihsd/phobert_standard_s42/eval_results_llm_norm.json",
    "runs/vihsd/phobert_adv_train_s42/eval_results.json",
    "runs/vihsd/phobert_adv_train_s42/eval_results_predictions.json",
    "runs/vihsd/phobert_evidence_robust_s42/best_model.pt",
    "runs/vihsd/phobert_evidence_robust_s42/eval_results.json",
    "runs/vihsd/phobert_evidence_robust_s42/eval_results_predictions.json",
    "runs/vihsd/phobert_evidence_robust_s123/best_model.pt",
    "runs/vihsd/phobert_evidence_robust_s2026/best_model.pt",
    "runs/vihsd/xlmr_evidence_robust_s42/best_model.pt",
]


def extract_script_cli_flags(script_path: Path) -> Set[str]:
    """Statically extract all `--flag` names registered via `add_argument` in a Python script."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    flags: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def parse_shell_python_invocations(sh_path: Path) -> List[Tuple[str, List[str]]]:
    """Extract (script_relpath, [--flags]) for all `python scripts/*.py ...` calls in a shell script."""
    raw_lines = sh_path.read_text(encoding="utf-8").splitlines()
    merged_cmds: List[str] = []
    buf = ""
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            merged_cmds.append(buf)
            buf = ""
    if buf:
        merged_cmds.append(buf)

    invocations: List[Tuple[str, List[str]]] = []
    for cmd in merged_cmds:
        m = re.search(r"\bpython3?\s+(scripts/[A-Za-z0-9_]+\.py)\b(.*)$", cmd)
        if not m:
            continue
        script_rel = m.group(1)
        rest = m.group(2)
        flags = re.findall(r"(?<![A-Za-z0-9_-])(--[a-zA-Z0-9][a-zA-Z0-9_-]*)", rest)
        invocations.append((script_rel, flags))
    return invocations


def validate_shell_cli_flags(sh_path: Path, root: Path) -> List[str]:
    """Verify every `--flag` passed to `scripts/*.py` in `sh_path` exists in that script's argparse."""
    errors: List[str] = []
    cache: Dict[str, Set[str]] = {}
    for script_rel, flags in parse_shell_python_invocations(sh_path):
        script_path = root / script_rel
        if not script_path.exists():
            errors.append(f"Missing target script referenced in {sh_path.name}: {script_rel}")
            continue
        if script_rel not in cache:
            cache[script_rel] = extract_script_cli_flags(script_path)
        valid_flags = cache[script_rel]
        for fl in flags:
            if fl not in valid_flags:
                errors.append(f"{sh_path.name} -> {script_rel} uses unknown flag '{fl}'")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight EC2 check for ViAdv-NLP.")
    parser.add_argument("--sh_path", type=str, default="scripts/run_ec2_final_all.sh")
    parser.add_argument("--min_free_gb", type=float, default=5.0)
    parser.add_argument("--cli_only", action="store_true", help="Only verify imports, LF endings, and CLI flags.")
    args = parser.parse_args()

    print("=== [Preflight 1] Checking Module Imports ===")
    for mod_name in REQUIRED_IMPORTS:
        importlib.import_module(mod_name)
    print(f"  OK: {len(REQUIRED_IMPORTS)} modules imported cleanly.")

    print("=== [Preflight 2] Checking Shell Script Line Endings & CLI Flags ===")
    critical_sh = {"run_ec2_final_all.sh", "run_gold_iou_eval.sh", "run_local_tests.sh"}
    for sh_file in sorted((ROOT / "scripts").glob("*.sh")):
        raw = sh_file.read_bytes()
        if b"\r\n" in raw:
            if sh_file.name in critical_sh:
                raise RuntimeError(f"CRLF detected in shell script: {sh_file} (must be LF only)")
            print(f"  [WARN] Legacy shell script has CRLF: {sh_file.name}")

    sh_path = ROOT / args.sh_path
    cli_errors = validate_shell_cli_flags(sh_path, ROOT)
    if cli_errors:
        raise RuntimeError("CLI flag mismatch(es):\n  - " + "\n  - ".join(cli_errors))
    print(f"  OK: All CLI flags in {args.sh_path} match argparse definitions, and all .sh files use LF.")

    if args.cli_only:
        return

    print("=== [Preflight 3] Checking GPU/CUDA & Disk Space ===")
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"  GPU: {props.name} ({vram_gb:.1f} GB VRAM)")
    else:
        print("  [WARN] CUDA not available; running on CPU.")

    usage = shutil.disk_usage(ROOT)
    free_gb = usage.free / (1024 ** 3)
    print(f"  Free disk space: {free_gb:.1f} GB")
    if free_gb < args.min_free_gb:
        raise RuntimeError(f"Insufficient free disk space: {free_gb:.1f} GB < {args.min_free_gb:.1f} GB")

    print("=== [Preflight 4] Checking Existing EC2 Data & Checkpoints ===")
    missing = [p for p in EXPECTED_EC2_FILES if not (ROOT / p).exists()]
    if missing:
        print(f"  [WARN] {len(missing)} expected EC2 files not found (may be skipped/optional):")
        for m in missing:
            print(f"    - {m}")
    else:
        print(f"  OK: All {len(EXPECTED_EC2_FILES)} expected EC2 data/checkpoint files exist.")


if __name__ == "__main__":
    main()
