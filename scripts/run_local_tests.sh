#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Checking Python syntax (py_compile) ==="
python -m py_compile \
  src/transforms/vi_adversarial.py \
  src/data/dataset.py \
  src/eval/metrics.py \
  scripts/train.py \
  scripts/eval.py \
  scripts/eval_llm_baseline.py \
  scripts/aggregate_results.py \
  scripts/evidence_annotation_kit.py \
  scripts/eval_rq4_matched500.py \
  scripts/eval_natural_noisy_subset.py \
  scripts/build_paper_artifacts.py \
  scripts/preflight_ec2_check.py \
  tests/test_final_pipeline.py

echo "=== [2/4] Checking LF line endings on patch .sh files ==="
python -c "
from pathlib import Path
targets = ['run_ec2_final_all.sh', 'run_gold_iou_eval.sh', 'run_local_tests.sh']
bad = [n for n in targets if b'\r\n' in (Path('scripts') / n).read_bytes()]
assert not bad, f'CRLF detected in: {bad}'
print('All patch shell scripts use LF line endings.')
"

echo "=== [3/4] Running preflight CLI flag & import check (--cli_only) ==="
python scripts/preflight_ec2_check.py --sh_path scripts/run_ec2_final_all.sh --cli_only

echo "=== [4/4] Running local CPU unit tests (unittest) ==="
python -m unittest tests/test_final_pipeline.py -v

echo "=== ALL LOCAL TESTS PASSED ==="
