#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs results_paper_ready
exec > >(tee -a logs/ec2_package_b.log) 2>&1

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
if [ -d "$HOME/thuan_workspace/hf_cache" ]; then
  export HF_HOME="$HOME/thuan_workspace/hf_cache"
fi
if [ -f "$HOME/.hf_token" ]; then
  export HF_TOKEN="$(cat "$HOME/.hf_token")"
fi

echo "=== ViAdv-NLP Package B EC2 Runner Started: $(date) ==="

# ------------------------------------------------------------------------------
# Step 0: Preflight CLI Validation
# ------------------------------------------------------------------------------
if [ ! -f "logs/.done_pkgb_step0" ]; then
  echo ">>> [PkgB Step 0] Running preflight CLI validation"
  python scripts/preflight_ec2_check.py --sh_path scripts/run_ec2_package_b.sh
  touch logs/.done_pkgb_step0
else
  echo ">>> [PkgB Step 0] Skipped"
fi

# ------------------------------------------------------------------------------
# Step 1: Evaluate AdvTrain + RuleNorm on Existing Checkpoints
# ------------------------------------------------------------------------------
if [ ! -f "logs/.done_pkgb_step1" ]; then
  echo ">>> [PkgB Step 1] Evaluating AdvTrain + RuleNorm on ViHSD (3 seeds), ViCTSD, UIT-VSFC"
  for ITEM in \
    "vihsd:0:runs/vihsd/phobert_adv_train_s42:64" \
    "vihsd:0:runs/vihsd/phobert_adv_train_s123:64" \
    "vihsd:0:runs/vihsd/phobert_adv_train_s2026:64" \
    "victsd:0:runs/victsd/phobert_adv_train_s42:64" \
    "uit_vsfc:1:runs/uit_vsfc/phobert_adv_train_s42:64"; do
    IFS=":" read -r DS CL CKPT BS <<< "${ITEM}"
    if [ -d "${CKPT}" ] && [ ! -f "${CKPT}/eval_results_rulenorm.json" ]; then
      python scripts/eval.py \
        --checkpoint_dir "${CKPT}" \
        --clean_test "data/raw/${DS}_test.jsonl" \
        --adv_dir data/adv \
        --dataset_name "${DS}" \
        --severities 1 2 3 \
        --clean_label "${CL}" \
        --apply_text_norm \
        --eval_faithfulness --faithfulness_samples 300 \
        --measure_latency \
        --batch_size "${BS}" \
        --output_json "${CKPT}/eval_results_rulenorm.json"
    fi
  done
  touch logs/.done_pkgb_step1
else
  echo ">>> [PkgB Step 1] Skipped"
fi

# ------------------------------------------------------------------------------
# Step 2: Pooling-Only Ablation (alpha=0, beta=0, gamma=0) on ViHSD s42
# ------------------------------------------------------------------------------
POOL_DIR="runs/vihsd/ablation_pooling_only_s42"
if [ ! -f "logs/.done_pkgb_step2" ]; then
  echo ">>> [PkgB Step 2] Training & evaluating Pooling-Only ablation (alpha=beta=gamma=0)"
  if [ ! -f "${POOL_DIR}/train_history.json" ]; then
    python scripts/train.py \
      --train_path data/raw/vihsd_train.jsonl \
      --dev_path data/raw/vihsd_dev.jsonl \
      --output_dir "${POOL_DIR}" \
      --mode evidence_robust \
      --backbone vinai/phobert-base-v2 \
      --num_labels 3 \
      --epochs 5 --batch_size 32 --precision bf16 \
      --transform_profile train \
      --alpha 0.0 --beta 0.0 --gamma 0.0 \
      --use_class_weights \
      --num_workers 4 \
      --seed 42
  fi
  if [ ! -f "${POOL_DIR}/eval_results.json" ]; then
    python scripts/eval.py \
      --checkpoint_dir "${POOL_DIR}" \
      --clean_test data/raw/vihsd_test.jsonl \
      --adv_dir data/adv \
      --dataset_name vihsd \
      --severities 1 2 3 \
      --clean_label 0 \
      --eval_faithfulness --faithfulness_samples 300 \
      --measure_latency \
      --batch_size 64
  fi
  touch logs/.done_pkgb_step2
else
  echo ">>> [PkgB Step 2] Skipped"
fi

# ------------------------------------------------------------------------------
# Step 3: Cross-Backbone AdvTrain (XLM-R & ViSoBERT s42) + RuleNorm on ViHSD
# ------------------------------------------------------------------------------
if [ ! -f "logs/.done_pkgb_step3" ]; then
  echo ">>> [PkgB Step 3] Training & evaluating AdvTrain on XLM-R and ViSoBERT (ViHSD s42)"
  for BB_PAIR in \
    "xlm-roberta-base:runs/vihsd/xlmr_adv_train_s42" \
    "uitnlp/visobert:runs/vihsd/visobert_adv_train_s42"; do
    IFS=":" read -r BB OUT_DIR <<< "${BB_PAIR}"
    if [ ! -f "${OUT_DIR}/train_history.json" ]; then
      python scripts/train.py \
        --train_path data/raw/vihsd_train.jsonl \
        --dev_path data/raw/vihsd_dev.jsonl \
        --output_dir "${OUT_DIR}" \
        --mode adv_train \
        --backbone "${BB}" \
        --num_labels 3 \
        --epochs 5 --batch_size 32 --precision bf16 \
        --transform_profile train \
        --use_class_weights \
        --num_workers 4 \
        --seed 42
    fi
    if [ ! -f "${OUT_DIR}/eval_results.json" ]; then
      python scripts/eval.py \
        --checkpoint_dir "${OUT_DIR}" \
        --clean_test data/raw/vihsd_test.jsonl \
        --adv_dir data/adv \
        --dataset_name vihsd \
        --severities 1 2 3 \
        --clean_label 0 \
        --measure_latency \
        --batch_size 64
    fi
    if [ ! -f "${OUT_DIR}/eval_results_rulenorm.json" ]; then
      python scripts/eval.py \
        --checkpoint_dir "${OUT_DIR}" \
        --clean_test data/raw/vihsd_test.jsonl \
        --adv_dir data/adv \
        --dataset_name vihsd \
        --severities 1 2 3 \
        --clean_label 0 \
        --apply_text_norm \
        --measure_latency \
        --batch_size 64 \
        --output_json "${OUT_DIR}/eval_results_rulenorm.json"
    fi
  done
  touch logs/.done_pkgb_step3
else
  echo ">>> [PkgB Step 3] Skipped"
fi

# ------------------------------------------------------------------------------
# Step 4: Seed-2026 Re-training with min_checkpoint_epoch=2 (non-overwriting)
# ------------------------------------------------------------------------------
S2026_DIR="runs/vihsd/phobert_evidence_robust_s2026_minep2"
if [ ! -f "logs/.done_pkgb_step4" ]; then
  echo ">>> [PkgB Step 4] Training & evaluating phobert_evidence_robust_s2026_minep2"
  if [ ! -f "${S2026_DIR}/train_history.json" ]; then
    python scripts/train.py \
      --train_path data/raw/vihsd_train.jsonl \
      --dev_path data/raw/vihsd_dev.jsonl \
      --output_dir "${S2026_DIR}" \
      --mode evidence_robust \
      --backbone vinai/phobert-base-v2 \
      --num_labels 3 \
      --epochs 5 --batch_size 32 --precision bf16 \
      --transform_profile train \
      --min_checkpoint_epoch 2 \
      --use_class_weights \
      --num_workers 4 \
      --seed 2026
  fi
  if [ ! -f "${S2026_DIR}/eval_results.json" ]; then
    python scripts/eval.py \
      --checkpoint_dir "${S2026_DIR}" \
      --clean_test data/raw/vihsd_test.jsonl \
      --adv_dir data/adv \
      --dataset_name vihsd \
      --severities 1 2 3 \
      --clean_label 0 \
      --eval_faithfulness --faithfulness_samples 300 \
      --measure_latency \
      --batch_size 64
  fi
  if [ ! -f "${S2026_DIR}/eval_results_rulenorm.json" ]; then
    python scripts/eval.py \
      --checkpoint_dir "${S2026_DIR}" \
      --clean_test data/raw/vihsd_test.jsonl \
      --adv_dir data/adv \
      --dataset_name vihsd \
      --severities 1 2 3 \
      --clean_label 0 \
      --apply_text_norm \
      --eval_faithfulness --faithfulness_samples 300 \
      --measure_latency \
      --batch_size 64 \
      --output_json "${S2026_DIR}/eval_results_rulenorm.json"
  fi
  touch logs/.done_pkgb_step4
else
  echo ">>> [PkgB Step 4] Skipped"
fi

# ------------------------------------------------------------------------------
# Step 5: Package B Extras + Matched-500 + Natural Noisy + Build Paper Artifacts
# ------------------------------------------------------------------------------
if [ ! -f "logs/.done_pkgb_step5" ]; then
  echo ">>> [PkgB Step 5] Running Package B extras, Matched-500, Natural Noisy, and Paper Artifacts"
  python scripts/eval_package_b_extras.py \
    --runs_dir runs \
    --clean_test data/raw/vihsd_test.jsonl \
    --adv_dir data/adv \
    --outspec_dir data/adv_unseen_obf \
    --out_dir results_paper_ready \
    --batch_size 64 \
    --bootstrap_resamples 10000 \
    --seed 42 \
    --run_all

  python scripts/eval_rq4_matched500.py \
    --runs_dir runs/vihsd \
    --clean_test data/raw/vihsd_test.jsonl \
    --n_samples 500 \
    --bootstrap_resamples 10000 \
    --seed 42 \
    --out_dir results_paper_ready

  python scripts/eval_natural_noisy_subset.py \
    --runs_dir runs/vihsd \
    --clean_test data/raw/vihsd_test.jsonl \
    --bootstrap_resamples 10000 \
    --seed 42 \
    --out_dir results_paper_ready

  python scripts/build_paper_artifacts.py \
    --runs_dir runs \
    --data_dir data \
    --out_dir results_paper_ready \
    --gold_iou_dir results_paper_ready/gold_iou \
    --bootstrap_resamples 10000 \
    --seed 42

  python scripts/aggregate_results.py \
    --runs_dir runs \
    --out_csv runs/summary_table.csv \
    --out_md runs/summary_table.md

  rm -f results_paper_ready_v4.zip
  python -c "
from pathlib import Path
import zipfile

out_zip = Path('results_paper_ready_v4.zip')
exclude_exts = {'.pt', '.bin', '.safetensors'}
include_roots = [Path('results_paper_ready'), Path('data/adv_unseen_obf'), Path('logs')]

with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for r in include_roots:
        if r.exists():
            for p in sorted(r.rglob('*')):
                if p.is_file() and p.suffix.lower() not in exclude_exts:
                    zf.write(p, p.as_posix())
    for extra in (Path('runs/summary_table.csv'), Path('runs/summary_table.md')):
        if extra.exists():
            zf.write(extra, extra.as_posix())
    for p in sorted(Path('runs').rglob('*')):
        if p.is_file() and p.suffix.lower() in {'.json', '.csv'} and p.suffix.lower() not in exclude_exts:
            zf.write(p, p.as_posix())
print(f'Created {out_zip} ({out_zip.stat().st_size / 1e6:.2f} MB)')
"
  touch logs/.done_pkgb_step5
else
  echo ">>> [PkgB Step 5] Skipped"
fi

echo "=== ViAdv-NLP Package B EC2 Runner Finished: $(date) ==="
