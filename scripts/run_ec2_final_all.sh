#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs results_paper_ready
exec > >(tee -a logs/ec2_fix_final.log) 2>&1

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false

echo "=== ViAdv-NLP Final EC2 Patch Pipeline Started: $(date) ==="

# ------------------------------------------------------------------------------
# Step 0: Preflight Check
# ------------------------------------------------------------------------------
if [ ! -f "logs/.done_step0" ]; then
  echo ">>> [Step 0] Running preflight_ec2_check.py"
  python scripts/preflight_ec2_check.py --sh_path scripts/run_ec2_final_all.sh
  touch logs/.done_step0
else
  echo ">>> [Step 0] Skipped (logs/.done_step0 exists)"
fi

# ------------------------------------------------------------------------------
# Step 1: ViDeBERTa fp32 Smoke-Test (40 steps, auto-fallback lr=5e-6 or bs=8x2)
# ------------------------------------------------------------------------------
VID_LR="1e-5"
VID_BS=16
VID_GA=1
if [ -f "logs/videberta_hparams.env" ]; then
  source logs/videberta_hparams.env
fi

if [ ! -f "logs/.done_step1" ]; then
  echo ">>> [Step 1] ViDeBERTa fp32 smoke-test (40 steps)"
  rm -rf runs/_smoke/videberta_fp32_test
  if python scripts/train.py \
    --train_path data/raw/vihsd_train.jsonl \
    --dev_path data/raw/vihsd_dev.jsonl \
    --output_dir runs/_smoke/videberta_fp32_test \
    --mode evidence_robust \
    --backbone Fsoft-AIC/videberta-base \
    --num_labels 3 \
    --epochs 1 --max_steps 40 \
    --batch_size 16 --grad_accum 1 --lr 1e-5 \
    --precision fp32 --use_class_weights --seed 42; then
    VID_LR="1e-5"; VID_BS=16; VID_GA=1
  else
    echo "[WARN] Smoke-test lr=1e-5 bs=16 failed; trying fallback lr=5e-6, bs=8, grad_accum=2"
    rm -rf runs/_smoke/videberta_fp32_test
    python scripts/train.py \
      --train_path data/raw/vihsd_train.jsonl \
      --dev_path data/raw/vihsd_dev.jsonl \
      --output_dir runs/_smoke/videberta_fp32_test \
      --mode evidence_robust \
      --backbone Fsoft-AIC/videberta-base \
      --num_labels 3 \
      --epochs 1 --max_steps 40 \
      --batch_size 8 --grad_accum 2 --lr 5e-6 \
      --precision fp32 --use_class_weights --seed 42
    VID_LR="5e-6"; VID_BS=8; VID_GA=2
  fi
  printf 'VID_LR="%s"\nVID_BS=%s\nVID_GA=%s\n' "${VID_LR}" "${VID_BS}" "${VID_GA}" > logs/videberta_hparams.env
  touch logs/.done_step1
else
  echo ">>> [Step 1] Skipped (logs/.done_step1 exists)"
fi

# ------------------------------------------------------------------------------
# Step 2: Train + Eval 4 ViDeBERTa fp32 Runs (ViHSD & ViCTSD, standard & evidence_robust)
# ------------------------------------------------------------------------------
run_videberta_fp32 () {
  local DS=$1
  local NL=$2
  local CL=$3
  local MODE=$4
  local OUT_DIR="runs/${DS}/videberta_${MODE}_fp32_s42"

  if [ -f "${OUT_DIR}/eval_results.json" ]; then
    echo ">>> Skipping completed ViDeBERTa fp32 run: ${OUT_DIR}"
    return 0
  fi

  if [ ! -f "${OUT_DIR}/train_history.json" ]; then
    if ! python scripts/train.py \
      --train_path "data/raw/${DS}_train.jsonl" \
      --dev_path "data/raw/${DS}_dev.jsonl" \
      --output_dir "${OUT_DIR}" \
      --mode "${MODE}" \
      --backbone "Fsoft-AIC/videberta-base" \
      --num_labels "${NL}" \
      --epochs 5 \
      --batch_size "${VID_BS}" --grad_accum "${VID_GA}" \
      --lr "${VID_LR}" \
      --precision fp32 \
      --transform_profile train \
      --use_class_weights \
      --num_workers 4 \
      --seed 42; then
      echo "[WARN] Retrying ${OUT_DIR} with batch_size=8 grad_accum=2"
      python scripts/train.py \
        --train_path "data/raw/${DS}_train.jsonl" \
        --dev_path "data/raw/${DS}_dev.jsonl" \
        --output_dir "${OUT_DIR}" \
        --mode "${MODE}" \
        --backbone "Fsoft-AIC/videberta-base" \
        --num_labels "${NL}" \
        --epochs 5 \
        --batch_size 8 --grad_accum 2 \
        --lr "${VID_LR}" \
        --precision fp32 \
        --transform_profile train \
        --use_class_weights \
        --num_workers 4 \
        --seed 42
    fi
  fi

  python scripts/eval.py \
    --checkpoint_dir "${OUT_DIR}" \
    --clean_test "data/raw/${DS}_test.jsonl" \
    --adv_dir "data/adv" \
    --dataset_name "${DS}" \
    --severities 1 2 3 \
    --clean_label "${CL}" \
    --eval_faithfulness --faithfulness_samples 300 \
    --measure_latency \
    --batch_size 16
}

if [ ! -f "logs/.done_step2" ]; then
  echo ">>> [Step 2] Running 4 ViDeBERTa fp32 runs (LR=${VID_LR}, BS=${VID_BS}x${VID_GA})"
  run_videberta_fp32 "vihsd"  3 0 "standard"
  run_videberta_fp32 "vihsd"  3 0 "evidence_robust"
  run_videberta_fp32 "victsd" 2 0 "standard"
  run_videberta_fp32 "victsd" 2 0 "evidence_robust"
  touch logs/.done_step2
else
  echo ">>> [Step 2] Skipped (logs/.done_step2 exists)"
fi

# ------------------------------------------------------------------------------
# Step 3: Train + Eval Strict Holdout Obfuscation (s42)
# ------------------------------------------------------------------------------
STRICT_DIR="runs/vihsd/unseen_holdout_obfuscation_strict_s42"
if [ ! -f "logs/.done_step3" ]; then
  echo ">>> [Step 3] Running unseen_holdout_obfuscation_strict_s42"
  if [ ! -f "${STRICT_DIR}/train_history.json" ]; then
    python scripts/train.py \
      --train_path data/raw/vihsd_train.jsonl \
      --dev_path data/raw/vihsd_dev.jsonl \
      --output_dir "${STRICT_DIR}" \
      --mode evidence_robust \
      --backbone vinai/phobert-base-v2 \
      --num_labels 3 \
      --epochs 5 --batch_size 32 --precision bf16 \
      --transform_profile train \
      --holdout_transform obfuscation_leetspeak \
      --strict_holdout \
      --use_class_weights \
      --num_workers 4 \
      --seed 42
  fi
  if [ ! -f "${STRICT_DIR}/eval_results.json" ]; then
    python scripts/eval.py \
      --checkpoint_dir "${STRICT_DIR}" \
      --clean_test data/raw/vihsd_test.jsonl \
      --adv_dir data/adv \
      --dataset_name vihsd \
      --severities 1 2 3 \
      --clean_label 0 \
      --eval_faithfulness --faithfulness_samples 300 \
      --measure_latency \
      --batch_size 64
  fi
  touch logs/.done_step3
else
  echo ">>> [Step 3] Skipped (logs/.done_step3 exists)"
fi

# ------------------------------------------------------------------------------
# Step 4: Eval EvidRobust + RuleNorm (non-overwriting) & End-to-End Latency
# ------------------------------------------------------------------------------
if [ ! -f "logs/.done_step4" ]; then
  echo ">>> [Step 4] Evaluating EvidRobust + RuleNorm across 5 checkpoints"
  for CKPT_PAIR in \
    "runs/vihsd/phobert_evidence_robust_s42:64" \
    "runs/vihsd/phobert_evidence_robust_s123:64" \
    "runs/vihsd/phobert_evidence_robust_s2026:64" \
    "runs/vihsd/xlmr_evidence_robust_s42:64" \
    "runs/vihsd/videberta_evidence_robust_fp32_s42:16"; do
    IFS=":" read -r CKPT BS <<< "${CKPT_PAIR}"
    if [ -d "${CKPT}" ] && [ ! -f "${CKPT}/eval_results_rulenorm.json" ]; then
      python scripts/eval.py \
        --checkpoint_dir "${CKPT}" \
        --clean_test data/raw/vihsd_test.jsonl \
        --adv_dir data/adv \
        --dataset_name vihsd \
        --severities 1 2 3 \
        --clean_label 0 \
        --apply_text_norm \
        --eval_faithfulness --faithfulness_samples 300 \
        --measure_latency \
        --batch_size "${BS}" \
        --output_json "${CKPT}/eval_results_rulenorm.json"
    fi
  done
  touch logs/.done_step4
else
  echo ">>> [Step 4] Skipped (logs/.done_step4 exists)"
fi

# ------------------------------------------------------------------------------
# Step 5: RQ4 Matched-500, Natural Noisy Subset, and Paper Artifacts
# ------------------------------------------------------------------------------
if [ ! -f "logs/.done_step5" ]; then
  echo ">>> [Step 5] Running Matched-500, Natural Noisy Subset, and build_paper_artifacts.py"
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
    --bootstrap_resamples 10000 \
    --seed 42
  touch logs/.done_step5
else
  echo ">>> [Step 5] Skipped (logs/.done_step5 exists)"
fi

# ------------------------------------------------------------------------------
# Step 6: Package results_paper_ready_v2.zip (excluding heavy weights)
# ------------------------------------------------------------------------------
echo ">>> [Step 6] Packaging results_paper_ready_v2.zip"
python -c "
import zipfile
from pathlib import Path

out_zip = Path('results_paper_ready_v2.zip')
exclude_exts = {'.pt', '.bin', '.safetensors'}
include_roots = [Path('results_paper_ready'), Path('logs')]

with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for r in include_roots:
        if r.exists():
            for p in sorted(r.rglob('*')):
                if p.is_file() and p.suffix.lower() not in exclude_exts:
                    zf.write(p, p.as_posix())
    for p in sorted(Path('runs').rglob('*')):
        if p.is_file() and p.suffix.lower() in {'.json', '.csv'} and p.suffix.lower() not in exclude_exts:
            zf.write(p, p.as_posix())
print(f'Created {out_zip} ({out_zip.stat().st_size / 1e6:.2f} MB)')
"

echo ""
echo "=== VERIFICATION REPORT SUMMARY ==="
cat results_paper_ready/verification_report.md

echo ""
echo "=== CHECKPOINTS TO DOWNLOAD FOR LOCAL GOLD IoU EVALUATION ==="
for C in \
  runs/vihsd/phobert_standard_s42 \
  runs/vihsd/phobert_adv_train_s42 \
  runs/vihsd/phobert_evidence_robust_s42 \
  runs/vihsd/phobert_evidence_robust_s123 \
  runs/vihsd/phobert_evidence_robust_s2026 \
  runs/vihsd/xlmr_evidence_robust_s42 \
  runs/vihsd/videberta_evidence_robust_fp32_s42 \
  runs/vihsd/ablation_wo_cons_s42 \
  runs/vihsd/ablation_wo_evid_s42 \
  runs/vihsd/ablation_wo_sparse_s42; do
  if [ -d "${C}" ]; then
    echo "  - ${C}/"
  fi
done
echo "=== ALL DONE: $(date) ==="
