#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs results_paper_ready
exec > >(tee -a logs/ec2_hparam_sensitivity.log) 2>&1

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
if [ -f "$HOME/.hf_token" ]; then
  export HF_TOKEN="$(cat "$HOME/.hf_token")"
fi

echo "=== ViAdv-NLP Option A: Hyperparameter Sensitivity (OAT) Started: $(date) ==="

# ------------------------------------------------------------------------------
# Verify required anchor runs exist (DO NOT overwrite them)
# ------------------------------------------------------------------------------
for ANCHOR in \
  "runs/vihsd/phobert_evidence_robust_s42" \
  "runs/vihsd/ablation_wo_cons_s42" \
  "runs/vihsd/ablation_wo_evid_s42" \
  "runs/vihsd/ablation_wo_sparse_s42"; do
  if [ ! -f "${ANCHOR}/train_history.json" ] || [ ! -f "${ANCHOR}/eval_results.json" ]; then
    echo "[WARN] Missing anchor run artifact: ${ANCHOR} (will be skipped in summary if absent)"
  fi
done

# Ensure anchor ablations also have +RuleNorm eval if checkpoints exist
for ANCHOR in \
  "runs/vihsd/ablation_wo_cons_s42" \
  "runs/vihsd/ablation_wo_evid_s42" \
  "runs/vihsd/ablation_wo_sparse_s42"; do
  if [ -f "${ANCHOR}/best_model.pt" ] && [ ! -f "${ANCHOR}/eval_results_rulenorm.json" ]; then
    echo ">>> Evaluating +RuleNorm on existing anchor ${ANCHOR}"
    python scripts/eval.py \
      --checkpoint_dir "${ANCHOR}" \
      --clean_test data/raw/vihsd_test.jsonl \
      --adv_dir data/adv \
      --dataset_name vihsd \
      --severities 1 2 3 \
      --clean_label 0 \
      --apply_text_norm \
      --batch_size 64 \
      --output_json "${ANCHOR}/eval_results_rulenorm.json"
  fi
done

# ------------------------------------------------------------------------------
# Step 1: 6 One-At-a-Time (OAT) Sensitivity Runs on ViHSD (PhoBERT-v2, seed 42)
#   Anchor default: alpha=0.5, beta=0.3, gamma=0.05
#   1-2) alpha in {0.3, 0.7}  (beta=0.3, gamma=0.05)
#   3-4) beta  in {0.1, 0.5}  (alpha=0.5, gamma=0.05)
#   5-6) gamma in {0.01, 0.1} (alpha=0.5, beta=0.3)
# ------------------------------------------------------------------------------
RUN_SPECS=(
  "hparam_alpha_0.3_s42:0.3:0.3:0.05"
  "hparam_alpha_0.7_s42:0.7:0.3:0.05"
  "hparam_beta_0.1_s42:0.5:0.1:0.05"
  "hparam_beta_0.5_s42:0.5:0.5:0.05"
  "hparam_gamma_0.01_s42:0.5:0.3:0.01"
  "hparam_gamma_0.1_s42:0.5:0.3:0.1"
)

for SPEC in "${RUN_SPECS[@]}"; do
  IFS=":" read -r NAME ALPHA BETA GAMMA <<< "${SPEC}"
  OUT_DIR="runs/vihsd/${NAME}"
  DONE_FLAG="logs/.done_${NAME}"

  if [ -f "${DONE_FLAG}" ]; then
    echo ">>> [${NAME}] Already completed, skipping."
    continue
  fi

  echo ">>> [${NAME}] Training alpha=${ALPHA}, beta=${BETA}, gamma=${GAMMA} (seed 42)"
  if [ ! -f "${OUT_DIR}/train_history.json" ]; then
    python scripts/train.py \
      --train_path data/raw/vihsd_train.jsonl \
      --dev_path data/raw/vihsd_dev.jsonl \
      --output_dir "${OUT_DIR}" \
      --mode evidence_robust \
      --backbone vinai/phobert-base-v2 \
      --num_labels 3 \
      --epochs 5 --batch_size 32 --precision bf16 \
      --transform_profile train \
      --alpha "${ALPHA}" --beta "${BETA}" --gamma "${GAMMA}" \
      --use_class_weights \
      --num_workers 4 \
      --seed 42
  fi

  if [ ! -f "${OUT_DIR}/eval_results.json" ]; then
    echo ">>> [${NAME}] Evaluating raw + ERASER faithfulness (n=300)"
    python scripts/eval.py \
      --checkpoint_dir "${OUT_DIR}" \
      --clean_test data/raw/vihsd_test.jsonl \
      --adv_dir data/adv \
      --dataset_name vihsd \
      --severities 1 2 3 \
      --clean_label 0 \
      --eval_faithfulness --faithfulness_samples 300 \
      --measure_latency \
      --batch_size 64
  fi

  if [ ! -f "${OUT_DIR}/eval_results_rulenorm.json" ]; then
    echo ">>> [${NAME}] Evaluating +RuleNorm"
    python scripts/eval.py \
      --checkpoint_dir "${OUT_DIR}" \
      --clean_test data/raw/vihsd_test.jsonl \
      --adv_dir data/adv \
      --dataset_name vihsd \
      --severities 1 2 3 \
      --clean_label 0 \
      --apply_text_norm \
      --batch_size 64 \
      --output_json "${OUT_DIR}/eval_results_rulenorm.json"
  fi

  touch "${DONE_FLAG}"
done

# ------------------------------------------------------------------------------
# Step 2: Compute Empirical Subword Length Statistics (justifies max_length=256)
# ------------------------------------------------------------------------------
echo ">>> Computing subword length statistics across ViHSD, ViCTSD, UIT-VSFC"
python scripts/compute_dataset_length_stats.py \
  --data_dir data/raw \
  --backbone vinai/phobert-base-v2 \
  --out_json results_paper_ready/dataset_length_stats.json

# ------------------------------------------------------------------------------
# Step 3: Aggregate Sensitivity Table (CSV/TEX/JSON) + 3-Panel Vector Figure
# ------------------------------------------------------------------------------
echo ">>> Summarizing hyperparameter sensitivity results & generating LaTeX table + figure"
python scripts/summarize_hparam_sensitivity.py \
  --runs_dir runs/vihsd \
  --out_dir results_paper_ready

# ------------------------------------------------------------------------------
# Step 4: Package Clean Lightweight ZIP (no .pt/.bin/.safetensors weights)
# ------------------------------------------------------------------------------
rm -f results_hparam_sensitivity.zip
python -c "
from pathlib import Path
import zipfile

out_zip = Path('results_hparam_sensitivity.zip')
exclude_exts = {'.pt', '.bin', '.safetensors'}

with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for fn in [
        'results_paper_ready/hparam_sensitivity.json',
        'results_paper_ready/table_hparam_sensitivity.csv',
        'results_paper_ready/table_hparam_sensitivity.tex',
        'results_paper_ready/fig_hparam_sensitivity.pdf',
        'results_paper_ready/dataset_length_stats.json',
        'logs/ec2_hparam_sensitivity.log',
    ]:
        p = Path(fn)
        if p.exists():
            zf.write(p, p.as_posix())

    for run_name in [
        'phobert_evidence_robust_s42',
        'ablation_wo_cons_s42',
        'ablation_wo_evid_s42',
        'ablation_wo_sparse_s42',
        'hparam_alpha_0.3_s42',
        'hparam_alpha_0.7_s42',
        'hparam_beta_0.1_s42',
        'hparam_beta_0.5_s42',
        'hparam_gamma_0.01_s42',
        'hparam_gamma_0.1_s42',
    ]:
        rdir = Path('runs/vihsd') / run_name
        if rdir.exists():
            for p in sorted(rdir.glob('*.json')):
                if p.suffix.lower() not in exclude_exts and not p.name.endswith('_predictions.json'):
                    zf.write(p, p.as_posix())

print(f'Created {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB)')
"

echo "=== ViAdv-NLP Option A Finished: $(date) ==="
