#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# ViAdv-NLP One-Shot AWS EC2 Experiment Suite (Recommended: g5.xlarge 24GB A10G)
# Usage:
#   export HF_TOKEN="hf_xxx"      # Required for gated ViHSD & Llama-3-8B
#   nohup bash scripts/run_ec2_all.sh > ec2_master.log 2>&1 &
#   tail -f ec2_master.log
# ==============================================================================

DATASETS=("vihsd" "victsd" "uit_vsfc")
PRECISION="bf16"
SEED=42
EPOCHS=5
BATCH_SIZE=32

echo "=== [Stage 0] Environment & GPU Check ==="
nvidia-smi
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "=== [Stage 1] Prepare Datasets & Fixed Adversarial Test Splits ==="
python scripts/prepare_datasets.py --datasets "${DATASETS[@]}" --build_adv_tests --severities 1 2 3 --seed "${SEED}"

run_train_and_eval () {
  local DS=$1
  local NUM_LABELS=$2
  local CLEAN_LBL=$3
  local MODE=$4
  local BACKBONE=$5
  local TAG=$6
  shift 6
  local EXTRA_ARGS=("$@")

  local OUT_DIR="runs/${DS}/${TAG}"
  echo ">>> Running: ${DS} | ${TAG} (${MODE} | ${BACKBONE})"

  python scripts/train.py \
    --train_path "data/raw/${DS}_train.jsonl" \
    --dev_path "data/raw/${DS}_dev.jsonl" \
    --output_dir "${OUT_DIR}" \
    --mode "${MODE}" \
    --backbone "${BACKBONE}" \
    --num_labels "${NUM_LABELS}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --precision "${PRECISION}" \
    --use_class_weights \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}"

  python scripts/eval.py \
    --checkpoint_dir "${OUT_DIR}" \
    --clean_test "data/raw/${DS}_test.jsonl" \
    --adv_dir "data/adv" \
    --dataset_name "${DS}" \
    --severities 1 2 3 \
    --clean_label "${CLEAN_LBL}" \
    --eval_faithfulness --faithfulness_samples 300 \
    --measure_latency \
    --batch_size 64
}

echo "=== [Stage 2] Main Baselines & Proposed Method across 3 Datasets (PhoBERT-v2) ==="
for ITEM in "vihsd:3:0" "victsd:2:0" "uit_vsfc:3:1"; do
  IFS=":" read -r DS NL CL <<< "${ITEM}"

  # Baseline #1: Standard Fine-tuning
  run_train_and_eval "${DS}" "${NL}" "${CL}" "standard" "vinai/phobert-base-v2" "phobert_standard"

  # Baseline #2: Classical Text Normalization Pipeline (applied on Standard checkpoint)
  python scripts/eval.py \
    --checkpoint_dir "runs/${DS}/phobert_standard" \
    --clean_test "data/raw/${DS}_test.jsonl" \
    --adv_dir "data/adv" \
    --dataset_name "${DS}" \
    --severities 1 2 3 \
    --clean_label "${CL}" \
    --apply_text_norm \
    --eval_faithfulness --faithfulness_samples 300 \
    --measure_latency \
    --batch_size 64

  # Baseline #3: Standard Adversarial Training
  run_train_and_eval "${DS}" "${NL}" "${CL}" "adv_train" "vinai/phobert-base-v2" "phobert_adv_train"

  # Proposed: Evidence-Grounded Contrastive Robustness
  run_train_and_eval "${DS}" "${NL}" "${CL}" "evidence_robust" "vinai/phobert-base-v2" "phobert_evidence_robust"
done

echo "=== [Stage 3] Multi-Backbone Generalization on ViHSD & ViCTSD (ViDeBERTa & XLM-R) ==="
for ITEM in "vihsd:3:0" "victsd:2:0"; do
  IFS=":" read -r DS NL CL <<< "${ITEM}"
  for BB_PAIR in "Fsoft-AIC/videberta-base:videberta" "xlm-roberta-base:xlmr"; do
    IFS=":" read -r BB SHORT <<< "${BB_PAIR}"
    run_train_and_eval "${DS}" "${NL}" "${CL}" "standard" "${BB}" "${SHORT}_standard"
    run_train_and_eval "${DS}" "${NL}" "${CL}" "evidence_robust" "${BB}" "${SHORT}_evidence_robust"
  done
done

echo "=== [Stage 4] Ablation Study & Unseen-Transform Generalization on ViHSD ==="
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "ablation_wo_cons" --alpha 0.0
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "ablation_wo_evid" --beta 0.0
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "ablation_wo_sparse" --gamma 0.0
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "unseen_holdout_compound" --holdout_transform "compound_attack"
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "unseen_holdout_obfuscation" --holdout_transform "obfuscation_leetspeak"

echo "=== [Stage 5] LLM Baselines (Qwen2.5-7B-Instruct & Llama-3-8B-Instruct) on ViHSD ==="
python scripts/eval_llm_baseline.py \
  --model_name "Qwen/Qwen2.5-7B-Instruct" --task classify --dataset_name vihsd \
  --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
  --max_test_samples 500 --batch_size 8 --output_path runs/vihsd/llm_qwen25_7b_zeroshot.json

python scripts/eval_llm_baseline.py \
  --model_name "Qwen/Qwen2.5-7B-Instruct" --task classify --dataset_name vihsd --few_shot \
  --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
  --max_test_samples 500 --batch_size 8 --output_path runs/vihsd/llm_qwen25_7b_fewshot.json

# LLM-as-Normalizer baseline (Qwen2.5-7B normalizes adv_text -> evaluated by PhoBERT standard)
python scripts/eval_llm_baseline.py \
  --model_name "Qwen/Qwen2.5-7B-Instruct" --task normalize --dataset_name vihsd \
  --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 3 \
  --max_test_samples 500 --batch_size 8 --output_path data/adv_llm_norm

python scripts/eval.py \
  --checkpoint_dir runs/vihsd/phobert_standard \
  --clean_test data/raw/vihsd_test.jsonl \
  --adv_dir data/adv_llm_norm \
  --dataset_name vihsd --severities 3 --clean_label 0 \
  --max_test_samples 500 --batch_size 64 \
  --output_json runs/vihsd/phobert_standard/eval_results_llm_norm.json

# Optional Llama-3-8B (requires approved Meta license on HF_TOKEN)
if [ -n "${HF_TOKEN:-}" ]; then
  python scripts/eval_llm_baseline.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" --task classify --dataset_name vihsd --few_shot \
    --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
    --max_test_samples 500 --batch_size 8 --output_path runs/vihsd/llm_llama3_8b_fewshot.json || true
fi

echo "=== [Stage 6] Aggregate Tables & Bundle Results for Download ==="
python scripts/aggregate_results.py --runs_dir runs --out_csv runs/summary_table.csv --out_md runs/summary_table.md

# Package lightweight artifacts (JSON, CSV, MD, logs) for immediate download before EC2 termination
tar -czf viadv_results_bundle.tar.gz \
  runs/summary_table.csv runs/summary_table.md ec2_master.log \
  $(find runs -name "*.json") \
  data/adv_llm_norm/llm_norm_latency.json 2>/dev/null || true

echo "=== ALL DONE! Download viadv_results_bundle.tar.gz BEFORE terminating EC2 ==="