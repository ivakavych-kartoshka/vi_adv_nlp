#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# ViAdv-NLP Publication-Grade EC2 Experiment Suite (g5.xlarge 24GB A10G, 100GB EBS)
# Usage:
#   export HF_TOKEN="hf_xxx"
#   nohup bash scripts/run_ec2_all.sh > ec2_master.log 2>&1 &
# ==============================================================================

DATASETS=("vihsd" "victsd" "uit_vsfc")
PRECISION="bf16"
EPOCHS=5
BATCH_SIZE=32
CORE_SEEDS=(42 123 2026)

echo "=== [Stage 0] GPU Check ==="
nvidia-smi

echo "=== [Stage 1] Prepare Standardized Datasets + Strictly Disjoint Test Splits (profile=test) ==="
python scripts/prepare_datasets.py --datasets "${DATASETS[@]}" --build_adv_tests --profile test --severities 1 2 3 --seed 42

run_train_and_eval () {
  local DS=$1
  local NUM_LABELS=$2
  local CLEAN_LBL=$3
  local MODE=$4
  local BACKBONE=$5
  local TAG=$6
  local SEED=$7
  shift 7
  local EXTRA_ARGS=("$@")

  local OUT_DIR="runs/${DS}/${TAG}_s${SEED}"
  echo ">>> Running: ${DS} | ${TAG} | seed=${SEED} (${MODE} | ${BACKBONE})"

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
    --transform_profile train \
    --use_class_weights \
    --num_workers 4 \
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

echo "=== [Stage 2] Multi-Seed Core Comparison on ViHSD (3 Seeds for Mean +/- Std & Significance) ==="
for S in "${CORE_SEEDS[@]}"; do
  run_train_and_eval "vihsd" 3 0 "standard"        "vinai/phobert-base-v2" "phobert_standard"        "${S}"
  run_train_and_eval "vihsd" 3 0 "adv_train"       "vinai/phobert-base-v2" "phobert_adv_train"       "${S}"
  run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "phobert_evidence_robust" "${S}"
done

echo "=== [Stage 3] 3-Tier Text Normalization Baselines & PhoBERT Word-Segmentation Ablation (ViHSD) ==="
# Tier 2a: Classical Rule/Dict Normalizer
python scripts/eval.py \
  --checkpoint_dir "runs/vihsd/phobert_standard_s42" \
  --clean_test "data/raw/vihsd_test.jsonl" --adv_dir "data/adv" \
  --dataset_name "vihsd" --severities 1 2 3 --clean_label 0 \
  --apply_text_norm --eval_faithfulness --faithfulness_samples 300 --measure_latency --batch_size 64

# Tier 2b: Neural Seq2Seq Vietnamese Correction Normalizer
python scripts/run_seq2seq_normalizer.py \
  --model_name "bmd1905/vietnamese-correction-v2" \
  --dataset_name "vihsd" --adv_dir "data/adv" --output_dir "data/adv_seq2seq_norm" \
  --severities 2 3 --num_beams 1 --batch_size 32

python scripts/eval.py \
  --checkpoint_dir "runs/vihsd/phobert_standard_s42" \
  --clean_test "data/raw/vihsd_test.jsonl" --adv_dir "data/adv_seq2seq_norm" \
  --dataset_name "vihsd" --severities 2 3 --clean_label 0 \
  --batch_size 64 --output_json "runs/vihsd/phobert_standard_s42/eval_results_seq2seq_norm.json"

# PhoBERT Word-Segmentation Vulnerability Analysis (Segmented vs Unsegmented)
run_train_and_eval "vihsd" 3 0 "standard" "vinai/phobert-base-v2" "phobert_wordseg_standard" 42 --use_word_seg

echo "=== [Stage 4] Cross-Dataset Generalization (ViCTSD & UIT-VSFC) ==="
for ITEM in "victsd:2:0" "uit_vsfc:3:1"; do
  IFS=":" read -r DS NL CL <<< "${ITEM}"
  run_train_and_eval "${DS}" "${NL}" "${CL}" "standard"        "vinai/phobert-base-v2" "phobert_standard"        42
  run_train_and_eval "${DS}" "${NL}" "${CL}" "adv_train"       "vinai/phobert-base-v2" "phobert_adv_train"       42
  run_train_and_eval "${DS}" "${NL}" "${CL}" "evidence_robust" "vinai/phobert-base-v2" "phobert_evidence_robust" 42
done

echo "=== [Stage 5] Multi-Backbone Generalization on ViHSD & ViCTSD (ViDeBERTa & XLM-R) ==="
for ITEM in "vihsd:3:0" "victsd:2:0"; do
  IFS=":" read -r DS NL CL <<< "${ITEM}"
  for BB_PAIR in "Fsoft-AIC/videberta-base:videberta" "xlm-roberta-base:xlmr"; do
    IFS=":" read -r BB SHORT <<< "${BB_PAIR}"
    run_train_and_eval "${DS}" "${NL}" "${CL}" "standard"        "${BB}" "${SHORT}_standard"        42
    run_train_and_eval "${DS}" "${NL}" "${CL}" "evidence_robust" "${BB}" "${SHORT}_evidence_robust" 42
  done
done

echo "=== [Stage 6] Ablations & Unseen-Transform Holdout on ViHSD ==="
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "ablation_wo_cons"   42 --alpha 0.0
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "ablation_wo_evid"   42 --beta 0.0
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "ablation_wo_sparse" 42 --gamma 0.0
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "unseen_holdout_compound"    42 --holdout_transform "compound_attack"
run_train_and_eval "vihsd" 3 0 "evidence_robust" "vinai/phobert-base-v2" "unseen_holdout_obfuscation" 42 --holdout_transform "obfuscation_leetspeak"

echo "=== [Stage 7] LLM Baselines & Tier-2c LLM-as-Normalizer on ViHSD ==="
python scripts/eval_llm_baseline.py \
  --model_name "Qwen/Qwen2.5-7B-Instruct" --task classify --dataset_name vihsd \
  --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
  --max_test_samples 500 --batch_size 4 --output_path runs/vihsd/llm_qwen25_7b_zeroshot.json

python scripts/eval_llm_baseline.py \
  --model_name "Qwen/Qwen2.5-7B-Instruct" --task classify --dataset_name vihsd --few_shot \
  --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
  --max_test_samples 500 --batch_size 4 --output_path runs/vihsd/llm_qwen25_7b_fewshot.json

python scripts/eval_llm_baseline.py \
  --model_name "Qwen/Qwen2.5-7B-Instruct" --task normalize --dataset_name vihsd \
  --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 3 \
  --max_test_samples 500 --batch_size 4 --output_path data/adv_llm_norm

python scripts/eval.py \
  --checkpoint_dir runs/vihsd/phobert_standard_s42 \
  --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv_llm_norm \
  --dataset_name vihsd --severities 3 --clean_label 0 \
  --max_test_samples 500 --batch_size 64 \
  --output_json runs/vihsd/phobert_standard_s42/eval_results_llm_norm.json

if [ -n "${HF_TOKEN:-}" ]; then
  python scripts/eval_llm_baseline.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" --task classify --dataset_name vihsd --few_shot \
    --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
    --max_test_samples 500 --batch_size 4 --output_path runs/vihsd/llm_llama3_8b_fewshot.json || true
fi

echo "=== [Stage 8] Statistical Significance, Aggregation & Bundle ==="
python scripts/stat_significance.py \
  --pred_a runs/vihsd/phobert_adv_train_s42/eval_results_predictions.json \
  --pred_b runs/vihsd/phobert_evidence_robust_s42/eval_results_predictions.json \
  --output_json runs/vihsd/significance_evid_vs_advtrain.json

python scripts/stat_significance.py \
  --pred_a runs/vihsd/phobert_standard_s42/eval_results_seq2seq_norm_predictions.json \
  --pred_b runs/vihsd/phobert_evidence_robust_s42/eval_results_predictions.json \
  --output_json runs/vihsd/significance_evid_vs_seq2seqnorm.json

python scripts/aggregate_results.py --runs_dir runs --out_csv runs/summary_table.csv --out_md runs/summary_table.md

tar -czf viadv_results_bundle.tar.gz \
  runs/summary_table.csv runs/summary_table.md ec2_master.log \
  $(find runs -name "*.json") \
  data/adv_seq2seq_norm/*latency.json data/adv_llm_norm/*latency.json 2>/dev/null || true

tar -czf viadv_core_checkpoints.tar.gz \
  runs/vihsd/phobert_standard_s42/ runs/vihsd/phobert_adv_train_s42/ runs/vihsd/phobert_evidence_robust_s42/ \
  runs/victsd/phobert_standard_s42/ runs/victsd/phobert_adv_train_s42/ runs/victsd/phobert_evidence_robust_s42/ 2>/dev/null || true

echo "=== ALL DONE! Download viadv_results_bundle.tar.gz BEFORE terminating EC2 ==="