#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== [Stage 7 Resume] LLM Baselines & Tier-2c LLM-as-Normalizer on ViHSD ==="
if [ ! -f "runs/vihsd/llm_qwen25_7b_zeroshot.json" ]; then
  python scripts/eval_llm_baseline.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" --task classify --dataset_name vihsd \
    --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
    --max_test_samples 500 --batch_size 4 --output_path runs/vihsd/llm_qwen25_7b_zeroshot.json
fi

if [ ! -f "runs/vihsd/llm_qwen25_7b_fewshot.json" ]; then
  python scripts/eval_llm_baseline.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" --task classify --dataset_name vihsd --few_shot \
    --clean_test data/raw/vihsd_test.jsonl --adv_dir data/adv --severities 2 3 \
    --max_test_samples 500 --batch_size 4 --output_path runs/vihsd/llm_qwen25_7b_fewshot.json
fi

if [ ! -f "data/adv_llm_norm/vihsd_seq2seq_norm_latency.json" ] && [ ! -f "runs/vihsd/phobert_standard_s42/eval_results_llm_norm.json" ]; then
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
fi

if [ -n "${HF_TOKEN:-}" ] && [ ! -f "runs/vihsd/llm_llama3_8b_fewshot.json" ]; then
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
  runs/summary_table.csv runs/summary_table.md ec2_master.log ec2_resume.log ec2_resume2.log ec2_resume3.log \
  $(find runs -name "*.json") \
  data/adv_seq2seq_norm/*latency.json data/adv_llm_norm/*latency.json 2>/dev/null || true

tar -czf viadv_core_checkpoints.tar.gz \
  runs/vihsd/phobert_standard_s42/ runs/vihsd/phobert_adv_train_s42/ runs/vihsd/phobert_evidence_robust_s42/ \
  runs/victsd/phobert_standard_s42/ runs/victsd/phobert_adv_train_s42/ runs/victsd/phobert_evidence_robust_s42/ 2>/dev/null || true

echo "=== ALL DONE! Download viadv_results_bundle.tar.gz BEFORE terminating EC2 ==="
