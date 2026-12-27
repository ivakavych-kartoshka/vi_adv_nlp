# Prompt cho Agent trên EC2 — Phương án A (Hyperparameter Sensitivity OAT)

Copy-paste đoạn dưới đây cho AI agent trên EC2 (sau khi giải nén `hparam_sensitivity_pkg.zip` vào thư mục gốc repo `vi_adv_nlp/`):

```markdown
You are running Option A (One-At-a-Time Hyperparameter Sensitivity Study for our journal/conference submission of ViAdv-NLP) on the EC2 A10G instance.

CRITICAL NON-REGRESSION RULE:
- DO NOT overwrite or retrain any existing checkpoints (`phobert_evidence_robust_s42`, `ablation_wo_cons_s42`, `ablation_wo_evid_s42`, `ablation_wo_sparse_s42`).
- Reuse those 4 existing runs as anchors and train ONLY the 6 new OAT runs on ViHSD (`vinai/phobert-base-v2`, seed 42, `epochs=5`, `batch_size=32`, `bf16`, `--transform_profile train`, `--use_class_weights`):
  1. `hparam_alpha_0.3_s42` (`--alpha 0.3 --beta 0.3 --gamma 0.05`)
  2. `hparam_alpha_0.7_s42` (`--alpha 0.7 --beta 0.3 --gamma 0.05`)
  3. `hparam_beta_0.1_s42`  (`--alpha 0.5 --beta 0.1 --gamma 0.05`)
  4. `hparam_beta_0.5_s42`  (`--alpha 0.5 --beta 0.5 --gamma 0.05`)
  5. `hparam_gamma_0.01_s42` (`--alpha 0.5 --beta 0.3 --gamma 0.01`)
  6. `hparam_gamma_0.1_s42`  (`--alpha 0.5 --beta 0.3 --gamma 0.1`)

Execution steps:
1. Verify `scripts/run_ec2_hparam_sensitivity.sh`, `scripts/summarize_hparam_sensitivity.py`, and `scripts/compute_dataset_length_stats.py` are in `scripts/`. Make the shell script executable (`chmod +x scripts/run_ec2_hparam_sensitivity.sh`).
2. Run `bash scripts/run_ec2_hparam_sensitivity.sh` (estimated ~55 min total on A10G; supports resume via `logs/.done_*`).
3. Verify all 6 new runs pass non-vacuous convergence gates (`final_train_loss < 0.90`, `test_clean_f1 >= 58.0%`, `min_class_clean_f1 >= 20.0%`).
4. Confirm `results_hparam_sensitivity.zip` contains:
   - `results_paper_ready/hparam_sensitivity.json`
   - `results_paper_ready/table_hparam_sensitivity.csv`
   - `results_paper_ready/table_hparam_sensitivity.tex`
   - `results_paper_ready/fig_hparam_sensitivity.pdf`
   - `results_paper_ready/dataset_length_stats.json`
   - all 10 `train_history.json` / `eval_results.json` / `eval_results_rulenorm.json` files (excluding `.pt` and `*_predictions.json`).
5. Print the full summary table (Dev Clean, Dev Adv, Dev Selection Score, Test Clean, Test Avg S3, +RuleNorm S3, Benign FPR, Adv Sufficiency) and the dataset token length stats (`p95`, `p99`, `max`, `% <= 256`), plus the exact path/size of `results_hparam_sensitivity.zip`.
```
