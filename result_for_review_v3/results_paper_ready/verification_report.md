# ViAdv-NLP Paper Verification Report (v3)

## Automated Verification Gates

- **[PASS]** Non-vacuous convergence check (all main table runs: loss, clean F1, per-class F1 >= 20%)
- **[PASS]** Backbone #3 (uitnlp/visobert: 4 converged runs on ViHSD & ViCTSD)
- **[PASS]** EvidRobust + RuleNorm (ViHSD, ViCTSD, UIT-VSFC)
- **[PASS]** Strict Holdout Obfuscation (zero compound leak)
- **[PASS]** RQ4 Matched-500 (n_eval=500, y_true aligned, S3 latency reconciled)
- **[PASS]** Natural Noisy Subset + 3-seed & 3-subgroup analysis
- **[PASS]** Zero 0.0 / 0.00 latency placeholders across all CSV/TEX tables
- **[PASS]** LaTeX hygiene check (zero raw snake_case headers, zero Unicode ±)
- **[PASS]** Seed 2026 checkpoint audit

## Excluded / Quarantined Runs (9)

- `victsd/videberta_evidence_robust_fp32_s42/eval_results.json`: Non-convergence: final train_loss=0.6923 >= 0.55 for victsd in videberta_evidence_robust_fp32_s42
- `victsd/videberta_evidence_robust_s42/eval_results.json`: Single-class collapse in runs/victsd/videberta_evidence_robust_s42/eval_results_predictions.json split=diacritic_swap_s1 (unique=[0])
- `victsd/videberta_standard_fp32_s42/eval_results.json`: Non-convergence: final train_loss=0.6905 >= 0.55 for victsd in videberta_standard_fp32_s42
- `victsd/videberta_standard_s42/eval_results.json`: Non-convergence: final train_loss=0.7046 >= 0.55 for victsd in videberta_standard_s42
- `vihsd/videberta_evidence_robust_fp32_s42/eval_results.json`: Non-convergence: final train_loss=1.0529 >= 0.90 for vihsd in videberta_evidence_robust_fp32_s42
- `vihsd/videberta_evidence_robust_fp32_s42/eval_results_rulenorm.json`: Non-convergence: final train_loss=1.0529 >= 0.90 for vihsd in videberta_evidence_robust_fp32_s42
- `vihsd/videberta_evidence_robust_s42/eval_results.json`: Non-convergence: final train_loss=1.0266 >= 0.90 for vihsd in videberta_evidence_robust_s42
- `vihsd/videberta_standard_fp32_s42/eval_results.json`: Non-convergence: final train_loss=1.0415 >= 0.90 for vihsd in videberta_standard_fp32_s42
- `vihsd/videberta_standard_s42/eval_results.json`: Non-finite train loss (loss=nan) in runs/vihsd/videberta_standard_s42/train_history.json

## LLM & Normalizer Latency Reconciliation

- **Standardized Metric:** End-to-End S3 Latency (ms/sample): mean over the 5 S3 attack splits for LLMs/normalizers + downstream classifier forward pass.
- `+Seq2SeqNorm` (`runs/vihsd/phobert_standard_s42/eval_results_seq2seq_norm.json`): clean=0.77 ms -> Avg S3 E2E=38.595 ms via `mean_{m in S3}(norm_ms[m]) + classifier_ms`
- `+LLM-Norm Qwen2.5` (`runs/vihsd/phobert_standard_s42/eval_results_llm_norm.json`): clean=0.77 ms -> Avg S3 E2E=340.949 ms via `mean_{m in S3}(norm_ms[m]) + classifier_ms`
- `Qwen2.5-7B Zero-Shot` (`runs/vihsd/llm_qwen25_7b_zeroshot.json`): clean=232.605 ms -> Avg S3 E2E=321.292 ms via `mean_{m in S3}(adversarial[m].ms_per_sample)`
- `Qwen2.5-7B Few-Shot` (`runs/vihsd/llm_qwen25_7b_fewshot.json`): clean=251.8 ms -> Avg S3 E2E=333.804 ms via `mean_{m in S3}(adversarial[m].ms_per_sample)`
- `Llama-3-8B Few-Shot` (`runs/vihsd/llm_llama3_8b_fewshot.json`): clean=313.919 ms -> Avg S3 E2E=493.968 ms via `mean_{m in S3}(adversarial[m].ms_per_sample)`

## Seed-2026 Checkpoint Audit

| Seed | Selected Ep | Dev Clean | Dev Adv | Best Dev Clean Ep | Test Clean | Test Avg S3 |
|---|---|---|---|---|---|---|
| 42 | 4 | 69.65 | 57.42 | 5 (70.18) | 66.22 | 54.24 |
| 123 | 5 | 68.98 | 54.02 | 5 (68.98) | 66.15 | 53.60 |
| 2026 | 1 | 66.57 | 57.14 | 5 (69.13) | 63.01 | 52.88 |
