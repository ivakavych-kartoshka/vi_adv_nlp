# ViAdv-NLP Paper Verification Report

## Automated Checklist

- **[PASS]** ViDeBERTa fp32 (4 runs: ViHSD & ViCTSD, no NaN/collapse)
- **[PASS]** Strict Holdout Obfuscation (zero compound leak)
- **[PASS]** EvidRobust + RuleNorm (5 checkpoints + end-to-end latency)
- **[PASS]** RQ4 Matched-500 (n_eval=500 & y_true aligned)
- **[PASS]** Natural Noisy Subset evaluation
- **[PASS]** Seed 2026 checkpoint audit

## Excluded / Quarantined Runs (2)

- `victsd/videberta_evidence_robust_s42/eval_results.json`: Single-class collapse in runs/victsd/videberta_evidence_robust_s42/eval_results_predictions.json split=diacritic_swap_s1 (unique=[0])
- `vihsd/videberta_standard_s42/eval_results.json`: Non-finite train loss (loss=nan) in runs/vihsd/videberta_standard_s42/train_history.json

## Seed-2026 Checkpoint Audit

| Seed | Selected Ep | Dev Clean | Dev Adv | Best Dev Clean Ep | Test Clean | Test Avg S3 |
|---|---|---|---|---|---|---|
| 42 | 4 | 69.65 | 57.42 | 5 (70.18) | 66.22 | 54.24 |
| 123 | 5 | 68.98 | 54.02 | 5 (68.98) | 66.15 | 53.6 |
| 2026 | 1 | 66.57 | 57.14 | 5 (69.13) | 63.01 | 52.88 |

## RQ4 Matched-500 Summary

- `PhoBERT Standard s42`: Clean=68.86, AvgS3=51.72, Lat=0.77ms (1.00x)
- `+RuleNorm`: Clean=68.07, AvgS3=54.0, Lat=0.773ms (1.00x)
- `+Seq2SeqNorm`: Clean=68.86, AvgS3=52.68, Lat=37.825ms (49.12x)
- `+LLM-Norm Qwen2.5`: Clean=68.86, AvgS3=55.5, Lat=340.179ms (441.79x)
- `AdvTrain s42`: Clean=65.21, AvgS3=52.44, Lat=0.77ms (1.00x)
- `EvidRobust s42`: Clean=67.72, AvgS3=54.49, Lat=0.77ms (1.00x)
- `EvidRobust+RuleNorm s42`: Clean=66.75, AvgS3=57.48, Lat=0.776ms (1.01x)
- `Qwen2.5-7B Zero-Shot`: Clean=33.05, AvgS3=17.97, Lat=321.292ms (417.26x)
- `Qwen2.5-7B Few-Shot`: Clean=39.06, AvgS3=24.01, Lat=333.804ms (433.51x)
- `Llama-3-8B Few-Shot`: Clean=41.75, AvgS3=33.56, Lat=493.968ms (641.52x)

## Natural Noisy Subset (1359/6680 = 20.34%)

- `PhoBERT Standard s42`: Noisy=66.63, Clean=66.44 (Gap=-0.19)
- `PhoBERT +RuleNorm s42`: Noisy=66.66, Clean=65.85 (Gap=-0.80)
- `PhoBERT AdvTrain s42`: Noisy=67.48, Clean=65.24 (Gap=-2.23)
- `PhoBERT EvidRobust s42`: Noisy=64.71, Clean=66.53 (Gap=+1.82)
- `PhoBERT EvidRobust+RuleNorm s42`: Noisy=62.98, Clean=66.55 (Gap=+3.56)
- `XLM-R Standard s42`: Noisy=61.98, Clean=63.02 (Gap=+1.04)
- `XLM-R EvidRobust s42`: Noisy=63.69, Clean=63.3 (Gap=-0.38)
- `XLM-R EvidRobust+RuleNorm s42`: Noisy=62.62, Clean=63.17 (Gap=+0.55)
- `ViDeBERTa Standard fp32 s42`: Noisy=35.81, Clean=39.8 (Gap=+4.00)
- `ViDeBERTa EvidRobust fp32 s42`: Noisy=38.34, Clean=39.23 (Gap=+0.89)
- `ViDeBERTa EvidRobust+RuleNorm fp32 s42`: Noisy=37.96, Clean=38.96 (Gap=+1.00)
