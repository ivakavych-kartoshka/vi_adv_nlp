# ViAdv-NLP Experimental Results Package (For Review)

Thư mục này chứa toàn bộ kết quả thực nghiệm sau bản vá cuối cùng trên EC2 (`NVIDIA A10G 24GB`), tách riêng không chứa file checkpoint nặng (`.pt`/`.bin`).

## Cấu trúc chính

- `results_paper_ready/verification_report.md` — Checklist PASS/FAIL tự động và tóm tắt số liệu kiểm định.
- `results_paper_ready/table_rq1_rq2_multiseed_vihsd.{csv,tex}` — Bảng chính đa seed (42, 123, 2026) trên ViHSD (`Standard`, `+RuleNorm`, `+Seq2SeqNorm`, `WordSeg`, `AdvTrain`, `EvidRobust`, `EvidRobust+RuleNorm`).
- `results_paper_ready/table_rq2_cross_dataset_backbone.{csv,tex}` — Kết quả chéo dataset (`ViHSD`, `ViCTSD`, `UIT-VSFC`) và chéo backbone (`PhoBERT-v2`, `XLM-R`, `ViDeBERTa fp32`).
- `results_paper_ready/table_rq2_unseen_holdout.{csv,tex}` — Kiểm định Unseen-Transform Holdout (phân tách `standalone-only` cũ vs `strict holdout` mới loại cả bên trong `compound_attack`).
- `results_paper_ready/table_rq3_ablation_faithfulness.{csv,tex}` — Ablation (`w/o Cons`, `w/o Evid`, `w/o Sparse`) và ERASER Faithfulness (`Comprehensiveness`, `Sufficiency`). *(Cột `clean_iou`/`adv_iou` chờ chạy sau khi hoàn tất gán nhãn 400 mẫu Gold Evidence Span.)*
- `results_paper_ready/table_rq4_matched500_latency.{csv,tex}` & `rq4_matched500.json` — So sánh công bằng trên đúng 500 mẫu đầu ViHSD (`n_eval=500`, khớp `y_true` 100%), kèm độ trễ end-to-end GPU và paired bootstrap `B=10000`, `seed=42`.
- `results_paper_ready/table_natural_noisy_subset.{csv,tex}`, `natural_noisy_stats.json`, `natural_noisy_eval.json`, `natural_noisy_samples20.jsonl` — Đánh giá trên lát cắt nhiễu tự nhiên của tập test gốc ViHSD (không sinh nhiễu nhân tạo).
- `results_paper_ready/seed2026_checkpoint_audit.csv` — Kiểm toán chọn checkpoint của `phobert_evidence_robust` qua 3 seeds (`42, 123, 2026`).
- `results_paper_ready/excluded_runs_report.json` — Danh sách các run cũ bị NaN/collapse được tự động cách ly.
- `logs/ec2_fix_final.log` — Log chạy toàn bộ pipeline Step 0 → Step 6 trên EC2.
- `runs/` — Toàn bộ `eval_results*.json`, `train_config.json`, `train_history.json`, `*_predictions.json` (không kèm trọng số `.pt`).
- `results_paper_ready_v2.zip` — Bản nén gốc tải từ EC2 (1.7 MB, chứa toàn bộ các mục trên).
