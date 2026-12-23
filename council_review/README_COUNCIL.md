# Hồ sơ Bằng chứng Thực nghiệm — ViAdv-NLP (`council_review`)

Thư mục này lưu toàn bộ dữ liệu gốc, tập test đối kháng, log huấn luyện/đánh giá trên EC2 (`NVIDIA A10G 24GB`), kết quả dự đoán từng mẫu (`*_predictions.json`), bảng số liệu LaTeX/CSV và báo cáo kiểm định tự động phục vụ bảo vệ trước hội đồng.

## Thành phần đã tải về trong thư mục này

1. **`results_paper_ready/`** — Bộ bảng & kiểm định mới nhất (v3, `9/9 PASS`):
   - `verification_report.md`: Checklist kiểm định tự động (hội tụ, zero-placeholder, LaTeX hygiene, latency reconciliation, strict holdout, seed 2026 audit).
   - `table_rq1_rq2_multiseed_vihsd.{csv,tex}`: Bảng chính đa seed (`42, 123, 2026`) trên ViHSD.
   - `table_rq2_cross_dataset_backbone.{csv,tex}`: Bảng chéo 3 dataset (`ViHSD`, `ViCTSD`, `UIT-VSFC`) × 3 backbone (`PhoBERT-v2`, `XLM-R`, `ViSoBERT`).
   - `table_rq2_unseen_holdout.{csv,tex}`: Kiểm định Unseen Holdout (`standalone-only` vs `strict holdout`).
   - `table_rq3_ablation_faithfulness.{csv,tex}`: Ablation & ERASER Faithfulness (`Comprehensiveness`, `Sufficiency`).
   - `table_rq4_matched500_latency.{csv,tex}` & `rq4_matched500.json`: Đối chiếu công bằng Matched-500 + paired bootstrap `B=10000` + end-to-end S3 latency.
   - `table_natural_noisy_subset.{csv,tex}`, `table_natural_noisy_subgroups.{csv,tex}`, `natural_noisy_subgroup_analysis.json`, `natural_noisy_samples20.jsonl`: Đánh giá nhiễu tự nhiên 3 seeds × 3 phân nhóm.
   - `seed2026_checkpoint_audit.csv`, `excluded_runs_report.json`, `appendix_videberta_diagnostics.md`.
2. **`data/`** (`~138 MB`):
   - `data/raw/`: 3 bộ dữ liệu chuẩn hóa (`vihsd`, `victsd`, `uit_vsfc`).
   - `data/adv/`: 45 tập test đối kháng cố định (5 phép × 3 mức độ × 3 dataset).
   - `data/adv_seq2seq_norm/` & `data/adv_llm_norm/`: Đầu ra chuẩn hóa và log đo độ trễ Seq2Seq / Qwen2.5-7B.
   - `data/annotation/`: Bộ pack gán nhãn Evidence Span.
3. **`runs/`** (toàn bộ JSON/CSV, không gồm trọng số `.pt`):
   - `train_config.json`, `train_history.json`, `eval_results*.json`, `eval_results*_predictions.json` của toàn bộ các lượt chạy trên `vihsd`, `victsd`, `uit_vsfc`, kèm `llm_*.json` và `significance_*.json`.
4. **`logs/`**:
   - `ec2_fix_final.log`, `ec2_v3_gpu.log`, `videberta_diagnosis.txt`.
5. **`results_paper_ready_v2.zip` & `results_paper_ready_v3.zip`**: Bản nén gốc đóng gói trực tiếp từ EC2.

> **Lưu ý về file trọng số mô hình (`.pt`):** Toàn bộ các file `best_model.pt` trên EC2 có tổng dung lượng ~23 GB (không vừa với phần trống ~3.2 GB trên ổ `D:`). Nếu cần lưu trữ trọng số để chạy lại demo hoặc chấm Gold IoU local, có thể tải về ổ `E:` (còn trống ~36.5 GB).
