#!/usr/bin/env bash
set -euo pipefail

# One-command Gold Evidence Span merge_pack + IAA-100 + IoU Evaluation
# Usage: bash scripts/run_gold_iou_eval.sh [PACK_DIR]

PACK_DIR="${1:-data/annotation/pack}"
GOLD_DIR="data/annotation/gold"
ADV_GOLD_DIR="data/adv_gold"
OUT_IOU_DIR="results_paper_ready/gold_iou"

mkdir -p "${GOLD_DIR}" "${ADV_GOLD_DIR}" "${OUT_IOU_DIR}"

ADJ_ARG=""
if [ -f "${GOLD_DIR}/iaa_disagreements.csv" ]; then
  ADJ_ARG="--adjudicated_csv ${GOLD_DIR}/iaa_disagreements.csv"
fi

echo "=== [1/3] Merging annotation pack & computing IAA-100 ==="
python scripts/evidence_annotation_kit.py merge_pack \
  --a1_iaa "${PACK_DIR}/iaa_100_annotator1.csv" \
  --a2_iaa "${PACK_DIR}/iaa_100_annotator2.csv" \
  --non_iaa "${PACK_DIR}/non_iaa_300_annotator1.csv" \
  ${ADJ_ARG} \
  --out_dir "${GOLD_DIR}" \
  --build_adv_dir "${ADV_GOLD_DIR}" \
  --severities 2 3 \
  --seed 42

echo "=== [2/3] Evaluating clean_iou & adv_iou across available checkpoints ==="
for CKPT in \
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
  if [ -f "${CKPT}/best_model.pt" ]; then
    NAME=$(basename "${CKPT}")
    echo "  -> Evaluating Gold IoU: ${NAME}"
    python scripts/eval.py \
      --checkpoint_dir "${CKPT}" \
      --clean_test "${GOLD_DIR}/vihsd_gold_test.jsonl" \
      --adv_dir "${ADV_GOLD_DIR}" \
      --dataset_name vihsd \
      --severities 2 3 \
      --clean_label 0 \
      --batch_size 32 \
      --output_json "${OUT_IOU_DIR}/vihsd_${NAME}.json"
  fi
done

if [ -f "${GOLD_DIR}/victsd_gold_test.jsonl" ]; then
  for CKPT in \
    runs/victsd/phobert_standard_s42 \
    runs/victsd/phobert_evidence_robust_s42 \
    runs/victsd/videberta_evidence_robust_fp32_s42; do
    if [ -f "${CKPT}/best_model.pt" ]; then
      NAME=$(basename "${CKPT}")
      echo "  -> Evaluating ViCTSD Gold IoU: ${NAME}"
      python scripts/eval.py \
        --checkpoint_dir "${CKPT}" \
        --clean_test "${GOLD_DIR}/victsd_gold_test.jsonl" \
        --adv_dir "${ADV_GOLD_DIR}" \
        --dataset_name victsd \
        --severities 2 3 \
        --clean_label 0 \
        --batch_size 32 \
        --output_json "${OUT_IOU_DIR}/victsd_${NAME}.json"
    fi
  done
fi

echo "=== [3/3] Updating Table 4 with Gold IoU ==="
python scripts/build_paper_artifacts.py --gold_iou_dir "${OUT_IOU_DIR}" --out_dir results_paper_ready
echo "Done! Gold IoU artifacts saved -> ${OUT_IOU_DIR}"
