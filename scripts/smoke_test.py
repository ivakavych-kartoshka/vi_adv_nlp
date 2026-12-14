"""End-to-end Smoke Test for Beyond Text Normalization (ViAdv-Transform + Evidence-Grounded Robustness)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import compute_classification_metrics, compute_evidence_iou
from src.models.evidence_robust_model import MockEvidenceRobustModel, MockNormalizationBaseline
from src.transforms.vi_adversarial import ViAdversarialTransformer


SAMPLE_DATA = [
    {
        "text": "Bọn này ngu quá không biết gì mà cứ nói nhiều",
        "label": 1,
        "evidence": ["ngu"],
    },
    {
        "text": "Đồ rác rưởi lừa đảo người khác rồi sẽ chết sớm thôi",
        "label": 1,
        "evidence": ["rác", "lừa", "đảo", "chết"],
    },
    {
        "text": "Mày chửi tao cái gì vậy đồ ngu",
        "label": 1,
        "evidence": ["chửi", "ngu"],
    },
    {
        "text": "Sản phẩm này dùng được lắm giao hàng nhanh và đóng gói cẩn thận",
        "label": 0,
        "evidence": [],
    },
    {
        "text": "Cảm ơn bạn đã chia sẻ thông tin hữu ích cho mọi người",
        "label": 0,
        "evidence": [],
    },
    {
        "text": "Hôm nay trời mát mẻ rất thích hợp để đi dạo công viên",
        "label": 0,
        "evidence": [],
    },
]


def evaluate_suite(method: str, severity: int = 2) -> None:
    transformer = ViAdversarialTransformer(seed=42)
    norm_model = MockNormalizationBaseline()
    robust_model = MockEvidenceRobustModel()

    y_true = []
    norm_preds, robust_preds = [], []
    norm_ious, robust_ious = [], []

    for row in SAMPLE_DATA:
        if method == "clean":
            txt = row["text"]
            gold_evid = row["evidence"]
        else:
            txt, gold_evid = transformer.transform_with_evidence_alignment(
                row["text"], row["evidence"], method=method, severity=severity
            )

        y_true.append(row["label"])

        n_lbl, n_evid = norm_model.predict_with_evidence(txt)
        r_lbl, r_evid = robust_model.predict_with_evidence(txt)

        norm_preds.append(n_lbl)
        robust_preds.append(r_lbl)
        norm_ious.append(compute_evidence_iou(gold_evid, n_evid))
        robust_ious.append(compute_evidence_iou(gold_evid, r_evid))

    m_norm = compute_classification_metrics(y_true, norm_preds)
    m_rob = compute_classification_metrics(y_true, robust_preds)
    avg_n_iou = sum(norm_ious) / len(norm_ious)
    avg_r_iou = sum(robust_ious) / len(robust_ious)

    print(
        f"[{method:21s}] "
        f"TextNorm F1={m_norm['macro_f1']*100:5.1f}% (Evid-IoU={avg_n_iou:.2f}) || "
        f"EvidenceRobust F1={m_rob['macro_f1']*100:5.1f}% (Evid-IoU={avg_r_iou:.2f})"
    )


def main() -> None:
    print("=== ViAdv-NLP End-to-End Smoke Test ===\n")
    transformer = ViAdversarialTransformer(seed=42)
    demo = SAMPLE_DATA[1]["text"]
    print(f"Original : {demo}")
    for m in ["diacritic_drop", "diacritic_swap", "teencode_phonetic", "obfuscation_leetspeak", "compound_attack"]:
        print(f"  -> {m:21s}: {transformer.transform(demo, method=m, severity=3)}")
    print()

    for m in ["clean", "diacritic_drop", "diacritic_swap", "teencode_phonetic", "obfuscation_leetspeak", "compound_attack"]:
        evaluate_suite(m, severity=3)


if __name__ == "__main__":
    main()
