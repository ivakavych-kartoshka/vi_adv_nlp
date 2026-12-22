"""Comprehensive Evaluation Script for ViAdv-NLP:
Evaluates Robustness (Clean/Adv Macro-F1, Delta-F1), Benign Adversarial Safety (FPR/Flip),
Evidence Span IoU, ERASER Faithfulness (Comprehensiveness & Sufficiency), and Inference Latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.text_normalizer import ClassicalVietnameseNormalizer
from src.data.dataset import ViAdvCollator, ViAdvDataset, load_jsonl, segment_vietnamese_words
from src.eval.metrics import (
    compute_benign_adversarial_metrics,
    compute_classification_metrics,
    compute_corpus_evidence_iou,
    compute_faithfulness_metrics,
    compute_robustness_drop,
    measure_inference_latency,
)
from src.models.evidence_robust_model import (
    EvidenceGroundedClassifier,
    encode_words_with_alignment,
    pool_token_scores_to_words,
)
from src.models.factory import StandardEncoderClassifier, build_model
from src.transforms.vi_adversarial import ViAdversarialTransformer


def _predict_with_word_scores(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_adv_input: bool = False,
    need_word_scores: bool = False,
    word_agg: str = "mean",
) -> Tuple[List[int], List[int], List[float], List[List[str]], List[List[float]]]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    pred_probs: List[float] = []
    all_words: List[List[str]] = []
    all_word_scores: List[List[float]] = []

    is_standard = isinstance(model, StandardEncoderClassifier)

    for batch in loader:
        ids = batch["input_ids_adv" if use_adv_input else "input_ids_clean"].to(device)
        mask = batch["attention_mask_adv" if use_adv_input else "attention_mask_clean"].to(device)
        wids = batch["word_ids_adv" if use_adv_input else "word_ids_clean"].to(device)
        words_batch = batch["adv_words" if use_adv_input else "clean_words"]

        if need_word_scores and is_standard:
            logits, tok_scores = model.compute_posthoc_token_scores(ids, mask)
        else:
            with torch.no_grad():
                logits, tok_scores, _ = model(ids, mask)

        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)
        max_p = probs.gather(1, preds.unsqueeze(1)).squeeze(-1)

        y_true.extend(batch["labels"].tolist())
        y_pred.extend(preds.cpu().tolist())
        pred_probs.extend(max_p.cpu().tolist())
        all_words.extend(words_batch)

        if need_word_scores:
            w_scores, _ = pool_token_scores_to_words(tok_scores, wids, batch["max_words"], agg=word_agg)
            w_scores_cpu = w_scores.cpu().tolist()
            for w_list, sc_list in zip(words_batch, w_scores_cpu):
                all_word_scores.append(sc_list[: len(w_list)])

    return y_true, y_pred, pred_probs, all_words, all_word_scores


@torch.no_grad()
def _score_word_lists_for_targets(
    model: torch.nn.Module,
    tokenizer: Any,
    word_lists: List[List[str]],
    target_classes: List[int],
    device: torch.device,
    max_length: int,
    batch_size: int = 32,
) -> List[float]:
    """Return p(target_class | modified_words) for Faithfulness Comprehensiveness/Sufficiency."""
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    probs_out: List[float] = []

    for start in range(0, len(word_lists), batch_size):
        chunk_words = word_lists[start : start + batch_size]
        chunk_targets = target_classes[start : start + batch_size]

        encs = [
            encode_words_with_alignment(tokenizer, w if w else ["."], max_length=max_length) for w in chunk_words
        ]
        max_len = max(len(e["input_ids"]) for e in encs)
        input_ids = torch.tensor(
            [e["input_ids"] + [pad_id] * (max_len - len(e["input_ids"])) for e in encs],
            dtype=torch.long,
            device=device,
        )
        attn_mask = torch.tensor(
            [e["attention_mask"] + [0] * (max_len - len(e["attention_mask"])) for e in encs],
            dtype=torch.long,
            device=device,
        )
        logits, _, _ = model(input_ids, attn_mask)
        probs = F.softmax(logits, dim=-1)
        tgt = torch.tensor(chunk_targets, dtype=torch.long, device=device)
        sel = probs.gather(1, tgt.unsqueeze(1)).squeeze(-1)
        probs_out.extend(sel.cpu().tolist())

    return probs_out


def evaluate_faithfulness(
    model: torch.nn.Module,
    tokenizer: Any,
    words_list: List[List[str]],
    word_scores_list: List[List[float]],
    orig_preds: List[int],
    orig_probs: List[float],
    device: torch.device,
    max_length: int,
    k_ratios: Tuple[float, ...] = (0.1, 0.2, 0.3),
    max_samples: int = 300,
) -> Dict[str, float]:
    n = min(len(words_list), max_samples)
    if n == 0:
        return {}

    sub_words = words_list[:n]
    sub_scores = word_scores_list[:n]
    sub_preds = orig_preds[:n]
    sub_orig_probs = orig_probs[:n]

    comp_probs_by_k: Dict[float, List[float]] = {}
    suff_probs_by_k: Dict[float, List[float]] = {}

    for k in k_ratios:
        removed_lists: List[List[str]] = []
        kept_lists: List[List[str]] = []

        for words, scores in zip(sub_words, sub_scores):
            w_len = len(words)
            if w_len <= 1:
                removed_lists.append(["."])
                kept_lists.append(words if words else ["."])
                continue
            top_m = max(1, min(w_len - 1, int(round(k * w_len))))
            ranked = sorted(range(w_len), key=lambda idx: scores[idx], reverse=True)
            top_set = set(ranked[:top_m])

            rem = [w for i, w in enumerate(words) if i not in top_set]
            kept = [w for i, w in enumerate(words) if i in top_set]
            removed_lists.append(rem if rem else ["."])
            kept_lists.append(kept if kept else ["."])

        comp_probs_by_k[k] = _score_word_lists_for_targets(
            model, tokenizer, removed_lists, sub_preds, device, max_length=max_length
        )
        suff_probs_by_k[k] = _score_word_lists_for_targets(
            model, tokenizer, kept_lists, sub_preds, device, max_length=max_length
        )

    return compute_faithfulness_metrics(sub_orig_probs, comp_probs_by_k, suff_probs_by_k)


def extract_predicted_spans(
    words_list: List[List[str]],
    word_scores_list: List[List[float]],
    preds: List[int],
    clean_label: int = 0,
    threshold: float = 0.5,
) -> List[List[str]]:
    pred_spans: List[List[str]] = []
    for words, scores, pred in zip(words_list, word_scores_list, preds):
        if pred == clean_label or not words:
            pred_spans.append([])
            continue
        selected = [w for w, s in zip(words, scores) if s >= threshold]
        if not selected and scores:
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            selected = [words[best_idx]]
        pred_spans.append(selected)
    return pred_spans


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained ViAdv-NLP checkpoint.")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--clean_test", type=str, required=True)
    parser.add_argument("--adv_dir", type=str, default=None, help="Folder with fixed {dataset}_test_{method}_s{sev}.jsonl")
    parser.add_argument("--dataset_name", type=str, default="uit_vsfc")
    parser.add_argument("--severities", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--apply_text_norm", action="store_true", help="Apply ClassicalVietnameseNormalizer at inference (Baseline #2)")
    parser.add_argument("--use_word_seg", action="store_true", help="Enable pyvi Vietnamese word segmentation")
    parser.add_argument("--clean_label", type=int, default=0, help="Label ID for benign/clean class (for Benign Adv FPR)")
    parser.add_argument("--evid_threshold", type=float, default=0.5)
    parser.add_argument("--eval_faithfulness", action="store_true")
    parser.add_argument("--faithfulness_samples", type=int, default=300)
    parser.add_argument("--measure_latency", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    with open(ckpt_dir / "train_config.json", "r", encoding="utf-8") as f:
        train_cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = train_cfg["backbone"]
    mode = train_cfg["mode"]
    num_labels = int(train_cfg["num_labels"])
    max_length = int(train_cfg.get("max_length", 256))
    word_agg = train_cfg.get("word_agg", "mean")

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    collator = ViAdvCollator(pad_token_id=tokenizer.pad_token_id)
    model = build_model(mode, backbone, num_labels, dropout=float(train_cfg.get("dropout", 0.1))).to(device)
    state_dict = torch.load(ckpt_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    use_norm = args.apply_text_norm or (mode == "text_norm")
    use_word_seg = args.use_word_seg or bool(train_cfg.get("use_word_seg", False))
    normalizer = ClassicalVietnameseNormalizer() if use_norm else None

    # 1. Evaluate Clean Test
    clean_records = load_jsonl(args.clean_test)
    if args.max_test_samples:
        clean_records = clean_records[: args.max_test_samples]
    has_gold_spans = any(r.get("evidence") for r in clean_records)

    clean_ds = ViAdvDataset(
        clean_records,
        tokenizer=tokenizer,
        max_length=max_length,
        is_train=False,
        use_adv_view=False,
        normalizer=normalizer,
        use_word_seg=use_word_seg,
    )
    clean_loader = DataLoader(clean_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    need_scores = args.eval_faithfulness or has_gold_spans
    y_true_c, y_pred_c, probs_c, words_c, wscores_c = _predict_with_word_scores(
        model, clean_loader, device, use_adv_input=False, need_word_scores=need_scores, word_agg=word_agg
    )
    clean_metrics = compute_classification_metrics(y_true_c, y_pred_c)
    clean_f1 = clean_metrics["macro_f1"]
    predictions_dump: Dict[str, Dict[str, List[int]]] = {
        "clean": {"y_true": y_true_c, "y_pred": y_pred_c}
    }

    results: Dict[str, Any] = {
        "checkpoint_dir": str(ckpt_dir),
        "mode": mode,
        "backbone": backbone,
        "apply_text_norm": use_norm,
        "num_test_samples": len(clean_records),
        "clean": clean_metrics,
        "adversarial": {},
    }

    if has_gold_spans:
        gold_c = [r.get("evidence", []) for r in clean_records]
        pred_spans_c = extract_predicted_spans(words_c, wscores_c, y_pred_c, args.clean_label, args.evid_threshold)
        results["clean"]["evidence_iou"] = compute_corpus_evidence_iou(gold_c, pred_spans_c)

    if args.eval_faithfulness:
        results["clean"]["faithfulness"] = evaluate_faithfulness(
            model, tokenizer, words_c, wscores_c, y_pred_c, probs_c,
            device=device, max_length=max_length, max_samples=args.faithfulness_samples,
        )

    # 2. Measure Inference Latency (GPU forward + End-to-End CPU RuleNorm/Tokenization + GPU forward)
    if args.measure_latency:
        sample_batches = [b for idx, b in enumerate(clean_loader) if idx < 4]
        n_lat_samples = sum(len(b["labels"]) for b in sample_batches)
        lat_raw_texts = [r["text"] for r in clean_records[:n_lat_samples]]

        @torch.no_grad()
        def _run_infer_model_only() -> None:
            for b in sample_batches:
                model(b["input_ids_clean"].to(device), b["attention_mask_clean"].to(device))

        model_lat = measure_inference_latency(
            _run_infer_model_only,
            num_samples=n_lat_samples,
            warmup_runs=2,
            timed_runs=5,
            use_cuda=(device.type == "cuda"),
        )

        norm_ms_per_sample = 0.0
        if normalizer is not None and lat_raw_texts:
            for _ in range(2):
                _ = [normalizer.normalize(t) for t in lat_raw_texts]
            t_norm0 = time.perf_counter()
            for _ in range(5):
                _ = [normalizer.normalize(t) for t in lat_raw_texts]
            norm_elapsed = time.perf_counter() - t_norm0
            norm_ms_per_sample = (norm_elapsed / max(len(lat_raw_texts) * 5, 1)) * 1000.0

        @torch.no_grad()
        def _run_infer_e2e() -> None:
            for start in range(0, len(lat_raw_texts), args.batch_size):
                chunk_texts = lat_raw_texts[start : start + args.batch_size]
                if normalizer is not None:
                    chunk_texts = [normalizer.normalize(t) for t in chunk_texts]
                word_lists = [
                    (segment_vietnamese_words(t) if use_word_seg else t.split()) or ["."]
                    for t in chunk_texts
                ]
                encs = [encode_words_with_alignment(tokenizer, w, max_length=max_length) for w in word_lists]
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                max_len = max(len(e["input_ids"]) for e in encs)
                ids = torch.tensor(
                    [e["input_ids"] + [pad_id] * (max_len - len(e["input_ids"])) for e in encs],
                    dtype=torch.long,
                    device=device,
                )
                mask = torch.tensor(
                    [e["attention_mask"] + [0] * (max_len - len(e["attention_mask"])) for e in encs],
                    dtype=torch.long,
                    device=device,
                )
                model(ids, mask)

        e2e_lat = measure_inference_latency(
            _run_infer_e2e,
            num_samples=len(lat_raw_texts),
            warmup_runs=2,
            timed_runs=5,
            use_cuda=(device.type == "cuda"),
        )
        results["latency"] = {
            **model_lat,
            "model_ms_per_sample": model_lat["ms_per_sample"],
            "norm_ms_per_sample": round(norm_ms_per_sample, 4),
            "end_to_end_ms_per_sample": round(e2e_lat["ms_per_sample"], 4),
            "end_to_end_samples_per_sec": round(e2e_lat["samples_per_sec"], 2),
        }

    # 3. Evaluate Fixed Adversarial Splits
    print(f"\n=== Evaluation Summary ({mode} | norm={use_norm} | {backbone}) ===")
    print(f"{'Split':30s} | {'Macro-F1':>8s} | {'Delta-F1':>8s} | {'Benign-FPR':>10s} | {'Comp':>6s} | {'Suff':>6s}")
    print("-" * 82)
    c_comp = results["clean"].get("faithfulness", {}).get("comprehensiveness")
    c_suff = results["clean"].get("faithfulness", {}).get("sufficiency")
    print(
        f"{'clean':30s} | {clean_f1*100:7.2f}% | {'0.00%':>8s} | {'-':>10s} | "
        f"{(f'{c_comp:.3f}' if c_comp is not None else '-'):>6s} | "
        f"{(f'{c_suff:.3f}' if c_suff is not None else '-'):>6s}"
    )

    if args.adv_dir:
        adv_dir = Path(args.adv_dir)
        for method in ViAdversarialTransformer.METHODS:
            for sev in args.severities:
                split_key = f"{method}_s{sev}"
                adv_path = adv_dir / f"{args.dataset_name}_test_{split_key}.jsonl"
                if not adv_path.exists():
                    gold_alt = adv_dir / f"{args.dataset_name}_gold_test_{split_key}.jsonl"
                    if gold_alt.exists():
                        adv_path = gold_alt
                    else:
                        continue
                adv_records = load_jsonl(adv_path)
                if args.max_test_samples:
                    adv_records = adv_records[: args.max_test_samples]

                adv_ds = ViAdvDataset(
                    adv_records,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    is_train=False,
                    use_adv_view=False,
                    use_precomputed_adv=True,
                    normalizer=normalizer,
                    use_word_seg=use_word_seg,
                )
                adv_loader = DataLoader(adv_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

                y_true_a, y_pred_a, probs_a, words_a, wscores_a = _predict_with_word_scores(
                    model,
                    adv_loader,
                    device,
                    use_adv_input=(not use_norm),
                    need_word_scores=need_scores,
                    word_agg=word_agg,
                )
                predictions_dump[split_key] = {"y_true": y_true_a, "y_pred": y_pred_a}
                cls_m = compute_classification_metrics(y_true_a, y_pred_a)
                drop_m = compute_robustness_drop(clean_f1, cls_m["macro_f1"])
                benign_m = compute_benign_adversarial_metrics(
                    y_true_a, y_pred_c, y_pred_a, clean_label=args.clean_label
                )

                split_res: Dict[str, Any] = {
                    **cls_m,
                    **drop_m,
                    "benign_adversarial": benign_m,
                }

                if has_gold_spans:
                    gold_a = [r.get("adv_evidence", r.get("evidence", [])) for r in adv_records]
                    pred_spans_a = extract_predicted_spans(
                        words_a, wscores_a, y_pred_a, args.clean_label, args.evid_threshold
                    )
                    split_res["evidence_iou"] = compute_corpus_evidence_iou(gold_a, pred_spans_a)

                # Evaluate faithfulness on compound_attack & severity 3 (or all if small)
                if args.eval_faithfulness and (method == "compound_attack" or args.max_test_samples is not None):
                    split_res["faithfulness"] = evaluate_faithfulness(
                        model, tokenizer, words_a, wscores_a, y_pred_a, probs_a,
                        device=device, max_length=max_length, max_samples=args.faithfulness_samples,
                    )

                results["adversarial"][split_key] = split_res
                f_comp = split_res.get("faithfulness", {}).get("comprehensiveness")
                f_suff = split_res.get("faithfulness", {}).get("sufficiency")
                print(
                    f"{split_key:30s} | {cls_m['macro_f1']*100:7.2f}% | {drop_m['delta_f1']*100:+7.2f}% | "
                    f"{benign_m['benign_fpr_adv']*100:9.2f}% | "
                    f"{(f'{f_comp:.3f}' if f_comp is not None else '-'):>6s} | "
                    f"{(f'{f_suff:.3f}' if f_suff is not None else '-'):>6s}"
                )

    out_json = Path(args.output_json) if args.output_json else (
        ckpt_dir / ("eval_results_norm.json" if use_norm and mode != "text_norm" else "eval_results.json")
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full evaluation report -> {out_json}")

    pred_json = out_json.with_name(out_json.stem + "_predictions.json")
    with open(pred_json, "w", encoding="utf-8") as f:
        json.dump(predictions_dump, f, ensure_ascii=False)
    print(f"Saved paired predictions -> {pred_json}")


if __name__ == "__main__":
    main()