"""Unified Training Script for ViAdv-NLP (Baselines, Ablations & Evidence-Grounded Robustness)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.text_normalizer import ClassicalVietnameseNormalizer
from src.data.dataset import ViAdvCollator, ViAdvDataset, compute_class_weights, load_jsonl
from src.eval.metrics import compute_classification_metrics
from src.models.evidence_robust_model import EvidenceGroundedClassifier
from src.models.factory import build_model
from src.transforms.vi_adversarial import ViAdversarialTransformer


def resolve_effective_precision(backbone: str, requested_precision: str) -> tuple[str, bool]:
    """Force fp32 for DeBERTa / ViDeBERTa backbones due to bf16/fp16 overflow instability."""
    if "deberta" in backbone.lower():
        if requested_precision != "fp32":
            print(
                f"[WARN] Backbone '{backbone}' is DeBERTa/ViDeBERTa (unstable under {requested_precision}); "
                "forcing effective precision to fp32 (disabling autocast & GradScaler)."
            )
            return "fp32", True
        return "fp32", False
    return requested_precision, False


def assert_finite_loss(loss: torch.Tensor, epoch: int, step: int) -> None:
    """Abort immediately if loss becomes NaN or Inf to prevent saving corrupted checkpoints."""
    if not torch.isfinite(loss):
        raise RuntimeError(
            f"Non-finite loss detected at epoch={epoch}, step={step}: loss={loss.detach().item()}. "
            "Aborting training without saving corrupted checkpoint."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_dev(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_adv_input: bool = False,
) -> Dict[str, float]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []

    for batch in loader:
        ids = batch["input_ids_adv" if use_adv_input else "input_ids_clean"].to(device)
        mask = batch["attention_mask_adv" if use_adv_input else "attention_mask_clean"].to(device)
        logits, _, _ = model(ids, mask)
        preds = logits.argmax(dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(batch["labels"].tolist())

    return compute_classification_metrics(y_true, y_pred)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Vietnamese robust classification models.")
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--dev_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        default="evidence_robust",
        choices=["standard", "text_norm", "adv_train", "evidence_robust"],
    )
    parser.add_argument("--backbone", type=str, default="vinai/phobert-base-v2")
    parser.add_argument("--num_labels", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Loss hyperparameters (set to 0.0 for ablation runs)
    parser.add_argument("--alpha", type=float, default=0.5, help="KL consistency weight")
    parser.add_argument("--beta", type=float, default=0.3, help="Word-level evidence alignment weight")
    parser.add_argument("--gamma", type=float, default=0.05, help="L1 sparsity weight")
    parser.add_argument("--lambda_sup", type=float, default=0.5, help="Optional gold-span BCE weight")
    parser.add_argument("--word_agg", type=str, default="mean", choices=["mean", "max"])

    # Training setup
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_class_weights", action="store_true")
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    # Unseen-transformation holdout (RQ2) & quick dry-run caps
    parser.add_argument("--holdout_transform", type=str, default=None, choices=list(ViAdversarialTransformer.METHODS))
    parser.add_argument(
        "--strict_holdout",
        action="store_true",
        help="Exclude holdout_transform from both standalone transforms and compound_attack sub-transforms.",
    )
    parser.add_argument("--transform_profile", type=str, default="train", choices=["all", "train", "test"])
    parser.add_argument("--use_word_seg", action="store_true")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_dev_samples", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None, help="Stop training after N loader steps (smoke-test).")
    parser.add_argument(
        "--min_checkpoint_epoch",
        type=int,
        default=1,
        help="Minimum epoch index before best_model.pt can be saved (default: 1).",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_precision, forced_fp32 = resolve_effective_precision(args.backbone, args.precision)

    train_records = load_jsonl(args.train_path)
    dev_records = load_jsonl(args.dev_path)
    if args.max_train_samples:
        train_records = train_records[: args.max_train_samples]
    if args.max_dev_samples:
        dev_records = dev_records[: args.max_dev_samples]

    allowed_transforms = [m for m in ViAdversarialTransformer.METHODS if m != args.holdout_transform]
    excluded_transforms = (
        [args.holdout_transform] if (args.strict_holdout and args.holdout_transform is not None) else []
    )
    compound_subtransforms_active = [
        m
        for m in ("teencode_phonetic", "diacritic_drop", "diacritic_swap", "obfuscation_leetspeak")
        if m not in excluded_transforms
    ]
    normalizer = ClassicalVietnameseNormalizer() if args.mode == "text_norm" else None
    use_adv_view = args.mode in ("adv_train", "evidence_robust")

    print(f"=== Training ViAdv-NLP ===")
    print(
        f"Mode: {args.mode} | Backbone: {args.backbone} | Device: {device} | "
        f"Precision: {effective_precision} (requested={args.precision})"
    )
    print(f"Train samples: {len(train_records)} | Dev samples: {len(dev_records)}")
    if args.holdout_transform:
        print(
            f"Unseen-Transform Holdout: excluding '{args.holdout_transform}' "
            f"(strict_holdout={args.strict_holdout}, active_compound={compound_subtransforms_active})"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    collator = ViAdvCollator(pad_token_id=tokenizer.pad_token_id)

    train_ds = ViAdvDataset(
        train_records,
        tokenizer=tokenizer,
        max_length=args.max_length,
        is_train=True,
        use_adv_view=use_adv_view,
        allowed_transforms=allowed_transforms,
        severities=(1, 2, 3),
        normalizer=normalizer,
        seed=args.seed,
        transform_profile=args.transform_profile,
        use_word_seg=args.use_word_seg,
        excluded_transforms=excluded_transforms,
    )
    dev_clean_ds = ViAdvDataset(
        dev_records,
        tokenizer=tokenizer,
        max_length=args.max_length,
        is_train=False,
        use_adv_view=False,
        normalizer=normalizer,
        seed=args.seed,
        use_word_seg=args.use_word_seg,
    )
    # Fixed dev adversarial set (compound_attack s=2) for checkpoint selection under robust modes
    dev_adv_ds: Optional[ViAdvDataset] = None
    if use_adv_view:
        dev_t = ViAdversarialTransformer(
            seed=args.seed + 999,
            profile="test",
            excluded_transforms=excluded_transforms,
        )
        dev_adv_records = []
        for r in dev_records:
            res = dev_t.transform_aligned(r["text"], r.get("evidence", []), method="compound_attack", severity=2)
            rec = dict(r)
            rec["adv_text"] = res.adv_text
            rec["clean_words"] = res.clean_words
            rec["adv_words"] = res.adv_words
            dev_adv_records.append(rec)
        dev_adv_ds = ViAdvDataset(
            dev_adv_records,
            tokenizer=tokenizer,
            max_length=args.max_length,
            is_train=False,
            use_adv_view=False,
            use_precomputed_adv=True,
            seed=args.seed,
            use_word_seg=args.use_word_seg,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
    )
    dev_clean_loader = DataLoader(
        dev_clean_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
    )
    dev_adv_loader = (
        DataLoader(
            dev_adv_ds,
            batch_size=args.batch_size * 2,
            shuffle=False,
            collate_fn=collator,
            num_workers=args.num_workers,
        )
        if dev_adv_ds is not None
        else None
    )

    model = build_model(args.mode, args.backbone, args.num_labels, args.dropout).to(device)
    class_weights = (
        compute_class_weights(train_records, args.num_labels).to(device) if args.use_class_weights else None
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(len(train_loader) // max(args.grad_accum, 1), 1)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, max(1, args.max_steps // max(args.grad_accum, 1)))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda" and effective_precision in ("fp16", "bf16")
    amp_dtype = torch.bfloat16 if effective_precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and effective_precision == "fp16"))

    # Save training configuration for eval.py
    config_payload = vars(args).copy()
    config_payload["requested_precision"] = args.precision
    config_payload["precision"] = effective_precision
    config_payload["forced_fp32"] = forced_fp32
    config_payload["strict_holdout"] = bool(args.strict_holdout)
    config_payload["excluded_transforms"] = excluded_transforms
    config_payload["allowed_transforms"] = allowed_transforms
    config_payload["compound_subtransforms_active"] = compound_subtransforms_active
    with open(out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    best_score = -1.0
    history: List[Dict[str, Any]] = []
    global_step = 0
    stop_early = False

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        # Fresh reproducible adversarial views per epoch
        train_ds.rng.seed(args.seed + epoch * 101)
        train_ds.transformer.rng.seed(args.seed + epoch * 101)

        model.train()
        optimizer.zero_grad()
        running: Dict[str, float] = {"loss": 0.0, "l_cls": 0.0, "l_cons": 0.0, "l_evid": 0.0, "l_sparse": 0.0}
        n_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            ids_c = batch["input_ids_clean"].to(device)
            mask_c = batch["attention_mask_clean"].to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                if args.mode in ("standard", "text_norm"):
                    logits_c, _, _ = model(ids_c, mask_c)
                    loss = F.cross_entropy(logits_c, labels, weight=class_weights)
                    loss_items = {"loss": loss, "l_cls": loss.detach()}
                elif args.mode == "adv_train":
                    ids_a = batch["input_ids_adv"].to(device)
                    mask_a = batch["attention_mask_adv"].to(device)
                    logits_c, _, _ = model(ids_c, mask_c)
                    logits_a, _, _ = model(ids_a, mask_a)
                    loss = 0.5 * (
                        F.cross_entropy(logits_c, labels, weight=class_weights)
                        + F.cross_entropy(logits_a, labels, weight=class_weights)
                    )
                    loss_items = {"loss": loss, "l_cls": loss.detach()}
                else:
                    ids_a = batch["input_ids_adv"].to(device)
                    mask_a = batch["attention_mask_adv"].to(device)
                    logits_c, evid_c, _ = model(ids_c, mask_c)
                    logits_a, evid_a, _ = model(ids_a, mask_a)
                    loss_items = EvidenceGroundedClassifier.compute_joint_loss(
                        logits_clean=logits_c,
                        logits_adv=logits_a,
                        evid_clean=evid_c,
                        evid_adv=evid_a,
                        mask_clean=mask_c,
                        mask_adv=mask_a,
                        word_ids_clean=batch["word_ids_clean"].to(device),
                        word_ids_adv=batch["word_ids_adv"].to(device),
                        labels=labels,
                        max_words=batch["max_words"],
                        alpha=args.alpha,
                        beta=args.beta,
                        gamma=args.gamma,
                        lambda_sup=args.lambda_sup,
                        gold_word_mask=batch["gold_word_mask"].to(device),
                        has_gold=batch["has_gold"].to(device),
                        class_weights=class_weights,
                        word_agg=args.word_agg,
                    )
                    loss = loss_items["loss"]

                scaled_loss = loss / max(args.grad_accum, 1)

            assert_finite_loss(loss, epoch=epoch, step=step)
            scaler.scale(scaled_loss).backward()

            global_step += 1
            reached_max = args.max_steps is not None and global_step >= args.max_steps

            if step % args.grad_accum == 0 or step == len(train_loader) or reached_max:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            for k in running:
                if k in loss_items:
                    running[k] += float(loss_items[k].item())
            n_steps += 1

            if reached_max:
                stop_early = True
                break

        avg_losses = {k: round(v / max(n_steps, 1), 4) for k, v in running.items()}
        dev_clean_m = evaluate_dev(model, dev_clean_loader, device, use_adv_input=False)
        dev_adv_m = (
            evaluate_dev(model, dev_adv_loader, device, use_adv_input=True) if dev_adv_loader is not None else None
        )

        # Checkpoint selection score: balanced clean+adv Macro-F1 for robust modes, clean Macro-F1 otherwise
        if dev_adv_m is not None:
            sel_score = 0.5 * (dev_clean_m["macro_f1"] + dev_adv_m["macro_f1"])
        else:
            sel_score = dev_clean_m["macro_f1"]

        elapsed = time.perf_counter() - t0
        rec_ep = {
            "epoch": epoch,
            "elapsed_sec": round(elapsed, 2),
            "train_losses": avg_losses,
            "dev_clean": dev_clean_m,
            "dev_adv_compound_s2": dev_adv_m,
            "selection_score": sel_score,
        }
        history.append(rec_ep)

        adv_str = f" | Dev Adv-F1={dev_adv_m['macro_f1']*100:.2f}%" if dev_adv_m else ""
        print(
            f"[Epoch {epoch}/{args.epochs}] ({elapsed:.1f}s) "
            f"Loss={avg_losses['loss']:.4f} (cls={avg_losses['l_cls']:.4f}, "
            f"cons={avg_losses['l_cons']:.4f}, evid={avg_losses['l_evid']:.4f}) | "
            f"Dev Clean-F1={dev_clean_m['macro_f1']*100:.2f}%{adv_str}"
        )

        if epoch >= args.min_checkpoint_epoch and sel_score > best_score:
            best_score = sel_score
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            print(f"  -> Saved new best checkpoint (score={best_score*100:.2f}%)")

        if stop_early:
            print(f"Stopping early after reaching --max_steps={args.max_steps}.")
            break

    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Training complete. Artifacts saved to: {out_dir}")


if __name__ == "__main__":
    main()