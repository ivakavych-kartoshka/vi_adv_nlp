"""PyTorch Dataset and Collator for Evidence-Grounded Vietnamese Robustness."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset

from src.baselines.text_normalizer import BaseTextNormalizer
from src.models.evidence_robust_model import encode_words_with_alignment
from src.transforms.vi_adversarial import ViAdversarialTransformer, locate_evidence_word_mask


def segment_vietnamese_words(text: str) -> List[str]:
    try:
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize(text).split()
    except ImportError as exc:
        raise ImportError("Install pyvi (`pip install pyvi`) to enable --use_word_seg.") from exc


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_class_weights(records: Sequence[Dict[str, Any]], num_labels: int) -> torch.Tensor:
    """Balanced inverse-frequency class weights (important for imbalanced ViHSD/ViCTSD)."""
    counts = Counter(int(r["label"]) for r in records)
    total = sum(counts.values())
    weights = []
    for cls_id in range(num_labels):
        c = counts.get(cls_id, 1)
        weights.append(total / (num_labels * max(c, 1)))
    return torch.tensor(weights, dtype=torch.float32)


class ViAdvDataset(Dataset):
    """Unified dataset supporting:
      - Training with dynamic on-the-fly adversarial view generation (paired clean + adv)
      - Holdout transform exclusion for Unseen Transformation generalization (RQ2)
      - Evaluation on clean or pre-generated fixed adversarial splits
      - Optional Text Normalization baseline preprocessing
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: Any,
        max_length: int = 256,
        is_train: bool = True,
        use_adv_view: bool = True,
        use_precomputed_adv: bool = False,
        allowed_transforms: Optional[Sequence[str]] = None,
        severities: Sequence[int] = (1, 2, 3),
        normalizer: Optional[BaseTextNormalizer] = None,
        seed: int = 42,
        transform_profile: str = "all",
        use_word_seg: bool = False,
        excluded_transforms: Optional[Sequence[str]] = None,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_train = is_train
        self.use_adv_view = use_adv_view
        self.use_precomputed_adv = use_precomputed_adv
        self.excluded_transforms = set(excluded_transforms or ())
        base_allowed = list(allowed_transforms or ViAdversarialTransformer.METHODS)
        self.allowed_transforms = [m for m in base_allowed if m not in self.excluded_transforms]
        if self.use_adv_view and not self.allowed_transforms:
            raise ValueError("allowed_transforms cannot be empty when use_adv_view=True")
        self.severities = list(severities)
        self.normalizer = normalizer
        self.use_word_seg = use_word_seg
        self.rng = random.Random(seed)
        self.transformer = ViAdversarialTransformer(
            seed=seed,
            profile=transform_profile,
            excluded_transforms=self.excluded_transforms,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.records[idx]
        clean_text = item["text"]
        label = int(item["label"])
        evidence_spans = item.get("evidence", []) or []

        if self.normalizer is not None:
            # Classical Text Normalization baseline path
            target_text = item["adv_text"] if (self.use_precomputed_adv and "adv_text" in item) else clean_text
            norm_text = self.normalizer.normalize(target_text)
            clean_words = norm_text.split() or ["."]
            adv_words = clean_words
            gold_mask = [0] * len(clean_words)
            has_gold = False
        elif self.use_precomputed_adv and "adv_text" in item:
            # Fixed adversarial evaluation split
            clean_words = item.get("clean_words") or clean_text.split() or ["."]
            adv_words = item.get("adv_words") or item["adv_text"].split() or ["."]
            gold_mask = locate_evidence_word_mask(clean_words, evidence_spans)
            has_gold = any(gold_mask)
        elif self.use_adv_view:
            # Dynamic paired (clean, adv) view for training
            method = self.rng.choice(self.allowed_transforms)
            severity = self.rng.choice(self.severities)
            res = self.transformer.transform_aligned(
                clean_text,
                evidence_spans=evidence_spans,
                method=method,
                severity=severity,
            )
            clean_words = res.clean_words or ["."]
            adv_words = res.adv_words or ["."]
            gold_mask = res.clean_evidence_mask if res.clean_words else [0]
            has_gold = any(gold_mask)
        else:
            # Clean-only path (standard fine-tuning or clean evaluation)
            clean_words = clean_text.split() or ["."]
            adv_words = clean_words
            gold_mask = locate_evidence_word_mask(clean_words, evidence_spans)
            has_gold = any(gold_mask)

        if self.use_word_seg:
            clean_words = segment_vietnamese_words(" ".join(clean_words)) or ["."]
            adv_words = clean_words if (adv_words is clean_words) else (segment_vietnamese_words(" ".join(adv_words)) or ["."])

        enc_clean = encode_words_with_alignment(self.tokenizer, clean_words, max_length=self.max_length)
        enc_adv = (
            enc_clean
            if (adv_words is clean_words)
            else encode_words_with_alignment(self.tokenizer, adv_words, max_length=self.max_length)
        )

        return {
            "id": item.get("id", str(idx)),
            "label": label,
            "clean_words": clean_words,
            "adv_words": adv_words,
            "input_ids_clean": enc_clean["input_ids"],
            "attention_mask_clean": enc_clean["attention_mask"],
            "word_ids_clean": enc_clean["word_ids"],
            "input_ids_adv": enc_adv["input_ids"],
            "attention_mask_adv": enc_adv["attention_mask"],
            "word_ids_adv": enc_adv["word_ids"],
            "gold_word_mask": gold_mask,
            "has_gold": has_gold,
        }


class ViAdvCollator:
    """Dynamic batch padding preserving aligned word_ids (-1 on special/pad tokens)."""

    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = pad_token_id if pad_token_id is not None else 0

    @staticmethod
    def _pad_2d(seqs: List[List[int]], pad_val: int) -> torch.Tensor:
        max_len = max(len(s) for s in seqs)
        padded = [s + [pad_val] * (max_len - len(s)) for s in seqs]
        return torch.tensor(padded, dtype=torch.long)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_words = max(max(len(x["clean_words"]), len(x["adv_words"])) for x in batch)
        max_words = max(max_words, 1)

        gold_padded = [
            x["gold_word_mask"][:max_words] + [0] * max(0, max_words - len(x["gold_word_mask"]))
            for x in batch
        ]

        return {
            "ids": [x["id"] for x in batch],
            "clean_words": [x["clean_words"] for x in batch],
            "adv_words": [x["adv_words"] for x in batch],
            "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long),
            "input_ids_clean": self._pad_2d([x["input_ids_clean"] for x in batch], self.pad_token_id),
            "attention_mask_clean": self._pad_2d([x["attention_mask_clean"] for x in batch], 0),
            "word_ids_clean": self._pad_2d([x["word_ids_clean"] for x in batch], -1),
            "input_ids_adv": self._pad_2d([x["input_ids_adv"] for x in batch], self.pad_token_id),
            "attention_mask_adv": self._pad_2d([x["attention_mask_adv"] for x in batch], 0),
            "word_ids_adv": self._pad_2d([x["word_ids_adv"] for x in batch], -1),
            "gold_word_mask": torch.tensor(gold_padded, dtype=torch.float32),
            "has_gold": torch.tensor([x["has_gold"] for x in batch], dtype=torch.bool),
            "max_words": max_words,
        }