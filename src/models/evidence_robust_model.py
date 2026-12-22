"""Evidence-Grounded Robust Vietnamese Classifier:
- Cross-backbone word-to-subword tokenizer alignment (PhoBERT-v2, ViDeBERTa, XLM-R)
- Word-level Evidence Alignment Loss handling L != L_tilde
- Optional semi-supervised gold-span BCE branch
- Lightweight CPU smoke-test baselines preserved for quick verification
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.transforms.vi_adversarial import strip_vietnamese_diacritics


def encode_words_with_alignment(
    tokenizer: Any,
    words: List[str],
    max_length: int = 256,
) -> Dict[str, List[int]]:
    """Tokenize a list of pre-split words and return aligned word_ids for every subword.
    Works identically for slow tokenizers (vinai/phobert-base-v2) and fast tokenizers
    (Fsoft-AIC/videberta-base, xlm-roberta-base).
    """
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id

    input_ids: List[int] = [cls_id]
    word_ids: List[int] = [-1]

    budget = max_length - 2
    for w_idx, word in enumerate(words):
        # Preserve leading space for SentencePiece / byte-level BPE models when w_idx > 0
        piece_text = f" {word}" if w_idx > 0 else word
        sub_ids = tokenizer.encode(piece_text, add_special_tokens=False)
        if not sub_ids:
            sub_ids = tokenizer.encode(word, add_special_tokens=False)
        if not sub_ids:
            continue
        if len(input_ids) - 1 + len(sub_ids) > budget:
            remaining = budget - (len(input_ids) - 1)
            if remaining > 0:
                input_ids.extend(sub_ids[:remaining])
                word_ids.extend([w_idx] * remaining)
            break
        input_ids.extend(sub_ids)
        word_ids.extend([w_idx] * len(sub_ids))

    input_ids.append(sep_id)
    word_ids.append(-1)
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "word_ids": word_ids,
    }


# --- 1. Full PyTorch / HuggingFace Architecture (GPU Training on EC2) ---
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    def pool_token_scores_to_words(
        token_scores: torch.Tensor,
        word_ids: torch.Tensor,
        max_words: int,
        agg: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate subword-level rationale mask m in [0,1]^L to word-level scores in [0,1]^W.
        Args:
            token_scores: (B, L) rationale probabilities in [0, 1]
            word_ids:     (B, L) long tensor with word index in [0, max_words-1], -1 for special/pad
            max_words:    W, max word count in batch
            agg:          'mean' (default, smooth gradients) or 'max'
        Returns:
            word_scores:  (B, W) in [0, 1]
            word_mask:    (B, W) float mask (1.0 where word exists, 0.0 for pad)
        """
        bsz = token_scores.size(0)
        device = token_scores.device
        dtype = token_scores.dtype

        valid = (word_ids >= 0) & (word_ids < max_words)
        safe_ids = word_ids.clamp(min=0, max=max(max_words - 1, 0))

        word_cnt = torch.zeros(bsz, max_words, device=device, dtype=dtype)
        word_cnt.scatter_add_(1, safe_ids, valid.to(dtype))
        word_mask = (word_cnt > 0).to(dtype)

        if agg == "mean":
            word_sum = torch.zeros(bsz, max_words, device=device, dtype=dtype)
            word_sum.scatter_add_(1, safe_ids, token_scores * valid.to(dtype))
            word_scores = word_sum / word_cnt.clamp(min=1.0)
            return word_scores * word_mask, word_mask

        if agg == "max":
            neg_inf = torch.full((bsz, max_words), -1e4, device=device, dtype=dtype)
            masked_vals = torch.where(valid, token_scores, torch.full_like(token_scores, -1e4))
            word_max = neg_inf.scatter_reduce(1, safe_ids, masked_vals, reduce="amax", include_self=False)
            word_scores = torch.where(word_mask > 0, word_max, torch.zeros_like(word_max))
            return word_scores, word_mask

        raise ValueError(f"Unsupported aggregation: {agg}")

    class EvidenceGroundedClassifier(nn.Module):
        """
        Evidence-Grounded Contrastive Robustness Classifier:
          1) Rationale Head predicts token-level evidence mask m in [0, 1]^L
          2) Evidence-Weighted Pooling aggregates sentence representation z
          3) Jointly optimizes L_cls + alpha * L_cons + beta * L_evid + gamma * L_sparse
        """

        def __init__(
            self,
            backbone_name: str = "vinai/phobert-base-v2",
            num_labels: int = 3,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.backbone_name = backbone_name
            self.encoder = AutoModel.from_pretrained(backbone_name).float()
            hidden = self.encoder.config.hidden_size

            self.rationale_head = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(hidden // 2, 1),
            )
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden, num_labels),
            )

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            head_dtype = self.rationale_head[0].weight.dtype
            if not torch.is_autocast_enabled("cuda") and h.dtype != head_dtype:
                h = h.to(head_dtype)
            evid_logits = self.rationale_head(h).squeeze(-1)  # (B, L)
            evid_scores = torch.sigmoid(evid_logits) * attention_mask.float()

            # Evidence-weighted pooling
            weights = evid_scores / (evid_scores.sum(dim=-1, keepdim=True) + 1e-6)
            pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)  # (B, H)
            logits = self.classifier(pooled)
            return logits, evid_scores, pooled

        @staticmethod
        def compute_joint_loss(
            logits_clean: torch.Tensor,
            logits_adv: torch.Tensor,
            evid_clean: torch.Tensor,
            evid_adv: torch.Tensor,
            mask_clean: torch.Tensor,
            mask_adv: torch.Tensor,
            word_ids_clean: torch.Tensor,
            word_ids_adv: torch.Tensor,
            labels: torch.Tensor,
            max_words: int,
            alpha: float = 0.5,
            beta: float = 0.3,
            gamma: float = 0.05,
            lambda_sup: float = 0.5,
            gold_word_mask: Optional[torch.Tensor] = None,
            has_gold: Optional[torch.Tensor] = None,
            class_weights: Optional[torch.Tensor] = None,
            word_agg: str = "mean",
        ) -> Dict[str, torch.Tensor]:
            """Compute full Evidence-Grounded Contrastive Robustness loss with itemized logs."""
            # 1. Classification loss on both clean and adversarial views
            l_cls = 0.5 * (
                F.cross_entropy(logits_clean, labels, weight=class_weights)
                + F.cross_entropy(logits_adv, labels, weight=class_weights)
            )

            # 2. Bidirectional KL prediction consistency loss
            log_p_clean = F.log_softmax(logits_clean, dim=-1)
            log_p_adv = F.log_softmax(logits_adv, dim=-1)
            l_cons = 0.5 * (
                F.kl_div(log_p_adv, log_p_clean.exp(), reduction="batchmean")
                + F.kl_div(log_p_clean, log_p_adv.exp(), reduction="batchmean")
            )

            # 3. Word-level Evidence Alignment Loss (handles L_clean != L_adv seamlessly)
            w_clean, valid_c = pool_token_scores_to_words(evid_clean, word_ids_clean, max_words, agg=word_agg)
            w_adv, valid_a = pool_token_scores_to_words(evid_adv, word_ids_adv, max_words, agg=word_agg)
            valid_pair = valid_c * valid_a  # (B, W)

            sq_diff = ((w_clean - w_adv) ** 2) * valid_pair
            l_evid_align = sq_diff.sum() / valid_pair.sum().clamp(min=1.0)

            # Optional semi-supervised gold evidence-span supervision (BCE on labeled subset)
            l_evid_sup = torch.tensor(0.0, device=logits_clean.device)
            if gold_word_mask is not None and has_gold is not None and has_gold.any():
                sup_weight = valid_pair * has_gold.float().unsqueeze(-1)
                if sup_weight.sum() > 0:
                    eps = 1e-6
                    bce_c = F.binary_cross_entropy(w_clean.clamp(eps, 1.0 - eps), gold_word_mask.float(), reduction="none")
                    bce_a = F.binary_cross_entropy(w_adv.clamp(eps, 1.0 - eps), gold_word_mask.float(), reduction="none")
                    l_evid_sup = (0.5 * (bce_c + bce_a) * sup_weight).sum() / sup_weight.sum().clamp(min=1.0)

            l_evid = l_evid_align + lambda_sup * l_evid_sup

            # 4. Valid-token L1 Sparsity Regularization (excludes padding tokens)
            sparse_c = (evid_clean * mask_clean.float()).sum() / mask_clean.float().sum().clamp(min=1.0)
            sparse_a = (evid_adv * mask_adv.float()).sum() / mask_adv.float().sum().clamp(min=1.0)
            l_sparse = 0.5 * (sparse_c + sparse_a)

            total = l_cls + alpha * l_cons + beta * l_evid + gamma * l_sparse
            return {
                "loss": total,
                "l_cls": l_cls.detach(),
                "l_cons": l_cons.detach(),
                "l_evid": l_evid.detach(),
                "l_evid_align": l_evid_align.detach(),
                "l_evid_sup": l_evid_sup.detach(),
                "l_sparse": l_sparse.detach(),
            }

except ImportError:
    EvidenceGroundedClassifier = None  # type: ignore
    pool_token_scores_to_words = None  # type: ignore


# --- 2. Lightweight CPU Smoke-Test Models (kept compatible with scripts/smoke_test.py) ---
TOXIC_LEXICON_CLEAN = {
    "ngu", "chết", "rác", "lừa đảo", "chửi", "đồ rác", "bọn ngu", "cút",
}

TOXIC_CANONICAL_PATTERNS = [
    (r"^ng+u+$", "ngu"),
    (r"^ch[ejit]+t$", "chết"),
    (r"^rac$", "rác"),
    (r"^chui$", "chửi"),
    (r"^lua$", "lừa"),
]


class MockNormalizationBaseline:
    """Naive rule-based text normalizer + exact lexical classifier (brittle on obfuscation/OOV)."""

    def predict_with_evidence(self, text: str) -> Tuple[int, List[str]]:
        norm = text.lower().replace("ko", "không").replace("đc", "được")
        hits = [kw for kw in TOXIC_LEXICON_CLEAN if kw in norm]
        label = 1 if hits else 0
        return label, hits


class MockEvidenceRobustModel:
    """Subword/character-invariant evidence extractor simulating Evidence-Aligned Robustness."""

    @staticmethod
    def _skeleton(token: str) -> str:
        t = strip_vietnamese_diacritics(token.lower())
        t = re.sub(r"[\._\-\s~*]+", "", t)
        t = t.translate(str.maketrans("431057@", "aeiosta"))
        t = re.sub(r"^ng[o0]+$", "ngu", t)
        return t

    def predict_with_evidence(self, text: str) -> Tuple[int, List[str]]:
        tokens = text.split()
        evidences: List[str] = []
        skels = [self._skeleton(tok) for tok in tokens]
        for idx, (tok, skel) in enumerate(zip(tokens, skels)):
            matched = any(re.match(pat, skel) for pat, _ in TOXIC_CANONICAL_PATTERNS)
            if not matched and skel == "dao" and idx > 0 and skels[idx - 1] == "lua":
                matched = True
            if matched:
                evidences.append(tok)
        label = 1 if evidences else 0
        return label, evidences