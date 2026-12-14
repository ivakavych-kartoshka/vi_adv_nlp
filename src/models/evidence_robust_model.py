"""Evidence-Grounded Robust Vietnamese Classifier (PyTorch architecture + lightweight smoke-test models)."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from src.transforms.vi_adversarial import strip_vietnamese_diacritics


# --- 1. Full PyTorch / HuggingFace Architecture (for GPU training on ViHSD / ViCTSD) ---
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class EvidenceGroundedClassifier(nn.Module):
        """
        Jointly predicts:
          (1) Class logits y_hat via evidence-weighted pooling
          (2) Token-level evidence mask m in [0, 1]^L
        Trained with: L_total = L_cls + alpha * L_consistency + beta * L_evidence + gamma * L_sparsity
        """

        def __init__(self, backbone_name: str = "vinai/phobert-base-v2", num_labels: int = 3, dropout: float = 0.1):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(backbone_name)
            hidden = self.encoder.config.hidden_size
            self.rationale_head = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.Tanh(),
                nn.Linear(hidden // 2, 1),
            )
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden, num_labels),
            )

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            evid_logits = self.rationale_head(h).squeeze(-1)  # (B, L)
            evid_scores = torch.sigmoid(evid_logits) * attention_mask.float()
            # Evidence-grounded pooling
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
            labels: torch.Tensor,
            alpha: float = 0.5,
            beta: float = 0.3,
            sparsity_reg: float = 0.05,
        ) -> torch.Tensor:
            # Classification loss on both clean and adversarial views
            l_cls = 0.5 * (F.cross_entropy(logits_clean, labels) + F.cross_entropy(logits_adv, labels))
            # Bidirectional KL consistency loss
            p_clean = F.log_softmax(logits_clean, dim=-1)
            p_adv = F.log_softmax(logits_adv, dim=-1)
            l_cons = 0.5 * (
                F.kl_div(p_adv, p_clean.exp(), reduction="batchmean")
                + F.kl_div(p_clean, p_adv.exp(), reduction="batchmean")
            )
            # Evidence-alignment & sparsity regularization
            l_evid = F.mse_loss(evid_adv.mean(dim=-1), evid_clean.mean(dim=-1))
            l_sparse = 0.5 * (evid_clean.mean() + evid_adv.mean())
            return l_cls + alpha * l_cons + beta * l_evid + sparsity_reg * l_sparse

except ImportError:  # Allows zero-dependency CPU smoke tests if torch/transformers not installed
    EvidenceGroundedClassifier = None  # type: ignore


# --- 2. Lightweight CPU Smoke-Test Models (illustrating Normalization failure vs Evidence-Grounded Robustness) ---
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
        t = re.sub(r"[\._\-\s~]+", "", t)
        t = t.translate(str.maketrans("431057", "aeiost"))
        # Collapse repeated obfuscation chars (e.g. ng00 -> ngoo -> ngu via o->u after ng)
        t = re.sub(r"^ng[o0]+$", "ngu", t)
        return t

    def predict_with_evidence(self, text: str) -> Tuple[int, List[str]]:
        tokens = text.split()
        evidences: List[str] = []
        skels = [self._skeleton(tok) for tok in tokens]
        for idx, (tok, skel) in enumerate(zip(tokens, skels)):
            matched = any(re.match(pat, skel) for pat, _ in TOXIC_CANONICAL_PATTERNS)
            # Only flag "đảo" when adjacent to "lừa" (avoids false positive on "đi dạo")
            if not matched and skel == "dao" and idx > 0 and skels[idx - 1] == "lua":
                matched = True
            if matched:
                evidences.append(tok)
        label = 1 if evidences else 0
        return label, evidences
