"""Model factory unifying EvidenceGroundedClassifier and StandardEncoderClassifier
for fair apples-to-apples comparison across baselines (RQ1-RQ4).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from src.models.evidence_robust_model import EvidenceGroundedClassifier


class StandardEncoderClassifier(nn.Module):
    """Standard mean-pooled encoder classifier for:
      - Baseline #1: Standard Fine-tuning
      - Baseline #2: Text Normalization Pipeline
      - Baseline #3: Standard Adversarial Training
    Includes Gradient x Input post-hoc attribution for RQ3 faithfulness comparison.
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
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )

    def _pool_and_classify(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask_f = attention_mask.float().unsqueeze(-1)
        pooled = (hidden_states * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        cls_dtype = self.classifier[1].weight.dtype
        if not torch.is_autocast_enabled("cuda") and pooled.dtype != cls_dtype:
            pooled = pooled.to(cls_dtype)
        logits = self.classifier(pooled)
        return logits, pooled

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits, pooled = self._pool_and_classify(h, attention_mask)
        # Uniform placeholder mask during standard forward (post-hoc scores computed on demand in eval)
        dummy_evid = attention_mask.float()
        return logits, dummy_evid, pooled

    def compute_posthoc_token_scores(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute normalized Gradient x Input L2 saliency scores in [0, 1] per sample."""
        with torch.enable_grad():
            embeds = self.encoder.get_input_embeddings()(input_ids).detach().requires_grad_(True)
            h = self.encoder(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state
            logits, _ = self._pool_and_classify(h, attention_mask)
            pred_cls = logits.argmax(dim=-1)
            selected = logits.gather(1, pred_cls.unsqueeze(1)).sum()
            grads = torch.autograd.grad(selected, embeds, retain_graph=False, create_graph=False)[0]
            raw = (grads * embeds).norm(dim=-1) * attention_mask.float()
            # Min-max normalize each sequence to [0, 1]
            max_v = raw.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
            scores = (raw / max_v) * attention_mask.float()
        return logits.detach(), scores.detach()


def build_model(
    mode: str,
    backbone_name: str,
    num_labels: int,
    dropout: float = 0.1,
) -> nn.Module:
    if mode == "evidence_robust":
        return EvidenceGroundedClassifier(
            backbone_name=backbone_name,
            num_labels=num_labels,
            dropout=dropout,
        )
    if mode in ("standard", "text_norm", "adv_train"):
        return StandardEncoderClassifier(
            backbone_name=backbone_name,
            num_labels=num_labels,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported training mode: {mode}")