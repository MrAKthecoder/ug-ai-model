from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpanGraphHead(nn.Module):
    def __init__(self, hidden_size: int, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size, 1)

    def forward(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Lightweight span salience from token gating to approximate span reasoning.
        scores = self.gate(token_embeddings).squeeze(-1)
        # Use dtype-safe minimum for mixed precision to avoid fp16 overflow.
        mask_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(attention_mask == 0, mask_value)
        weights = F.softmax(scores, dim=1)
        span_vec = torch.einsum("bsh,bs->bh", token_embeddings, weights)
        span_vec = F.normalize(self.proj(span_vec), p=2, dim=-1)
        return span_vec, weights

    def supervised_contrastive_loss(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        sim = z @ z.t() / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values

        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.t()).float()
        eye = torch.eye(pos_mask.size(0), device=pos_mask.device)
        pos_mask = pos_mask - eye

        exp_sim = torch.exp(sim) * (1.0 - eye)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1).clamp(min=1.0)
        loss = -(pos_mask * log_prob).sum(dim=1) / pos_count
        return loss.mean()
