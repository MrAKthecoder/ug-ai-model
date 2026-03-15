from __future__ import annotations

import torch
import torch.nn as nn


class TemporalUserRegularizer(nn.Module):
    def __init__(self, hidden_size: int, user_buckets: int = 512):
        super().__init__()
        self.user_emb = nn.Embedding(user_buckets, hidden_size)
        self.time_proj = nn.Linear(1, hidden_size)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        pooled: torch.Tensor,
        user_id: torch.Tensor | None = None,
        time_scalar: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if user_id is None or time_scalar is None:
            return pooled
        user_ctx = self.user_emb(user_id)
        time_ctx = self.time_proj(time_scalar.unsqueeze(-1))
        return pooled + self.alpha * (user_ctx + time_ctx)

    def drift_penalty(self, x_now: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
        return ((x_now - x_prev) ** 2).mean()
