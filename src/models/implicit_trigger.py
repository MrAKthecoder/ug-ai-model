from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImplicitTriggerHead(nn.Module):
    def __init__(self, hidden_size: int, num_metaphor_bases: int = 8):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.metaphor_bank = nn.Parameter(torch.randn(num_metaphor_bases, hidden_size) * 0.02)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = F.normalize(self.proj(pooled), p=2, dim=-1)
        bank = F.normalize(self.metaphor_bank, p=2, dim=-1)
        sim = q @ bank.t()
        weights = F.softmax(sim, dim=-1)
        trigger_vec = weights @ bank
        logits = self.classifier(trigger_vec)
        return logits, weights
