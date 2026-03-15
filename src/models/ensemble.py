from __future__ import annotations

import torch
import torch.nn as nn


class TrustCalibratedEnsemble(nn.Module):
    def __init__(self, num_heads: int, num_classes: int = 2):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_heads) / num_heads)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.num_classes = num_classes

    def forward(self, logits_list: list[torch.Tensor]) -> torch.Tensor:
        n_heads = len(logits_list)
        # In prediction, some training-only heads may be unavailable.
        w = torch.softmax(self.weights[:n_heads], dim=0)
        probs = [torch.softmax(l, dim=-1) for l in logits_list]
        stacked = torch.stack(probs, dim=0)
        mix = (w[:, None, None] * stacked).sum(dim=0)
        calibrated = torch.log(mix + 1e-12) / self.temperature.clamp(min=0.5)
        return calibrated
