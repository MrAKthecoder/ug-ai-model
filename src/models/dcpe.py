from __future__ import annotations

import torch
import torch.nn as nn


class DynamicContextualPrototypeLayer(nn.Module):
    def __init__(self, hidden_size: int, num_classes: int = 2, momentum: float = 0.05):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.momentum = momentum
        self.register_buffer("prototypes", torch.zeros(num_classes, hidden_size))
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.LayerNorm(hidden_size),
        )

    @torch.no_grad()
    def update_prototypes(self, embeddings: torch.Tensor, labels: torch.Tensor) -> None:
        for k in range(self.num_classes):
            mask = labels == k
            if mask.any():
                class_mean = embeddings[mask].mean(dim=0)
                self.prototypes[k] = (1.0 - self.momentum) * self.prototypes[k] + self.momentum * class_mean

    def forward(self, pooled: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        # Nearest prototype is used as dynamic context for each sample.
        dist = torch.cdist(pooled, self.prototypes)
        nearest = dist.argmin(dim=1)
        proto_ctx = self.prototypes[nearest]
        fused = self.fusion(torch.cat([pooled, proto_ctx], dim=-1))

        if self.training and labels is not None:
            self.update_prototypes(pooled.detach(), labels.detach())

        return fused
