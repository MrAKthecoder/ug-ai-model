from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import AutoModel


@dataclass
class BackboneOutput:
    pooled: torch.Tensor
    token_embeddings: torch.Tensor


class TransformerBackbone(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> BackboneOutput:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = out.last_hidden_state
        pooled = token_embeddings[:, 0, :]
        pooled = self.norm(self.dropout(pooled))
        return BackboneOutput(pooled=pooled, token_embeddings=token_embeddings)
