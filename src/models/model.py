from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from src.models.backbone import TransformerBackbone
from src.models.dcpe import DynamicContextualPrototypeLayer
from src.models.ensemble import TrustCalibratedEnsemble
from src.models.implicit_trigger import ImplicitTriggerHead
from src.models.span_graph import SpanGraphHead
from src.models.temporal_user import TemporalUserRegularizer


@dataclass
class ModelOutputs(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    aux_losses: dict[str, torch.Tensor] | None = None
    span_weights: torch.Tensor | None = None
    heads_used: list[str] | None = None


class AdaptiveHateModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        model_name = cfg.get("backbone_model", "distilbert-base-uncased")
        dropout = float(cfg.get("dropout", 0.1))
        self.num_labels = int(cfg.get("num_labels", 2))

        self.backbone = TransformerBackbone(model_name=model_name, dropout=dropout)
        hidden = self.backbone.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden, self.num_labels)

        self.use_dcpe = bool(cfg.get("use_dcpe", False))
        self.use_span_graph = bool(cfg.get("use_span_graph", False))
        self.use_implicit_trigger = bool(cfg.get("use_implicit_trigger", False))
        self.use_temporal_user = bool(cfg.get("use_temporal_user", False))
        self.use_ensemble = bool(cfg.get("use_ensemble", False))

        self.dcpe = DynamicContextualPrototypeLayer(hidden, self.num_labels) if self.use_dcpe else None
        self.span_graph = SpanGraphHead(hidden) if self.use_span_graph else None
        self.implicit_head = ImplicitTriggerHead(hidden) if self.use_implicit_trigger else None
        self.temporal = TemporalUserRegularizer(hidden) if self.use_temporal_user else None
        self.ensemble = TrustCalibratedEnsemble(num_heads=3, num_classes=self.num_labels) if self.use_ensemble else None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        user_id: torch.Tensor | None = None,
        time_scalar: torch.Tensor | None = None,
    ) -> ModelOutputs:
        backbone_out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = backbone_out.pooled
        aux_losses: dict[str, torch.Tensor] = {}
        span_weights = None
        heads_used = ["backbone_main"]

        if self.dcpe is not None:
            pooled = self.dcpe(pooled, labels)
            heads_used.append("dcpe")

        if self.temporal is not None:
            # Keep temporal module active for every sentence at inference.
            if user_id is None:
                user_id = torch.zeros(pooled.size(0), dtype=torch.long, device=pooled.device)
            if time_scalar is None:
                time_scalar = torch.zeros(pooled.size(0), dtype=pooled.dtype, device=pooled.device)
            pooled = self.temporal(pooled, user_id=user_id, time_scalar=time_scalar)
            heads_used.append("usb_tdr")

        main_logits = self.classifier(pooled)
        logits_list = [main_logits]

        if self.span_graph is not None:
            span_z, span_weights = self.span_graph(backbone_out.token_embeddings, attention_mask)
            if labels is not None:
                span_loss = self.span_graph.supervised_contrastive_loss(span_z, labels)
                aux_losses["span_contrastive"] = span_loss
            logits_list.append(self.classifier(span_z))
            heads_used.append("sdc_gan_span_graph")

        if self.implicit_head is not None:
            trigger_logits, _ = self.implicit_head(pooled)
            logits_list.append(trigger_logits)
            if labels is not None:
                aux_losses["trigger_ce"] = nn.functional.cross_entropy(trigger_logits, labels)
            heads_used.append("cm_ihtd")

        if self.ensemble is not None and len(logits_list) > 1:
            logits = self.ensemble(logits_list)
            heads_used.append("tec_avce")
        else:
            logits = logits_list[0]

        total_loss = None
        if labels is not None:
            total_loss = F.cross_entropy(logits, labels)
            for aux in aux_losses.values():
                total_loss = total_loss + 0.2 * aux

        return ModelOutputs(
            loss=total_loss,
            logits=logits,
            aux_losses=aux_losses,
            span_weights=span_weights,
            heads_used=heads_used,
        )
