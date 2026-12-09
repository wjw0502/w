"""Core DAMP-Mamba modules.

The backbone is intentionally kept outside this file.  MambaVision returns a
global descriptor plus four hierarchical feature maps.  This module consumes
the stage-2/3/4 maps, learns a small domain adapter, and performs episodic
prototype classification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ResidualAdapter(nn.Module):
    """A small bottleneck adapter initialized near the identity mapping."""

    def __init__(self, dim: int, bottleneck: int = 64, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.tensor(0.1))
        nn.init.trunc_normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.up(self.dropout(F.gelu(self.down(self.norm(x)))))
        return x + self.scale.tanh() * residual


class MultiScaleDAMPHead(nn.Module):
    """Fuse MambaVision stages 2/3/4 into adapted global and local features."""

    def __init__(
        self,
        stage_channels: Sequence[int] = (160, 320, 640),
        global_dim: int = 640,
        embed_dim: int = 256,
        adapter_dim: int = 64,
        dropout: float = 0.05,
        use_residual_adapters: bool = True,
    ):
        super().__init__()
        if len(stage_channels) != 3:
            raise ValueError("stage_channels must contain stage-2/3/4 dimensions")
        self.stage_channels = tuple(int(value) for value in stage_channels)
        self.embed_dim = int(embed_dim)
        self.use_residual_adapters = bool(use_residual_adapters)
        self.projections = nn.ModuleList([
            nn.Conv2d(channels, embed_dim, kernel_size=1, bias=False)
            for channels in self.stage_channels
        ])
        self.stage_norms = nn.ModuleList([
            nn.GroupNorm(1, embed_dim) for _ in self.stage_channels
        ])
        self.fusion_logits = nn.Parameter(torch.zeros(3))
        self.token_norm = nn.LayerNorm(embed_dim)
        self.token_adapter = ResidualAdapter(embed_dim, adapter_dim, dropout)
        self.global_projection = nn.Linear(global_dim, embed_dim, bias=False)
        self.global_norm = nn.LayerNorm(embed_dim)
        self.global_adapter = ResidualAdapter(embed_dim, adapter_dim, dropout)

    def _check_features(self, features: Sequence[Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        if len(features) < 4:
            raise ValueError(f"MambaVision must return four stages, got {len(features)}")
        selected = (features[1], features[2], features[3])
        for index, (feature, channels) in enumerate(zip(selected, self.stage_channels), start=2):
            if feature.ndim != 4:
                raise ValueError(f"stage {index} must be BCHW, got {tuple(feature.shape)}")
            if feature.shape[1] != channels:
                raise ValueError(
                    f"stage {index} channel mismatch: expected {channels}, got {feature.shape[1]}"
                )
        return selected

    def forward(self, pooled: Tensor, features: Sequence[Tensor]) -> Tuple[Tensor, Tensor]:
        stage2, stage3, stage4 = self._check_features(features)
        target_size = stage3.shape[-2:]
        maps = []
        for index, (feature, projection, norm) in enumerate(
            zip((stage2, stage3, stage4), self.projections, self.stage_norms)
        ):
            value = norm(projection(feature.float()))
            if value.shape[-2:] != target_size:
                if index == 0:
                    value = F.adaptive_avg_pool2d(value, target_size)
                else:
                    value = F.interpolate(
                        value, size=target_size, mode="bilinear", align_corners=False
                    )
            maps.append(value)
        weights = self.fusion_logits.softmax(dim=0)
        fused = sum(weight * value for weight, value in zip(weights, maps))
        tokens = fused.flatten(2).transpose(1, 2)
        tokens = self.token_norm(tokens)
        if self.use_residual_adapters:
            tokens = self.token_adapter(tokens)
        tokens = F.normalize(tokens, dim=-1)

        global_feature = self.global_projection(pooled.float())
        global_feature = self.global_norm(global_feature)
        if self.use_residual_adapters:
            global_feature = self.global_adapter(global_feature)
        global_feature = F.normalize(global_feature, dim=-1)
        return global_feature, tokens

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


@dataclass
class PrototypeOutput:
    initial_prototypes: Tensor
    prototypes: Tensor
    foreground_prototypes: Tensor
    background_prototypes: Tensor
    discriminative_scores: Tensor
    foreground_weights: Tensor


class DAMPPrototypeClassifier(nn.Module):
    """Category-competitive foreground prototypes and global-local scoring."""

    def __init__(
        self,
        foreground_fraction: float = 0.25,
        query_fraction: float = 0.20,
        token_temperature: float = 0.12,
        background_weight: float = 0.15,
        initial_global_weight: float = 0.55,
        initial_score_weight: float = 0.55,
        initial_logit_scale: float = 10.0,
        competitive_selection: bool = True,
        score_mode: str = "fusion",
    ):
        super().__init__()
        if not 0 < foreground_fraction <= 1:
            raise ValueError("foreground_fraction must lie in (0, 1]")
        if not 0 < query_fraction <= 1:
            raise ValueError("query_fraction must lie in (0, 1]")
        if token_temperature <= 0:
            raise ValueError("token_temperature must be positive")
        self.foreground_fraction = float(foreground_fraction)
        self.query_fraction = float(query_fraction)
        self.token_temperature = float(token_temperature)
        self.background_weight = float(background_weight)
        self.competitive_selection = bool(competitive_selection)
        if score_mode not in {"fusion", "global", "local"}:
            raise ValueError("score_mode must be fusion, global, or local")
        self.score_mode = score_mode
        self.prototype_mix_logit = nn.Parameter(
            torch.tensor(self._probability_to_logit(initial_global_weight))
        )
        self.score_mix_logit = nn.Parameter(
            torch.tensor(self._probability_to_logit(initial_score_weight))
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(initial_logit_scale)))

    @staticmethod
    def _probability_to_logit(value: float) -> float:
        value = min(max(float(value), 1e-4), 1.0 - 1e-4)
        return math.log(value / (1.0 - value))

    @staticmethod
    def _masked_token_weights(
        scores: Tensor,
        fraction: float,
        temperature: float,
        largest: bool,
    ) -> Tensor:
        token_count = scores.shape[-1]
        keep = max(1, int(math.ceil(token_count * fraction)))
        selected = scores.topk(keep, dim=-1, largest=largest).indices
        masked = torch.full_like(scores, torch.finfo(scores.dtype).min)
        values = scores.gather(-1, selected)
        if not largest:
            values = -values
        masked.scatter_(-1, selected, values)
        return F.softmax(masked / temperature, dim=-1)

    def build_prototypes(self, support_global: Tensor, support_tokens: Tensor) -> PrototypeOutput:
        """Build prototypes from tensors shaped [way, shot, ...]."""
        if support_global.ndim != 3 or support_tokens.ndim != 4:
            raise ValueError("support_global must be [N,K,D] and support_tokens [N,K,L,D]")
        ways, shots, token_count, dim = support_tokens.shape
        if support_global.shape[:2] != (ways, shots) or support_global.shape[-1] != dim:
            raise ValueError("support global and token shapes are inconsistent")
        if ways < 2:
            raise ValueError("category-competitive pooling requires at least two classes")

        initial = F.normalize(support_global.mean(dim=1), dim=-1)
        similarities = torch.einsum("nkld,cd->nklc", support_tokens, initial)
        class_ids = torch.arange(ways, device=support_tokens.device)
        own = similarities[
            class_ids[:, None, None],
            torch.arange(shots, device=support_tokens.device)[None, :, None],
            torch.arange(token_count, device=support_tokens.device)[None, None, :],
            class_ids[:, None, None],
        ]
        other = similarities.clone()
        other[
            class_ids[:, None, None],
            torch.arange(shots, device=support_tokens.device)[None, :, None],
            torch.arange(token_count, device=support_tokens.device)[None, None, :],
            class_ids[:, None, None],
        ] = torch.finfo(other.dtype).min
        strongest_other = other.max(dim=-1).values
        # The non-competitive ablation ranks tokens only by their affinity to
        # the target class.  All pooling fractions and temperatures remain fixed.
        discriminative = own - strongest_other if self.competitive_selection else own

        foreground_weights = self._masked_token_weights(
            discriminative,
            self.foreground_fraction,
            self.token_temperature,
            largest=True,
        )
        background_weights = self._masked_token_weights(
            discriminative,
            self.foreground_fraction,
            self.token_temperature,
            largest=False,
        )
        foreground_per_image = torch.einsum(
            "nkl,nkld->nkd", foreground_weights, support_tokens
        )
        background_per_image = torch.einsum(
            "nkl,nkld->nkd", background_weights, support_tokens
        )
        foreground = F.normalize(foreground_per_image.mean(dim=1), dim=-1)
        background = F.normalize(background_per_image.mean(dim=1), dim=-1)
        global_weight = self.prototype_mix_logit.sigmoid()
        prototypes = F.normalize(
            global_weight * initial + (1.0 - global_weight) * foreground,
            dim=-1,
        )
        return PrototypeOutput(
            initial_prototypes=initial,
            prototypes=prototypes,
            foreground_prototypes=foreground,
            background_prototypes=background,
            discriminative_scores=discriminative,
            foreground_weights=foreground_weights,
        )

    def score_queries(
        self,
        query_global: Tensor,
        query_tokens: Tensor,
        prototype_output: PrototypeOutput,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        if query_global.ndim != 2 or query_tokens.ndim != 3:
            raise ValueError("query_global must be [Q,D] and query_tokens [Q,L,D]")
        prototypes = prototype_output.prototypes
        foreground = prototype_output.foreground_prototypes
        background = prototype_output.background_prototypes
        global_scores = query_global @ prototypes.T
        initial_global_scores = query_global @ prototype_output.initial_prototypes.T

        foreground_similarity = torch.einsum("qld,cd->qlc", query_tokens, foreground)
        background_similarity = torch.einsum("qld,cd->qlc", query_tokens, background)
        query_keep = max(1, int(math.ceil(query_tokens.shape[1] * self.query_fraction)))
        foreground_local = foreground_similarity.topk(query_keep, dim=1).values.mean(dim=1)
        background_local = background_similarity.topk(query_keep, dim=1).values.mean(dim=1)
        local_scores = foreground_local - self.background_weight * background_local

        score_weight = self.score_mix_logit.sigmoid()
        scale = self.logit_scale.exp().clamp(1.0, 100.0)
        if self.score_mode == "global":
            scores = scale * initial_global_scores
        elif self.score_mode == "local":
            scores = scale * local_scores
        else:
            scores = scale * (
                score_weight * global_scores + (1.0 - score_weight) * local_scores
            )
        details = {
            "global_scores": global_scores,
            "initial_global_scores": initial_global_scores,
            "local_scores": local_scores,
            "foreground_similarity": foreground_similarity,
            "score_weight": score_weight.detach(),
            "logit_scale": scale.detach(),
        }
        return scores, details


def prototype_consistency_loss(first: PrototypeOutput, second: PrototypeOutput) -> Tensor:
    return (1.0 - F.cosine_similarity(first.prototypes, second.prototypes, dim=-1)).mean()


def prototype_separation_loss(prototypes: Tensor, margin: float = 0.25) -> Tensor:
    ways = prototypes.shape[0]
    if ways < 2:
        return prototypes.new_zeros(())
    similarity = prototypes @ prototypes.T
    mask = ~torch.eye(ways, dtype=torch.bool, device=prototypes.device)
    return F.relu(similarity[mask] - margin).mean()


def raw_protonet_scores(support: Tensor, query: Tensor) -> Tensor:
    """Cosine ProtoNet baseline for [way, shot, dim] support features."""
    prototypes = F.normalize(support.float().mean(dim=1), dim=-1)
    return F.normalize(query.float(), dim=-1) @ prototypes.T
