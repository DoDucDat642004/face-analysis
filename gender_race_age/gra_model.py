"""Multi-task EfficientNet-B0 architecture for Gender, Race, and Ordinal Age prediction."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from face_analysis.core.attention import SpatialAttention


class MultiTaskEfficientNetB0(nn.Module):
    """Joint classifier/ordinal regressor with offline-safe backbone initialization."""

    def __init__(
        self,
        num_age_classes: int = 6,
        dropout: float = 0.5,
        freeze_backbone: bool = True,
        gender_weight: torch.Tensor | None = None,
        race_weight: torch.Tensor | None = None,
        pretrained_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.num_age_classes = num_age_classes

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        backbone = efficientnet_b0(weights=weights)
        self.features = backbone.features

        old_conv = self.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=old_conv.in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=1,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight)
        self.features[0][0] = new_conv

        self.spatial_attention = SpatialAttention(kernel_size=7)
        self.pool = nn.AdaptiveAvgPool2d(1)

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
            for param in self.features[0].parameters():
                param.requires_grad = True
            for name, param in self.features.named_parameters():
                if "features.6." in name or "features.7." in name:
                    param.requires_grad = True

        feat_dim = 1280
        self.gender_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 2))
        self.race_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 5))
        self.age_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_age_classes - 1),
        )

        self.loss_gender_fn = nn.CrossEntropyLoss(weight=gender_weight, label_smoothing=0.1)
        self.loss_race_fn = nn.CrossEntropyLoss(weight=race_weight, label_smoothing=0.1)
        self.loss_age_fn = nn.BCEWithLogitsLoss()
        self.log_vars = nn.Parameter(torch.zeros((3,)))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.features(x)
        x = self.spatial_attention(x)
        x = self.pool(x).flatten(1)
        return {
            "gender": self.gender_head(x),
            "race": self.race_head(x),
            "age": self.age_head(x),
        }
