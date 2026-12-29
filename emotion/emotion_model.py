"""Custom 1-channel 112x112 EfficientNet-B0 architecture for facial emotion classification."""

from __future__ import annotations

import torch
import torch.nn as nn

from face_analysis.core.attention import SpatialAttention


class CNNBlock(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.cnn = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.silu = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.silu(self.bn(self.cnn(x)))


class SqueezeExcitation(nn.Module):
    """Channel-wise Squeeze-and-Excitation gating block."""

    def __init__(self, in_channels: int, reduced_dim: int) -> None:
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduced_dim, 1),
            nn.SiLU(),
            nn.Conv2d(reduced_dim, in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x)


class MBConv(nn.Module):
    """Mobile Inverted Bottleneck Convolution (Expand -> Depthwise -> SE -> Pointwise)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        expand_ratio: int,
        reduction: int = 4,
    ) -> None:
        super().__init__()
        self.use_residual = (in_channels == out_channels) and (stride == 1)
        hidden_dim = in_channels * expand_ratio
        self.expand = in_channels != hidden_dim
        reduced_dim = max(1, int(in_channels / reduction))

        layers: list[nn.Module] = []
        if self.expand:
            layers.append(CNNBlock(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0))

        layers.append(CNNBlock(hidden_dim, hidden_dim, kernel_size, stride, padding, groups=hidden_dim))
        layers.append(SqueezeExcitation(hidden_dim, reduced_dim))
        layers.append(nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class EfficientNetB0_Backbone(nn.Module):
    """EfficientNet-B0 feature extractor preserving spatial resolution for 112x112 inputs."""

    def __init__(self, input_size: int = 224, in_channels: int = 1) -> None:
        super().__init__()
        self.config = [
            (1, 16, 1, 1, 3),
            (6, 24, 2, 2, 3),
            (6, 40, 2, 2, 5),
            (6, 80, 3, 2, 3),
            (6, 112, 3, 1, 5),
            (6, 192, 4, 2, 5),
            (6, 320, 1, 1, 3),
        ]

        first_stride = 2 if input_size >= 224 else 1
        self.stem = CNNBlock(in_channels, 32, kernel_size=3, stride=first_stride, padding=1)

        self.blocks = nn.ModuleList([])
        curr_channels = 32
        for expand_ratio, out_channels, layers, stride, kernel_size in self.config:
            padding = (kernel_size - 1) // 2
            self.blocks.append(MBConv(curr_channels, out_channels, kernel_size, stride, padding, expand_ratio))
            curr_channels = out_channels
            for _ in range(layers - 1):
                self.blocks.append(MBConv(curr_channels, out_channels, kernel_size, 1, padding, expand_ratio))

        self.last_conv = CNNBlock(320, 1280, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for layer in self.blocks:
            x = layer(x)
        return self.last_conv(x)


class EmotionEfficientNet(nn.Module):
    """Single-channel facial emotion classifier with Spatial Attention."""

    def __init__(
        self,
        num_classes: int = 6,
        input_size: int = 112,
        in_channels: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = EfficientNetB0_Backbone(input_size=input_size, in_channels=in_channels)
        self.spatial_att = SpatialAttention(kernel_size=7)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        features = self.spatial_att(features)
        pooled = self.avgpool(features)
        return self.classifier(pooled)
