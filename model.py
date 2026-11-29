"""Paper-based PFONet reimplementation.

Reference:
S. Li, Y. Zhou, W. Ren, and W. Xiang, "PFONet: A Progressive
Feedback Optimization Network for Lightweight Single Image Dehazing,"
IEEE Transactions on Image Processing, vol. 32, pp. 6558-6569, 2023.

This implementation follows the architecture described in the paper. It is not
the authors' original code.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def resize_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if x.shape[-2:] != ref.shape[-2:]:
        x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return x


class SpatialMean(nn.Module):
    """Deterministic equivalent of AdaptiveAvgPool2d(1)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(-2, -1), keepdim=True)


def replace_global_adaptive_pool(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.AdaptiveAvgPool2d) and child.output_size in (1, (1, 1)):
            setattr(module, name, SpatialMean())
        else:
            replace_global_adaptive_pool(child)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) * torch.rsqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class DepthwiseSeparableConv(nn.Module):
    """Depth-wise then point-wise convolution, without BN outside backbone."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        activation: bool = True,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=True,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        self.activation = nn.ReLU(inplace=True) if activation else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.pointwise(self.depthwise(x)))


class ChannelSelfAttention(nn.Module):
    """Channel-wise self-attention following the Restormer-style design in Fig. 4."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(
            channels * 3,
            channels * 3,
            3,
            padding=1,
            groups=channels * 3,
            bias=False,
        )
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))
        self.project = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        q, k, v = self.qkv_dw(self.qkv(self.norm(x))).chunk(3, dim=1)
        b, c, h, w = q.shape
        q = F.normalize(q.reshape(b, c, h * w), dim=-1)
        k = F.normalize(k.reshape(b, c, h * w), dim=-1)
        v = v.reshape(b, c, h * w)
        attention = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attention = attention.softmax(dim=-1)
        out = torch.matmul(attention, v).reshape(b, c, h, w)
        return residual + self.project(out)


class LHRDB(nn.Module):
    """Lightweight hybrid residual dense block from Fig. 4.

    Four densely connected point-wise/depth-wise layers are followed by local
    feature fusion and channel-wise self-attention.
    """

    def __init__(self, channels: int, growth_ratio: float = 0.25):
        super().__init__()
        growth = max(4, int(round(channels * growth_ratio)))
        self.layers = nn.ModuleList()
        for index in range(4):
            in_channels = channels + index * growth
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, growth, 1, bias=True),
                    nn.Conv2d(
                        growth,
                        growth,
                        5,
                        padding=2,
                        groups=growth,
                        bias=True,
                    ),
                    nn.ReLU(inplace=True),
                )
            )
        self.fuse = nn.Conv2d(channels + 4 * growth, channels, 1, bias=True)
        self.attention = ChannelSelfAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        fused = self.fuse(torch.cat(features, dim=1))
        return x + self.attention(fused)


class EfficientNetB0Backbone(nn.Module):
    """Stem plus the first four EfficientNet-B0 stages.

    Returns 1/2, 1/4, 1/8, and 1/16 features with 16, 24, 40, and 80 channels.
    """

    def __init__(
        self, pretrained: bool = False, weights_path: Optional[str] = None
    ):
        super().__init__()
        weights = (
            EfficientNet_B0_Weights.IMAGENET1K_V1
            if pretrained and not weights_path
            else None
        )
        network = efficientnet_b0(weights=weights)
        if weights_path:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            network.load_state_dict(state)
        replace_global_adaptive_pool(network)
        self.stem = network.features[0]
        self.stage1 = network.features[1]
        self.stage2 = network.features[2]
        self.stage3 = network.features[3]
        self.stage4 = network.features[4]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = self.stem(x)
        x2 = self.stage1(x)
        x4 = self.stage2(x2)
        x8 = self.stage3(x4)
        x16 = self.stage4(x8)
        return x2, x4, x8, x16


class StreamWiseAttention(nn.Module):
    """Stream-wise attention block (SWAB).

    Each stream is aligned to the target resolution, transformed by a separable
    convolution, and assigned a spatial confidence map predicted by another
    separable convolution.
    """

    def __init__(self, channels: Sequence[int], target_index: int):
        super().__init__()
        target_channels = channels[target_index]
        self.target_index = target_index
        self.stream_count = len(channels)
        self.projections = nn.ModuleList(
            [
                DepthwiseSeparableConv(ch, target_channels, 3, activation=False)
                for ch in channels
            ]
        )
        self.weight_map = DepthwiseSeparableConv(
            target_channels * self.stream_count,
            self.stream_count,
            3,
            activation=False,
        )

    def forward(self, streams: Sequence[torch.Tensor]) -> torch.Tensor:
        target = streams[self.target_index]
        aligned: List[torch.Tensor] = []
        for feature, projection in zip(streams, self.projections):
            if feature.shape[-2:] != target.shape[-2:]:
                if feature.shape[-2] > target.shape[-2]:
                    source_h, source_w = feature.shape[-2:]
                    target_h, target_w = target.shape[-2:]
                    if source_h % target_h == 0 and source_w % target_w == 0:
                        kernel = (source_h // target_h, source_w // target_w)
                        feature = F.avg_pool2d(feature, kernel, stride=kernel)
                    else:
                        feature = F.adaptive_avg_pool2d(feature, target.shape[-2:])
                else:
                    feature = F.interpolate(
                        feature,
                        size=target.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
            aligned.append(projection(feature))
        weights = self.weight_map(torch.cat(aligned, dim=1)).softmax(dim=1)
        fused = sum(weights[:, i : i + 1] * feat for i, feat in enumerate(aligned))
        return target + fused


class MultiStreamFusionBlock(nn.Module):
    """Three-stream HRNet-like block shown in Fig. 3."""

    def __init__(
        self,
        channels: Sequence[int] = (16, 32, 64),
        refinements: int = 4,
        growth_ratio: float = 0.25,
    ):
        super().__init__()
        self.refinements = nn.ModuleList(
            [
                nn.ModuleList([LHRDB(ch, growth_ratio) for ch in channels])
                for _ in range(refinements)
            ]
        )
        self.fusions = nn.ModuleList(
            [
                nn.ModuleList(
                    [StreamWiseAttention(channels, target) for target in range(3)]
                )
                for _ in range(refinements - 1)
            ]
        )

    def forward(
        self, streams: Sequence[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current = list(streams)
        for index, blocks in enumerate(self.refinements):
            current = [block(feature) for block, feature in zip(blocks, current)]
            if index < len(self.fusions):
                previous = current
                current = [fusion(previous) for fusion in self.fusions[index]]
        return current[0], current[1], current[2]


class DynamicFeatureEnhancingModule(nn.Module):
    def __init__(self, growth_ratio: float = 0.25):
        super().__init__()
        self.to_common = nn.ModuleList(
            [
                nn.Conv2d(16, 32, 1, bias=True),
                nn.Conv2d(32, 32, 1, bias=True),
                nn.Conv2d(64, 32, 1, bias=True),
            ]
        )
        self.map_function = nn.Sequential(
            nn.Conv2d(96, 32, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1, bias=True),
            nn.Sigmoid(),
        )
        self.deep_residual = DepthwiseSeparableConv(32, 32, 3, activation=False)
        self.refine = nn.Sequential(
            *[LHRDB(32, growth_ratio) for _ in range(4)]
        )
        self.final_residual = DepthwiseSeparableConv(32, 32, 3, activation=False)

    def forward(self, streams: Sequence[torch.Tensor]) -> torch.Tensor:
        target_size = streams[0].shape[-2:]
        common = []
        for feature, projection in zip(streams, self.to_common):
            feature = F.interpolate(
                feature, size=target_size, mode="bilinear", align_corners=False
            )
            common.append(projection(feature))
        confidence = self.map_function(torch.cat(common, dim=1))
        fused = sum(confidence[:, i : i + 1] * common[i] for i in range(3))
        enhanced_deep = common[2] + self.deep_residual(fused)
        refined = self.refine(enhanced_deep)
        return enhanced_deep + self.final_residual(refined)


class MultiStreamDehazingModule(nn.Module):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        backbone_weights_path: Optional[str] = None,
        growth_ratio: float = 0.25,
    ):
        super().__init__()
        self.backbone = EfficientNetB0Backbone(
            pretrained_backbone, backbone_weights_path
        )
        self.input_projections = nn.ModuleList(
            [
                nn.Conv2d(24, 16, 1, bias=True),
                nn.Conv2d(40, 32, 1, bias=True),
                nn.Conv2d(80, 64, 1, bias=True),
            ]
        )
        self.msfb = MultiStreamFusionBlock(
            channels=(16, 32, 64), refinements=4, growth_ratio=growth_ratio
        )
        self.dfem = DynamicFeatureEnhancingModule(growth_ratio)
        self.up_conv1 = DepthwiseSeparableConv(32, 32, 3)
        self.up_conv2 = DepthwiseSeparableConv(32, 32, 3, activation=False)
        self.generator = DepthwiseSeparableConv(32, 3, 3, activation=False)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x2, x4, x8, x16 = self.backbone(x)
        streams = [
            self.input_projections[0](x4),
            self.input_projections[1](x8),
            self.input_projections[2](x16),
        ]
        streams = self.msfb(streams)
        feature = self.dfem(streams)
        feature = F.interpolate(
            feature, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return feature + self.up_conv2(self.up_conv1(feature))

    def generate(self, feature: torch.Tensor, hazy: torch.Tensor) -> torch.Tensor:
        return hazy + self.generator(feature)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feature = self.extract_features(x)
        return feature, self.generate(feature, x)


class ProgressiveFeedbackModule(nn.Module):
    def __init__(
        self,
        feature_channels: int = 32,
        hidden_channels: int = 36,
        growth_ratio: float = 0.75,
    ):
        super().__init__()
        self.input_conv = DepthwiseSeparableConv(6, hidden_channels, 3)
        self.feedback_estimation = nn.Sequential(
            LHRDB(hidden_channels, growth_ratio),
            LHRDB(hidden_channels, growth_ratio),
        )
        self.output_conv = DepthwiseSeparableConv(
            hidden_channels, feature_channels, 3, activation=False
        )

    def forward(self, dehazed: torch.Tensor, hazy: torch.Tensor) -> torch.Tensor:
        feature = self.input_conv(torch.cat([dehazed, hazy], dim=1))
        feature = self.feedback_estimation(feature)
        return self.output_conv(feature)


class PFONet(nn.Module):
    """PFONet with an initial output and T progressive feedback iterations."""

    def __init__(
        self,
        feedback_steps: int = 1,
        pretrained_backbone: bool = False,
        backbone_weights_path: Optional[str] = None,
        growth_ratio: float = 0.25,
        feedback_hidden_channels: int = 36,
        feedback_growth_ratio: float = 0.75,
    ):
        super().__init__()
        if feedback_steps < 0:
            raise ValueError("feedback_steps must be non-negative")
        self.feedback_steps = feedback_steps
        self.msdm = MultiStreamDehazingModule(
            pretrained_backbone, backbone_weights_path, growth_ratio
        )
        self.pfm = None
        if feedback_steps > 0:
            self.pfm = ProgressiveFeedbackModule(
                feature_channels=32,
                hidden_channels=feedback_hidden_channels,
                growth_ratio=feedback_growth_ratio,
            )

    def forward(self, hazy: torch.Tensor):
        feature, initial = self.msdm(hazy)
        outputs = [initial]
        current_feature = feature
        current_output = initial
        for _ in range(self.feedback_steps):
            assert self.pfm is not None
            current_feature = current_feature + self.pfm(current_output, hazy)
            current_output = self.msdm.generate(current_feature, hazy)
            outputs.append(current_output)
        if self.training:
            return outputs
        return outputs[-1].clamp(0.0, 1.0)
