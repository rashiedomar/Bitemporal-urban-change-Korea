"""
UrbanCDNet internal experiment module.

This file keeps the original UrbanLight-ABNet experiment naming used during
development, while the final released method is referred to publicly as
UrbanCDNet.

A lightweight Siamese change detector for urban building monitoring with:
- appearance-robust feature comparison using instance-normalized temporal diffs
- multi-scale decoder for small changed buildings
- boundary-guided refinement for sharper building localization
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from models.siamese_unet import DoubleConv, SiameseEncoder, Up
except ModuleNotFoundError:
    from change_detection.models.siamese_unet import DoubleConv, SiameseEncoder, Up


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels),
            DepthwiseSeparableConv(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = LightConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class LightUp(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = LightConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SiameseLightEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 6, base_channels * 8]
        self.stem = LightConvBlock(in_channels, channels[0])
        self.down1 = LightDown(channels[0], channels[1])
        self.down2 = LightDown(channels[1], channels[2])
        self.down3 = LightDown(channels[2], channels[3])
        self.down4 = LightDown(channels[3], channels[4])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x1 = self.stem(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5


class AppearanceRobustDiff(nn.Module):
    """
    Fuse raw temporal difference with instance-normalized difference.

    The normalized branch is less sensitive to global brightness and contrast
    mismatch, while the raw branch preserves absolute appearance change cues.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = LightConvBlock(channels * 2, channels)

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_diff = torch.abs(feat_a - feat_b)
        norm_diff = torch.abs(self.norm(feat_a) - self.norm(feat_b))
        gate = self.gate(torch.cat([raw_diff, norm_diff], dim=1))
        fused = torch.cat([(1.0 - gate) * raw_diff, gate * norm_diff], dim=1)
        return self.refine(fused), gate


class BoundaryGuidanceHead(nn.Module):
    def __init__(self, in_channels: int, refine_channels: int) -> None:
        super().__init__()
        self.pre = LightConvBlock(in_channels, refine_channels)
        self.logits = nn.Conv2d(refine_channels, 1, kernel_size=1)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.pre(feat)
        logits = self.logits(feat)
        return feat, logits


class UrbanLightABNet(nn.Module):
    """
    Lightweight appearance-robust and boundary-aware network.

    Returns:
    - change logits
    - auxiliary boundary logits
    """

    def __init__(self, in_channels: int = 3, n_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        if n_classes != 1:
            raise ValueError("UrbanLightABNet currently supports binary change detection only.")

        self.encoder = SiameseLightEncoder(in_channels=in_channels, base_channels=base_channels)
        c1, c2, c3, c4, c5 = [base_channels, base_channels * 2, base_channels * 4, base_channels * 6, base_channels * 8]

        self.diff1 = AppearanceRobustDiff(c1)
        self.diff2 = AppearanceRobustDiff(c2)
        self.diff3 = AppearanceRobustDiff(c3)
        self.diff4 = AppearanceRobustDiff(c4)
        self.diff5 = AppearanceRobustDiff(c5)

        self.up1 = LightUp(c5, c4, c4)
        self.up2 = LightUp(c4, c3, c3)
        self.up3 = LightUp(c3, c2, c2)
        self.up4 = LightUp(c2, c1, c1)

        self.boundary_head = BoundaryGuidanceHead(c1, c1)
        self.final_refine = LightConvBlock(c1, c1)
        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1, a2, a3, a4, a5 = self.encoder(img_a)
        b1, b2, b3, b4, b5 = self.encoder(img_b)

        d1, _ = self.diff1(a1, b1)
        d2, _ = self.diff2(a2, b2)
        d3, _ = self.diff3(a3, b3)
        d4, _ = self.diff4(a4, b4)
        d5, _ = self.diff5(a5, b5)

        x = self.up1(d5, d4)
        x = self.up2(x, d3)
        x = self.up3(x, d2)
        x = self.up4(x, d1)

        boundary_feat, boundary_logits = self.boundary_head(d1)
        boundary_att = torch.sigmoid(boundary_logits)
        x = x + boundary_feat * boundary_att
        x = self.final_refine(x)
        change_logits = self.out_conv(x)
        return change_logits, boundary_logits


class AppearanceRobustDiffV2(nn.Module):
    """
    Stronger appearance-robust comparison block.

    Compared with the v1 lightweight block, this version keeps more semantic
    capacity and also injects a similarity cue so the model can distinguish
    real structural change from photometric mismatch.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(channels, affine=False)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            DoubleConv(channels, channels),
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_diff = torch.abs(feat_a - feat_b)

        feat_a_norm = F.normalize(self.instance_norm(feat_a), p=2, dim=1)
        feat_b_norm = F.normalize(self.instance_norm(feat_b), p=2, dim=1)
        norm_diff = torch.abs(feat_a_norm - feat_b_norm)
        similarity = feat_a_norm * feat_b_norm

        gate_input = torch.cat([raw_diff, norm_diff, similarity], dim=1)
        gate = self.gate(gate_input)
        fused = torch.cat([raw_diff * (1.0 - gate), norm_diff * gate, similarity], dim=1)
        return self.refine(fused), gate


class LightweightTemporalAlignment(nn.Module):
    """
    Lightweight local alignment cue for bitemporal features.

    This module estimates a small local displacement field using a correlation
    volume and soft-argmax, then warps feat_b toward feat_a. The returned
    difference starts from the raw baseline difference and only gradually
    deviates toward the aligned difference through a learnable residual gate.
    """

    def __init__(self, radius: int = 2, temperature: float = 0.1) -> None:
        super().__init__()
        self.radius = radius
        self.temperature = temperature
        offsets = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                offsets.append([dx, dy])  # [dx, dy]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _channels, height, width = feat_a.shape

        raw_diff = torch.abs(feat_a - feat_b)

        feat_a_norm = F.normalize(feat_a, p=2, dim=1)
        feat_b_norm = F.normalize(feat_b, p=2, dim=1)

        y_coords = torch.arange(height, dtype=torch.float32, device=feat_a.device)
        x_coords = torch.arange(width, dtype=torch.float32, device=feat_a.device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")
        base_y = (2.0 * grid_y / (height - 1)) - 1.0 if height > 1 else grid_y * 0.0
        base_x = (2.0 * grid_x / (width - 1)) - 1.0 if width > 1 else grid_x * 0.0

        corr_list = []
        for dx, dy in self.offsets.tolist():
            offset_x = 2.0 * dx / (width - 1) if width > 1 else 0.0
            offset_y = 2.0 * dy / (height - 1) if height > 1 else 0.0
            grid = torch.stack([base_x + offset_x, base_y + offset_y], dim=-1)  # [H, W, 2] = [x, y]
            grid = grid.unsqueeze(0).expand(bsz, -1, -1, -1)
            feat_b_shifted = F.grid_sample(
                feat_b_norm,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            corr = (feat_a_norm * feat_b_shifted).sum(dim=1, keepdim=True)
            corr_list.append(corr)

        corr_volume = torch.cat(corr_list, dim=1)
        prob = F.softmax(corr_volume / self.temperature, dim=1)
        offsets = self.offsets.view(1, -1, 1, 1, 2)
        flow = (prob.unsqueeze(-1) * offsets).sum(dim=1)  # [B, H, W, 2] = [dx, dy]
        flow = flow.permute(0, 3, 1, 2).contiguous()  # [B, 2, H, W]

        flow_x = flow[:, 0]
        flow_y = flow[:, 1]
        flow_x_norm = 2.0 * flow_x / (width - 1) if width > 1 else flow_x * 0.0
        flow_y_norm = 2.0 * flow_y / (height - 1) if height > 1 else flow_y * 0.0
        warp_grid = torch.stack(
            [
                base_x.unsqueeze(0).expand(bsz, -1, -1) + flow_x_norm,
                base_y.unsqueeze(0).expand(bsz, -1, -1) + flow_y_norm,
            ],
            dim=-1,
        )
        feat_b_warped = F.grid_sample(
            feat_b,
            warp_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        aligned_diff = torch.abs(feat_a - feat_b_warped)
        diff_final = raw_diff + self.gamma * (aligned_diff - raw_diff)
        return diff_final, flow


class AlignmentAwareAppearanceDiffV4(nn.Module):
    """
    Appearance-robust comparison with an explicit alignment cue.

    Used at the middle/deep encoder scales where the remaining v3 failures are
    most likely to come from small spatial displacement and pseudo-change
    around building boundaries.
    """

    def __init__(self, channels: int, radius: int = 2, temperature: float = 0.1) -> None:
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(channels, affine=False)
        self.alignment = LightweightTemporalAlignment(radius=radius, temperature=temperature)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            DoubleConv(channels, channels),
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_diff = torch.abs(feat_a - feat_b)
        aligned_diff, flow = self.alignment(feat_a, feat_b)

        feat_a_norm = F.normalize(self.instance_norm(feat_a), p=2, dim=1)
        feat_b_norm = F.normalize(self.instance_norm(feat_b), p=2, dim=1)
        norm_diff = torch.abs(feat_a_norm - feat_b_norm)
        similarity = feat_a_norm * feat_b_norm

        gate_input = torch.cat([raw_diff, aligned_diff, norm_diff, similarity], dim=1)
        gate = self.gate(gate_input)
        fused = torch.cat(
            [
                raw_diff * (1.0 - gate),
                aligned_diff * gate,
                norm_diff * gate,
                similarity,
            ],
            dim=1,
        )
        _ = flow  # kept for future visualization/debugging hooks
        return self.refine(fused), gate


class UrbanLightABNetV2(nn.Module):
    """
    Stronger but still lightweight thesis model.

    Design choices:
    - keep the appearance-robust comparison idea
    - use a more expressive shared Siamese encoder/decoder than v1
    - keep boundary supervision auxiliary only, so it sharpens features
      without directly injecting noisy edge responses into the main mask path
    """

    def __init__(self, in_channels: int = 3, n_classes: int = 1, base_channels: int = 48) -> None:
        super().__init__()
        if n_classes != 1:
            raise ValueError("UrbanLightABNetV2 currently supports binary change detection only.")

        self.encoder = SiameseEncoder(in_channels=in_channels, base_channels=base_channels)
        c1, c2, c3, c4, c5 = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ]

        self.diff1 = AppearanceRobustDiffV2(c1)
        self.diff2 = AppearanceRobustDiffV2(c2)
        self.diff3 = AppearanceRobustDiffV2(c3)
        self.diff4 = AppearanceRobustDiffV2(c4)
        self.diff5 = AppearanceRobustDiffV2(c5)

        factor = 2
        self.up1 = Up(c5 + c4, c4 // factor, bilinear=True)
        self.up2 = Up((c4 // factor) + c3, c3 // factor, bilinear=True)
        self.up3 = Up((c3 // factor) + c2, c2 // factor, bilinear=True)
        self.up4 = Up((c2 // factor) + c1, c1 // factor, bilinear=True)
        self.up5_conv = DoubleConv(c1 // factor, c1)

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)
        self.boundary_head = nn.Sequential(
            DoubleConv(c1, c1),
            nn.Conv2d(c1, 1, kernel_size=1),
        )

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1, a2, a3, a4, a5 = self.encoder(img_a)
        b1, b2, b3, b4, b5 = self.encoder(img_b)

        d1, _ = self.diff1(a1, b1)
        d2, _ = self.diff2(a2, b2)
        d3, _ = self.diff3(a3, b3)
        d4, _ = self.diff4(a4, b4)
        d5, _ = self.diff5(a5, b5)

        x = self.up1(d5, d4)
        x = self.up2(x, d3)
        x = self.up3(x, d2)
        x = self.up4(x, d1)
        x = self.up5_conv(x)

        change_logits = self.out_conv(x)
        boundary_logits = self.boundary_head(x)
        return change_logits, boundary_logits


class LightweightASPP(nn.Module):
    """
    Lightweight context module for scene-level disambiguation.

    This is aimed at the remaining v2 failure mode: scene-specific false
    positives where local differences are not enough and wider context is
    needed to suppress hallucinated change.
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(32, channels // reduction)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.branch1 = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, padding=2, dilation=2, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, padding=4, dilation=4, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(mid * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            DoubleConv(channels, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_reduced = self.reduce(x)
        b1 = self.branch1(x_reduced)
        b2 = self.branch2(x_reduced)
        b3 = self.branch3(x_reduced)
        bg = self.global_pool(x_reduced)
        bg = F.interpolate(bg, size=x_reduced.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([b1, b2, b3, bg], dim=1))


class SceneCalibrationGate(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(16, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.net(x)
        return x * gate + x


class UrbanLightABNetV3(nn.Module):
    """
    V3: stronger scene-aware variant.

    Changes from v2:
    - lightweight ASPP-style bottleneck context
    - scene calibration gate on the final decoder feature
    - same appearance-robust comparison path and auxiliary boundary supervision
    """

    def __init__(self, in_channels: int = 3, n_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        if n_classes != 1:
            raise ValueError("UrbanLightABNetV3 currently supports binary change detection only.")

        self.encoder = SiameseEncoder(in_channels=in_channels, base_channels=base_channels)
        c1, c2, c3, c4, c5 = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ]

        self.diff1 = AppearanceRobustDiffV2(c1)
        self.diff2 = AppearanceRobustDiffV2(c2)
        self.diff3 = AppearanceRobustDiffV2(c3)
        self.diff4 = AppearanceRobustDiffV2(c4)
        self.diff5 = AppearanceRobustDiffV2(c5)

        self.context5 = LightweightASPP(c5, reduction=4)

        factor = 2
        self.up1 = Up(c5 + c4, c4 // factor, bilinear=True)
        self.up2 = Up((c4 // factor) + c3, c3 // factor, bilinear=True)
        self.up3 = Up((c3 // factor) + c2, c2 // factor, bilinear=True)
        self.up4 = Up((c2 // factor) + c1, c1 // factor, bilinear=True)
        self.up5_conv = DoubleConv(c1 // factor, c1)
        self.scene_gate = SceneCalibrationGate(c1, reduction=4)

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)
        self.boundary_head = nn.Sequential(
            DoubleConv(c1, c1),
            nn.Conv2d(c1, 1, kernel_size=1),
        )

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1, a2, a3, a4, a5 = self.encoder(img_a)
        b1, b2, b3, b4, b5 = self.encoder(img_b)

        d1, _ = self.diff1(a1, b1)
        d2, _ = self.diff2(a2, b2)
        d3, _ = self.diff3(a3, b3)
        d4, _ = self.diff4(a4, b4)
        d5, _ = self.diff5(a5, b5)

        d5 = self.context5(d5)

        x = self.up1(d5, d4)
        x = self.up2(x, d3)
        x = self.up3(x, d2)
        x = self.up4(x, d1)
        x = self.up5_conv(x)
        x = self.scene_gate(x)

        change_logits = self.out_conv(x)
        boundary_logits = self.boundary_head(x)
        return change_logits, boundary_logits


class UrbanLightABNetV4(nn.Module):
    """
    V4: alignment-aware extension of the current best v3 model.

    Changes from v3:
    - keep the same lightweight scene-aware decoder path
    - add explicit temporal alignment cues at x3 and x4 before comparison
    - preserve the appearance-robust, calibration, and boundary components
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 1,
        base_channels: int = 32,
        use_alignment: bool = True,
        use_context: bool = True,
        use_scene_gate: bool = True,
        use_boundary_head: bool = True,
    ) -> None:
        super().__init__()
        if n_classes != 1:
            raise ValueError("UrbanLightABNetV4 currently supports binary change detection only.")

        self.encoder = SiameseEncoder(in_channels=in_channels, base_channels=base_channels)
        c1, c2, c3, c4, c5 = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ]

        self.use_alignment = use_alignment
        self.use_context = use_context
        self.use_scene_gate = use_scene_gate
        self.use_boundary_head = use_boundary_head

        self.diff1 = AppearanceRobustDiffV2(c1)
        self.diff2 = AppearanceRobustDiffV2(c2)
        if use_alignment:
            self.diff3 = AlignmentAwareAppearanceDiffV4(c3, radius=2, temperature=0.1)
            self.diff4 = AlignmentAwareAppearanceDiffV4(c4, radius=3, temperature=0.1)
        else:
            self.diff3 = AppearanceRobustDiffV2(c3)
            self.diff4 = AppearanceRobustDiffV2(c4)
        self.diff5 = AppearanceRobustDiffV2(c5)

        self.context5 = LightweightASPP(c5, reduction=4) if use_context else nn.Identity()

        factor = 2
        self.up1 = Up(c5 + c4, c4 // factor, bilinear=True)
        self.up2 = Up((c4 // factor) + c3, c3 // factor, bilinear=True)
        self.up3 = Up((c3 // factor) + c2, c2 // factor, bilinear=True)
        self.up4 = Up((c2 // factor) + c1, c1 // factor, bilinear=True)
        self.up5_conv = DoubleConv(c1 // factor, c1)
        self.scene_gate = SceneCalibrationGate(c1, reduction=4) if use_scene_gate else nn.Identity()

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)
        self.boundary_head = (
            nn.Sequential(
                DoubleConv(c1, c1),
                nn.Conv2d(c1, 1, kernel_size=1),
            )
            if use_boundary_head
            else None
        )

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        a1, a2, a3, a4, a5 = self.encoder(img_a)
        b1, b2, b3, b4, b5 = self.encoder(img_b)

        d1, _ = self.diff1(a1, b1)
        d2, _ = self.diff2(a2, b2)
        d3, _ = self.diff3(a3, b3)
        d4, _ = self.diff4(a4, b4)
        d5, _ = self.diff5(a5, b5)

        d5 = self.context5(d5)

        x = self.up1(d5, d4)
        x = self.up2(x, d3)
        x = self.up3(x, d2)
        x = self.up4(x, d1)
        x = self.up5_conv(x)
        x = self.scene_gate(x)

        change_logits = self.out_conv(x)
        boundary_logits = self.boundary_head(x) if self.boundary_head is not None else None
        return change_logits, boundary_logits
