"""
Baseline Siamese U-Net for binary change detection.

This module intentionally keeps only the baseline encoder-decoder path used by
the Korean benchmark and the shared building blocks required by UrbanCDNet.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3x3 convolutions with batch normalization and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None) -> None:
        super().__init__()
        mid_channels = mid_channels or out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Downscale by max-pooling followed by a double convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscale and merge with a skip feature before convolution."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SiameseEncoder(nn.Module):
    """Shared encoder used for both temporal inputs."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5


class SiameseUNet(nn.Module):
    """FC-Siam-diff style Siamese U-Net baseline."""

    def __init__(self, in_channels: int = 3, n_classes: int = 1, base_channels: int = 64) -> None:
        super().__init__()
        self.encoder = SiameseEncoder(in_channels, base_channels)

        factor = 2
        self.up1 = Up(base_channels * 16 + base_channels * 8, base_channels * 8 // factor, bilinear=True)
        self.up2 = Up((base_channels * 8 // factor) + base_channels * 4, base_channels * 4 // factor, bilinear=True)
        self.up3 = Up((base_channels * 4 // factor) + base_channels * 2, base_channels * 2 // factor, bilinear=True)
        self.up4 = Up((base_channels * 2 // factor) + base_channels, base_channels // factor, bilinear=True)
        self.up5_conv = DoubleConv(base_channels // factor, base_channels)
        self.outc = OutConv(base_channels, n_classes)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        f1_1, f1_2, f1_3, f1_4, f1_5 = self.encoder(img1)
        f2_1, f2_2, f2_3, f2_4, f2_5 = self.encoder(img2)

        x5 = torch.abs(f1_5 - f2_5)
        x4 = torch.abs(f1_4 - f2_4)
        x3 = torch.abs(f1_3 - f2_3)
        x2 = torch.abs(f1_2 - f2_2)
        x1 = torch.abs(f1_1 - f2_1)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.up5_conv(x)
        return self.outc(x)


__all__ = [
    "DoubleConv",
    "Down",
    "OutConv",
    "SiameseEncoder",
    "SiameseUNet",
    "Up",
]
