"""Temporal super-resolution (frame interpolation) and spatial super-resolution.

The paper's temporal SR is a learned frame-interpolation + super-resolution
stack; here we reproduce the interpolation half at 32x32.  Spatial SR is a small
residual conv net (32 -> 64).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Upsample


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class InterpNet(nn.Module):
    """Two frames -> the in-between frame (temporal SR / frame interpolation)."""

    def __init__(self, in_ch: int = 6, base: int = 48):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, base, 3, padding=1)
        self.enc0 = ConvBlock(base, base)
        self.down1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.enc1 = ConvBlock(base * 2, base * 2)
        self.down2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)
        self.enc2 = ConvBlock(base * 2, base * 2)
        self.up1 = Upsample(base * 2)
        self.dec1 = ConvBlock(base * 4, base * 2)
        self.up0 = Upsample(base * 2)
        self.dec0 = ConvBlock(base * 3, base)
        self.conv_out = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.enc0(self.conv_in(x))
        h1 = self.enc1(self.down1(h0))
        h2 = self.enc2(self.down2(h1))
        d1 = self.dec1(torch.cat([self.up1(h2), h1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), h0], dim=1))
        return self.conv_out(d0)


class SRNet(nn.Module):
    """Residual 2x spatial super-resolution (32 -> 64)."""

    def __init__(self, channels: int = 64, num_blocks: int = 4):
        super().__init__()
        self.conv_in = nn.Conv2d(3, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ConvBlock(channels, channels) for _ in range(num_blocks)])
        self.conv_out = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_out(self.blocks(self.conv_in(x)))
