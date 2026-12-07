"""Temporal layers used to inflate a 2D text-to-image UNet into a video UNet.

Two ingredients from Make-A-Video:
  * pseudo-3D convolution: a frozen 2D conv followed by a depthwise 1D conv
    along time (implemented here as a depthwise Conv3d with kernel (3,1,1));
  * temporal attention across frames, inserted after the spatial/text attention.

Both are zero-initialised, so the inflated model is *exactly* the image model at
step 0.  Only these layers are trainable during video adaptation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalConv3d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv3d(
            channels, channels,
            kernel_size=(kernel_size, 1, 1),
            padding=(kernel_size // 2, 0, 0),
            groups=channels,
            bias=True,
        )
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor, B: int, T: int) -> torch.Tensor:
        # x: [B*T, C, H, W] -> [B, C, T, H, W] -> temporal conv -> back
        BT, C, H, W = x.shape
        h = x.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        h = self.conv(h)
        h = h.permute(0, 2, 1, 3, 4).reshape(BT, C, H, W)
        return x + h


class TemporalAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, max_frames: int = 32):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        # Learned temporal position embedding lets attention model frame order
        # (without it, attention over T is permutation-invariant).
        self.pos = nn.Parameter(torch.zeros(1, max_frames, channels))
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, x: torch.Tensor, B: int, T: int) -> torch.Tensor:
        # x: [B*T, N, C]; attention is over the T axis for each spatial position.
        BT, N, C = x.shape
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        h = h.view(B, T, N, C).permute(0, 2, 1, 3).reshape(B * N, T, C)
        h = h + self.pos[:, :T]
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h.view(B, N, T, C).permute(0, 2, 1, 3).reshape(BT, N, C)
        return x + h


def temporal_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if "temporal" in n]


def freeze_spatial(model: nn.Module) -> tuple[int, int]:
    """Freeze everything except temporal layers. Returns (trainable, frozen) counts."""
    trainable = frozen = 0
    for name, p in model.named_parameters():
        if "temporal" in name:
            p.requires_grad_(True)
            trainable += p.numel()
        else:
            p.requires_grad_(False)
            frozen += p.numel()
    return trainable, frozen
