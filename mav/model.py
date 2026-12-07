"""A small pixel-space text-to-image UNet with optional temporal layers.

Architecture follows the DDPM UNet used by DALL-E 2 / Make-A-Video in miniature:
residual blocks with time conditioning, spatial self-attention, cross-attention
to text tokens, and (optionally) temporal conv/attention for video.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    ATTN_RESOLUTIONS,
    BASE_CHANNELS,
    CHANNEL_MULT,
    IMAGE_SIZE,
    MAX_TEXT_LEN,
    NUM_RES_BLOCKS,
    TEXT_DIM,
    TEXT_HEADS,
    TEXT_LAYERS,
    TIME_EMB_DIM,
)
from .temporal import TemporalAttention, TemporalConv3d
from .text import VOCAB_SIZE


def sinusoidal_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1))
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, dim: int = TEXT_DIM,
                 heads: int = TEXT_HEADS, layers: int = TEXT_LAYERS,
                 max_len: int = MAX_TEXT_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids) + self.pos[:, : ids.shape[1]]
        h = self.encoder(h)
        return self.norm(h)


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Linear(channels, channels * 3)
        self.out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BT, N, C = x.shape
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        qkv = self.qkv(h).view(BT, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        h = h.transpose(1, 2).reshape(BT, N, C)
        return x + self.out(h)


class CrossAttention(nn.Module):
    def __init__(self, channels: int, heads: int, text_dim: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.to_q = nn.Linear(channels, channels)
        self.to_kv = nn.Linear(text_dim, channels * 2)
        self.out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        BT, N, C = x.shape
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        q = self.to_q(h).view(BT, N, self.heads, C // self.heads).transpose(1, 2)
        kv = self.to_kv(text)
        k, v = kv.chunk(2, dim=-1)
        k = k.view(BT, -1, self.heads, C // self.heads).transpose(1, 2)
        v = v.view(BT, -1, self.heads, C // self.heads).transpose(1, 2)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(BT, N, C)
        return x + self.out(h)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, temb_dim: int, temporal: bool = False):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.temporal = TemporalConv3d(out_ch) if temporal else None

    def forward(self, x: torch.Tensor, temb: torch.Tensor, B=None, T=None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        if self.temporal is not None and T is not None:
            h = self.temporal(h, B, T)
        return self.skip(x) + h


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, heads: int, text_dim: int, temporal: bool = False):
        super().__init__()
        self.spatial = SpatialAttention(channels, heads)
        self.cross = CrossAttention(channels, heads, text_dim)
        self.temporal = TemporalAttention(channels, heads) if temporal else None

    def forward(self, x: torch.Tensor, text: torch.Tensor, B=None, T=None) -> torch.Tensor:
        BT, C, H, W = x.shape
        h = x.reshape(BT, C, H * W).transpose(1, 2)
        h = self.spatial(h)
        h = self.cross(h, text)
        if self.temporal is not None and T is not None:
            h = self.temporal(h, B, T)
        return h.transpose(1, 2).reshape(BT, C, H, W)


class TemporalBlock(nn.Module):
    """Temporal attention only, used at the highest resolution where spatial
    attention is too expensive but frame-to-frame position consistency matters."""

    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.temporal = TemporalAttention(channels, heads)

    def forward(self, x: torch.Tensor, B: int, T: int) -> torch.Tensor:
        BT, C, H, W = x.shape
        h = x.reshape(BT, C, H * W).transpose(1, 2)
        h = self.temporal(h, B, T)
        return h.transpose(1, 2).reshape(BT, C, H, W)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = BASE_CHANNELS,
                 mult: tuple[int, ...] = CHANNEL_MULT, num_res: int = NUM_RES_BLOCKS,
                 attn_res: tuple[int, ...] = ATTN_RESOLUTIONS, text_dim: int = TEXT_DIM,
                 temporal: bool = False, temporal_conv: bool = True,
                 temporal_attn: bool = True):
        super().__init__()
        out_channels = in_ch
        channels = [base * m for m in mult]
        self.channels = channels
        self.temporal_enabled = temporal
        self.text_encoder = TextEncoder(dim=text_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(128, TIME_EMB_DIM), nn.SiLU(), nn.Linear(TIME_EMB_DIM, TIME_EMB_DIM)
        )
        self.conv_in = nn.Conv2d(in_ch, channels[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        in_ch = channels[0]
        for i, ch in enumerate(channels):
            blocks = nn.ModuleList()
            res = IMAGE_SIZE // (2 ** i)
            for _ in range(num_res):
                blocks.append(ResBlock(in_ch, ch, TIME_EMB_DIM, temporal=temporal and temporal_conv))
                in_ch = ch
                if res in attn_res:
                    blocks.append(AttentionBlock(ch, 4, text_dim, temporal=temporal and temporal_attn))
            if res == IMAGE_SIZE and temporal and temporal_attn:
                blocks.append(TemporalBlock(ch, 4))
            self.down_blocks.append(blocks)
            if i < len(channels) - 1:
                self.down_blocks.append(Downsample(ch))

        mid_ch = channels[-1]
        self.mid_block1 = ResBlock(mid_ch, mid_ch, TIME_EMB_DIM, temporal=temporal and temporal_conv)
        self.mid_attn = AttentionBlock(mid_ch, 4, text_dim, temporal=temporal and temporal_attn)
        self.mid_block2 = ResBlock(mid_ch, mid_ch, TIME_EMB_DIM, temporal=temporal and temporal_conv)

        self.up_blocks = nn.ModuleList()
        first = True
        for i in reversed(range(len(channels))):
            ch = channels[i]
            if not first:
                self.up_blocks.append(Upsample(in_ch))
                in_block = in_ch + ch
            else:
                in_block = in_ch
            blocks = nn.ModuleList()
            blocks.append(ResBlock(in_block, ch, TIME_EMB_DIM, temporal=temporal and temporal_conv))
            in_ch = ch
            for _ in range(1, num_res):
                blocks.append(ResBlock(ch, ch, TIME_EMB_DIM, temporal=temporal and temporal_conv))
            res = IMAGE_SIZE // (2 ** i)
            if res in attn_res:
                blocks.append(AttentionBlock(ch, 4, text_dim, temporal=temporal and temporal_attn))
            if res == IMAGE_SIZE and temporal and temporal_attn:
                blocks.append(TemporalBlock(ch, 4))
            self.up_blocks.append(blocks)
            first = False

        self.norm_out = nn.GroupNorm(8, channels[0])
        self.conv_out = nn.Conv2d(channels[0], out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, text_ids: torch.Tensor,
                T: int | None = None) -> torch.Tensor:
        """x: [B,3,H,W] when T is None, else [B,T,3,H,W]."""
        if T is None:
            B = x.shape[0]
            bt = None
            x4 = x
        else:
            B = x.shape[0]
            assert x.shape[1] == T, f"expected {T} frames, got {x.shape[1]}"
            x4 = x.reshape(B * T, *x.shape[2:])
            bt = (B, T)

        temb = self.time_mlp(sinusoidal_embedding(t, 128))
        text = self.text_encoder(text_ids)
        if bt is not None:
            temb = temb.repeat_interleave(T, dim=0)
            text = text.repeat_interleave(T, dim=0)

        h = self.conv_in(x4)
        hs: list[torch.Tensor] = []
        for block in self.down_blocks:
            if isinstance(block, nn.ModuleList):
                for b in block:
                    if isinstance(b, AttentionBlock):
                        h = b(h, text, *bt) if bt is not None else b(h, text)
                    elif isinstance(b, TemporalBlock):
                        h = b(h, *bt) if bt is not None else h
                    else:
                        h = b(h, temb, *bt) if bt is not None else b(h, temb)
            else:
                hs.append(h)
                h = block(h)

        h = self.mid_block1(h, temb, *bt) if bt is not None else self.mid_block1(h, temb)
        h = self.mid_attn(h, text, *bt) if bt is not None else self.mid_attn(h, text)
        h = self.mid_block2(h, temb, *bt) if bt is not None else self.mid_block2(h, temb)

        up_level = len(self.channels) - 1
        for block in self.up_blocks:
            if isinstance(block, nn.ModuleList):
                if up_level < len(self.channels) - 1:
                    h = torch.cat([h, hs.pop()], dim=1)
                for b in block:
                    if isinstance(b, AttentionBlock):
                        h = b(h, text, *bt) if bt is not None else b(h, text)
                    elif isinstance(b, TemporalBlock):
                        h = b(h, *bt) if bt is not None else h
                    else:
                        h = b(h, temb, *bt) if bt is not None else b(h, temb)
                up_level -= 1
            else:
                h = block(h)

        h = self.conv_out(F.silu(self.norm_out(h)))
        if bt is not None:
            h = h.reshape(B, T, *h.shape[1:])
        return h
