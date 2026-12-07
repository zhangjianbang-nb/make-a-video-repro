"""Procedural image/video data.

Images: one coloured shape on a light background, captioned "a <color> <shape>".
Videos: the same shape moving with constant velocity, **without any captions**.
That asymmetry is the whole point of Make-A-Video: spatial/text knowledge comes
from captioned images, temporal knowledge comes from unlabelled video.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from .config import BG, COLORS, IMAGE_SIZE, RENDER_SCALE, SHAPES, VIDEO_FRAMES
from .text import encode_caption


def _draw_shape(draw: ImageDraw.ImageDraw, shape_idx: int, cx: float, cy: float, r: float, color):
    if shape_idx == 0:  # circle
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape_idx == 1:  # square
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
    else:  # triangle
        pts = [(cx, cy - r * 1.15), (cx - r * 1.0, cy + r * 0.9), (cx + r * 1.0, cy + r * 0.9)]
        draw.polygon(pts, fill=color)


def render_frame(color_idx: int, shape_idx: int, cx: float, cy: float,
                 size: int = IMAGE_SIZE, scale: int = RENDER_SCALE) -> np.ndarray:
    """Render one frame at `size` resolution. cx/cy are in output pixels."""
    big = size * scale
    img = Image.new("RGB", (big, big), BG)
    draw = ImageDraw.Draw(img)
    radius = size * 0.14 * scale
    _draw_shape(draw, shape_idx, cx * scale, cy * scale, radius, COLORS[color_idx][1])
    img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def make_image_pool(n: int, seed: int, size: int = IMAGE_SIZE):
    """Generate n captioned images. Returns dict of arrays/lists."""
    rng = np.random.default_rng(seed)
    images = np.empty((n, size, size, 3), dtype=np.uint8)
    color_ids = np.empty(n, dtype=np.int64)
    shape_ids = np.empty(n, dtype=np.int64)
    captions: list[str] = []
    margin = size * 7.0 / 32.0
    for i in range(n):
        c = int(rng.integers(0, len(COLORS)))
        s = int(rng.integers(0, len(SHAPES)))
        cx = float(rng.uniform(margin, size - margin))
        cy = float(rng.uniform(margin, size - margin))
        images[i] = render_frame(c, s, cx, cy, size=size)
        color_ids[i] = c
        shape_ids[i] = s
        captions.append(f"a {COLORS[c][0]} {SHAPES[s]}")
    return {"images": images, "color_ids": color_ids, "shape_ids": shape_ids, "captions": captions}


def _sample_trajectory(rng: np.random.Generator, size: int, frames: int, margin: float):
    """Constant-velocity trajectory that stays inside the canvas (no bounce).

    A no-bounce trajectory makes the temporal-smoothness metric interpretable:
    a perfect video has zero acceleration, while independent per-frame samples
    have random jumps.
    """
    # Keep the total displacement comparable across frame counts (8 or 16).
    speed_scale = 7.0 / max(frames - 1, 1)
    while True:
        speed = float(rng.uniform(1.4, 2.4)) * speed_scale
        theta = float(rng.uniform(0, 2 * math.pi))
        vx, vy = speed * math.cos(theta), speed * math.sin(theta)
        span = frames - 1
        # Feasible start range for each axis given the velocity.
        if vx >= 0:
            lo_x, hi_x = margin, size - margin - vx * span
        else:
            lo_x, hi_x = margin - vx * span, size - margin
        if vy >= 0:
            lo_y, hi_y = margin, size - margin - vy * span
        else:
            lo_y, hi_y = margin - vy * span, size - margin
        if hi_x - lo_x > 0.5 and hi_y - lo_y > 0.5:
            cx0 = float(rng.uniform(lo_x, hi_x))
            cy0 = float(rng.uniform(lo_y, hi_y))
            return cx0, cy0, vx, vy


def make_video_pool(n: int, seed: int, frames: int = VIDEO_FRAMES, size: int = IMAGE_SIZE):
    """Generate n unlabelled videos (frames only; labels kept only for evaluation)."""
    rng = np.random.default_rng(seed)
    videos = np.empty((n, frames, size, size, 3), dtype=np.uint8)
    color_ids = np.empty(n, dtype=np.int64)
    shape_ids = np.empty(n, dtype=np.int64)
    margin = size * 7.0 / 32.0
    for i in range(n):
        c = int(rng.integers(0, len(COLORS)))
        s = int(rng.integers(0, len(SHAPES)))
        cx, cy, vx, vy = _sample_trajectory(rng, size, frames, margin)
        for t in range(frames):
            videos[i, t] = render_frame(c, s, cx + vx * t, cy + vy * t, size=size)
        color_ids[i] = c
        shape_ids[i] = s
    return {"videos": videos, "color_ids": color_ids, "shape_ids": shape_ids}


class ImagePoolDataset(Dataset):
    """Captioned images for the base text-to-image model."""

    def __init__(self, pool: dict):
        self.images = torch.from_numpy(pool["images"])
        self.text_ids = torch.stack([encode_caption(c) for c in pool["captions"]])

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int):
        img = self.images[idx].float().permute(2, 0, 1) / 127.5 - 1.0
        return img, self.text_ids[idx]


class VideoPoolDataset(Dataset):
    """Unlabelled videos for temporal-layer training.

    `__getitem__` deliberately returns *only* frames.  The training script has
    no access to colour/shape/caption labels here, which is the paper's
    "without text-video data" condition.
    """

    def __init__(self, pool: dict):
        self.videos = torch.from_numpy(pool["videos"])

    def __len__(self) -> int:
        return self.videos.shape[0]

    def __getitem__(self, idx: int):
        frames = self.videos[idx].float().permute(0, 3, 1, 2) / 127.5 - 1.0
        return frames
