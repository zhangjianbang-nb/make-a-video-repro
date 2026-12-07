"""Small utilities: seeding, EMA, logging, image/video export."""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.utils import make_grid


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class EMA:
    """Exponential moving average over a selected state_dict."""

    def __init__(self, state_dict: dict[str, torch.Tensor], decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in state_dict.items()}

    @torch.no_grad()
    def update(self, state_dict: dict[str, torch.Tensor]) -> None:
        for k, v in state_dict.items():
            if k not in self.shadow:
                continue
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model: nn.Module, strict: bool = True) -> None:
        model.load_state_dict(self.shadow, strict=strict)


class Logger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.start = time.time()

    def log(self, **kwargs) -> None:
        kwargs.setdefault("elapsed_s", round(time.time() - self.start, 1))
        line = json.dumps(kwargs, ensure_ascii=False)
        with open(self.path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    """x: [3,H,W] or [H,W,3] in [-1,1] -> PIL image."""
    if x.ndim == 3 and x.shape[0] == 3:
        x = x.permute(1, 2, 0)
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(x)


def save_strip(frames: torch.Tensor, path: str, scale: int = 4) -> None:
    """frames: [T,3,H,W] in [-1,1]. Saves a horizontal strip, upscaled."""
    grid = make_grid(frames, nrow=frames.shape[0], padding=2, pad_value=1.0)
    img = tensor_to_pil(grid)
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)


def save_grid(images: torch.Tensor, path: str, nrow: int = 8, scale: int = 4) -> None:
    grid = make_grid(images, nrow=nrow, padding=2, pad_value=1.0)
    img = tensor_to_pil(grid)
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
