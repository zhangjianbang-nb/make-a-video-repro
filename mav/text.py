"""Tiny word-level tokenizer for the synthetic caption vocabulary."""

from __future__ import annotations

import torch

from .config import COLORS, MAX_TEXT_LEN

WORDS = [
    "<pad>",   # 0
    "<null>",  # 1  unconditional / null conditioning token (used by CFG and video training)
    "a",       # 2
    "red",     # 3
    "green",   # 4
    "blue",    # 5
    "yellow",  # 6
    "purple",  # 7
    "cyan",    # 8
    "circle",  # 9
    "square",  # 10
    "triangle",  # 11
]
WORD_TO_ID = {w: i for i, w in enumerate(WORDS)}
VOCAB_SIZE = len(WORDS)
NULL_ID = WORD_TO_ID["<null>"]
PAD_ID = WORD_TO_ID["<pad>"]


def encode_caption(caption: str, max_len: int = MAX_TEXT_LEN) -> torch.Tensor:
    """Encode a caption string into a padded id tensor [max_len]."""
    ids = [WORD_TO_ID[w] for w in caption.lower().split()]
    if len(ids) > max_len:
        ids = ids[:max_len]
    ids = ids + [PAD_ID] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def null_ids(batch_size: int, max_len: int = MAX_TEXT_LEN, device=None) -> torch.Tensor:
    """All-null token ids [B, max_len] used for unconditional branches."""
    return torch.full((batch_size, max_len), NULL_ID, dtype=torch.long, device=device)


def captions_for_all_combinations() -> list[str]:
    from .config import SHAPES

    return [f"a {c} {s}" for c, _ in COLORS for s in SHAPES]


def parse_caption(caption: str) -> tuple[str, str]:
    """Return (color_name, shape_name) from a caption like 'a red circle'."""
    words = caption.lower().split()
    color = next(w for w in words if w in {c for c, _ in COLORS})
    shape = next(w for w in words if w in {"circle", "square", "triangle"})
    return color, shape
