"""A tiny colour/shape classifier used only for evaluation (text alignment).

It is trained on held-out synthetic images, never on generated samples, so it is
an independent judge of whether a generated frame matches its caption.
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import COLORS, SHAPES
from .data import make_image_pool
from .utils import Logger, set_seed


class ShapeClassifier(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        c = channels
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 3, padding=1), nn.GroupNorm(8, c), nn.SiLU(),
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1), nn.GroupNorm(8, c * 2), nn.SiLU(),
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1), nn.GroupNorm(8, c * 4), nn.SiLU(),
            nn.Conv2d(c * 4, c * 4, 3, stride=2, padding=1), nn.GroupNorm(8, c * 4), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.color_head = nn.Linear(c * 4, len(COLORS))
        self.shape_head = nn.Linear(c * 4, len(SHAPES))

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.color_head(h), self.shape_head(h)


class ClassifierDataset(Dataset):
    def __init__(self, pool: dict):
        self.images = torch.from_numpy(pool["images"])
        self.color = torch.from_numpy(pool["color_ids"])
        self.shape = torch.from_numpy(pool["shape_ids"])

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int):
        img = self.images[idx].float().permute(2, 0, 1) / 127.5 - 1.0
        return img, self.color[idx], self.shape[idx]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-images", type=int, default=8000)
    p.add_argument("--data-seed", type=int, default=777)
    p.add_argument("--eval-images", type=int, default=1000)
    p.add_argument("--eval-seed", type=int, default=778)
    p.add_argument("--out-dir", default="results/classifier")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(42)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "train_log.jsonl"))

    pool = make_image_pool(args.num_images, seed=args.data_seed)
    dl = DataLoader(ClassifierDataset(pool), batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = ShapeClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    for epoch in range(1, args.epochs + 1):
        model.train()
        correct_c = correct_s = total = 0
        for x, c, s in dl:
            x, c, s = x.to(device), c.to(device), s.to(device)
            lc, ls = model(x)
            loss = F.cross_entropy(lc, c) + F.cross_entropy(ls, s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            correct_c += (lc.argmax(1) == c).sum().item()
            correct_s += (ls.argmax(1) == s).sum().item()
            total += x.shape[0]
        logger.log(event="epoch", epoch=epoch, color_acc=round(correct_c / total, 4),
                   shape_acc=round(correct_s / total, 4))

    eval_pool = make_image_pool(args.eval_images, seed=args.eval_seed)
    acc_c, acc_s = evaluate(model, eval_pool, device)
    torch.save({"model": model.state_dict(), "config": vars(args),
                "eval_color_acc": acc_c, "eval_shape_acc": acc_s},
               os.path.join(args.out_dir, "ckpt_final.pt"))
    logger.log(event="eval", color_acc=round(acc_c, 4), shape_acc=round(acc_s, 4))


@torch.no_grad()
def evaluate(model: ShapeClassifier, pool: dict, device: str) -> tuple[float, float]:
    model.eval()
    images = torch.from_numpy(pool["images"]).float().permute(0, 3, 1, 2) / 127.5 - 1.0
    color = torch.from_numpy(pool["color_ids"])
    shape = torch.from_numpy(pool["shape_ids"])
    correct_c = correct_s = 0
    bs = 256
    for i in range(0, images.shape[0], bs):
        x = images[i:i + bs].to(device)
        lc, ls = model(x)
        correct_c += (lc.argmax(1).cpu() == color[i:i + bs]).sum().item()
        correct_s += (ls.argmax(1).cpu() == shape[i:i + bs]).sum().item()
    n = images.shape[0]
    return correct_c / n, correct_s / n


def load_classifier(path: str, device: str) -> ShapeClassifier:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ShapeClassifier()
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model


if __name__ == "__main__":
    main()
