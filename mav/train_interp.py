"""Train the frame-interpolation network (temporal super-resolution)."""

from __future__ import annotations

import argparse
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import make_video_pool
from .sr import InterpNet
from .utils import Logger, count_params, set_seed


class TripletDataset(Dataset):
    """(even frame, next even frame) -> the odd frame in between. No labels."""

    def __init__(self, pool: dict):
        self.videos = torch.from_numpy(pool["videos"])

    def __len__(self) -> int:
        return self.videos.shape[0]

    def __getitem__(self, idx: int):
        frames = self.videos[idx].float().permute(0, 3, 1, 2) / 127.5 - 1.0
        T = frames.shape[0]
        i = random.randrange(0, (T - 1) // 2) * 2
        inp = torch.cat([frames[i], frames[i + 2]], dim=0)
        return inp, frames[i + 1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num-videos", type=int, default=4000)
    p.add_argument("--data-seed", type=int, default=9012)
    p.add_argument("--eval-videos", type=int, default=200)
    p.add_argument("--eval-seed", type=int, default=9013)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--out-dir", default="results/interp")
    p.add_argument("--device", default=None)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.steps = min(args.steps, 20)
        args.num_videos = min(args.num_videos, 64)
        args.batch_size = min(args.batch_size, 8)
        args.eval_videos = 8

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "train_log.jsonl"))

    pool = make_video_pool(args.num_videos, seed=args.data_seed, frames=16)
    ds = TripletDataset(pool)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    model = InterpNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    logger.log(event="start", device=device, params=count_params(model),
               steps=args.steps, batch_size=args.batch_size, num_videos=args.num_videos)

    data_iter = iter(dl)
    step = 0
    running = 0.0
    while step < args.steps:
        try:
            inp, tgt = next(data_iter)
        except StopIteration:
            data_iter = iter(dl)
            inp, tgt = next(data_iter)
        inp, tgt = inp.to(device), tgt.to(device)
        pred = model(inp)
        loss = F.l1_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        running += loss.item()
        if step % args.log_every == 0:
            logger.log(event="train", step=step, l1=round(running / args.log_every, 5))

    torch.save({"model": model.state_dict(), "config": vars(args)},
               os.path.join(args.out_dir, "ckpt_final.pt"))
    psnr = evaluate(model, args.eval_videos, args.eval_seed, device)
    logger.log(event="eval", psnr=round(psnr, 3), eval_videos=args.eval_videos)
    logger.log(event="done", step=step)


@torch.no_grad()
def evaluate(model: InterpNet, n: int, seed: int, device: str) -> float:
    pool = make_video_pool(n, seed=seed, frames=16)
    videos = torch.from_numpy(pool["videos"]).float().permute(0, 1, 4, 2, 3) / 127.5 - 1.0
    model.eval()
    mse_sum = 0.0
    count = 0
    for v in videos:
        v = v.to(device)
        for i in range(0, v.shape[0] - 2, 2):
            pred = model(torch.cat([v[i], v[i + 2]], dim=0)[None]).clamp(-1, 1)
            mse_sum += F.mse_loss(pred[0], v[i + 1]).item()
            count += 1
    model.train()
    return 10.0 * torch.log10(torch.tensor(4.0 / (mse_sum / max(count, 1)))).item()


if __name__ == "__main__":
    main()
