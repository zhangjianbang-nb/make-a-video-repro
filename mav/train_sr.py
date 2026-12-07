"""Train the spatial super-resolution network (32 -> 64, images only)."""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import make_image_pool
from .sr import SRNet
from .utils import Logger, count_params, set_seed


class SRDataset(Dataset):
    def __init__(self, pool: dict):
        self.images = torch.from_numpy(pool["images"])

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int):
        tgt = self.images[idx].float().permute(2, 0, 1) / 127.5 - 1.0
        low = F.interpolate(tgt[None], size=32, mode="area")[0]
        inp = F.interpolate(low[None], size=64, mode="bicubic", align_corners=False)[0]
        return inp, tgt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num-images", type=int, default=20000)
    p.add_argument("--data-seed", type=int, default=3456)
    p.add_argument("--eval-images", type=int, default=200)
    p.add_argument("--eval-seed", type=int, default=3457)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--out-dir", default="results/sr")
    p.add_argument("--device", default=None)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.steps = min(args.steps, 20)
        args.num_images = min(args.num_images, 64)
        args.batch_size = min(args.batch_size, 8)
        args.eval_images = 8

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "train_log.jsonl"))

    pool = make_image_pool(args.num_images, seed=args.data_seed, size=64)
    ds = SRDataset(pool)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    model = SRNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    logger.log(event="start", device=device, params=count_params(model),
               steps=args.steps, batch_size=args.batch_size, num_images=args.num_images)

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
    psnr = evaluate(model, args.eval_images, args.eval_seed, device)
    logger.log(event="eval", psnr=round(psnr, 3), eval_images=args.eval_images)
    logger.log(event="done", step=step)


@torch.no_grad()
def evaluate(model: SRNet, n: int, seed: int, device: str) -> float:
    pool = make_image_pool(n, seed=seed, size=64)
    imgs = torch.from_numpy(pool["images"]).float().permute(0, 3, 1, 2) / 127.5 - 1.0
    model.eval()
    mse_sum = 0.0
    count = 0
    for tgt in imgs:
        tgt = tgt.to(device)
        low = F.interpolate(tgt[None], size=32, mode="area")[0]
        inp = F.interpolate(low[None], size=64, mode="bicubic", align_corners=False)[0]
        pred = model(inp[None]).clamp(-1, 1)
        mse_sum += F.mse_loss(pred[0], tgt).item()
        count += 1
    model.train()
    return 10.0 * torch.log10(torch.tensor(4.0 / (mse_sum / max(count, 1)))).item()


if __name__ == "__main__":
    main()
