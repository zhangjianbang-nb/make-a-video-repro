"""Train the base text-to-image diffusion model on captioned synthetic images."""

from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader

from .config import CFG_DROPOUT, GUIDANCE_SCALE, IMAGE_SIZE, NUM_TIMESTEPS
from .data import ImagePoolDataset, make_image_pool
from .diffusion import Diffusion
from .model import UNet
from .text import NULL_ID, captions_for_all_combinations, encode_caption, null_ids
from .utils import EMA, Logger, count_params, save_grid, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num-images", type=int, default=30000)
    p.add_argument("--data-seed", type=int, default=1234)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--cfg-dropout", type=float, default=CFG_DROPOUT)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--sample-every", type=int, default=1000)
    p.add_argument("--out-dir", default="results/t2i")
    p.add_argument("--device", default=None)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.steps = min(args.steps, 30)
        args.num_images = min(args.num_images, 512)
        args.batch_size = min(args.batch_size, 16)
        args.ckpt_every = 10**9
        args.sample_every = 10**9

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "train_log.jsonl"))

    pool = make_image_pool(args.num_images, seed=args.data_seed)
    ds = ImagePoolDataset(pool)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    model = UNet(temporal=False).to(device)
    diffusion = Diffusion(device=device)
    ema = EMA(model.state_dict(), decay=args.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    logger.log(event="start", device=device, params=count_params(model),
               steps=args.steps, batch_size=args.batch_size, num_images=args.num_images)

    data_iter = iter(dl)
    step = 0
    running = 0.0
    while step < args.steps:
        try:
            x, text = next(data_iter)
        except StopIteration:
            data_iter = iter(dl)
            x, text = next(data_iter)
        x = x.to(device)
        text = text.to(device)
        drop = torch.rand(x.shape[0], device=device) < args.cfg_dropout
        text = torch.where(drop[:, None], torch.full_like(text, NULL_ID), text)
        t = torch.randint(0, NUM_TIMESTEPS, (x.shape[0],), device=device)

        loss = diffusion.training_loss(model, x, t, text)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        ema.update(model.state_dict())

        step += 1
        running += loss.item()
        if step % args.log_every == 0:
            logger.log(event="train", step=step, loss=round(running / args.log_every, 4), lr=lr)
            running = 0.0

        if step % args.ckpt_every == 0:
            torch.save({"model": model.state_dict(), "ema": ema.shadow, "step": step,
                        "config": vars(args)}, os.path.join(args.out_dir, f"ckpt_{step:05d}.pt"))

        if step % args.sample_every == 0:
            _sample_preview(model, ema, diffusion, device, args.out_dir, step)

    torch.save({"model": model.state_dict(), "ema": ema.shadow, "step": step,
                "config": vars(args)}, os.path.join(args.out_dir, "ckpt_final.pt"))
    _sample_preview(model, ema, diffusion, device, args.out_dir, step)
    logger.log(event="done", step=step)


@torch.no_grad()
def _sample_preview(model: UNet, ema: EMA, diffusion: Diffusion, device: str,
                    out_dir: str, step: int) -> None:
    model.eval()
    ema_model = UNet(temporal=False).to(device)
    ema_model.load_state_dict(ema.shadow)
    ema_model.eval()
    captions = ["a red circle", "a green square", "a blue triangle", "a yellow circle",
                "a purple square", "a cyan triangle", "a blue circle", "a red square"]
    text = torch.stack([encode_caption(c) for c in captions]).to(device)
    null = null_ids(len(captions), device=device)
    imgs = diffusion.sample(ema_model, (len(captions), 3, IMAGE_SIZE, IMAGE_SIZE),
                            text, null, guidance=GUIDANCE_SCALE)
    save_grid(imgs, os.path.join(out_dir, f"samples_step{step:05d}.png"), nrow=4)
    model.train()


if __name__ == "__main__":
    main()
