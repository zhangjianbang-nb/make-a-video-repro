"""Temporal adaptation: inflate the T2I UNet and train *only* temporal layers.

Training data is unlabelled video: `VideoPoolDataset` returns frames only, and
the model is conditioned on the null token throughout.  No text-video pairs are
used.  Spatial (including text) weights stay frozen.
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import GUIDANCE_SCALE, NUM_TIMESTEPS, VIDEO_FRAMES
from .data import VideoPoolDataset, make_video_pool
from .diffusion import Diffusion
from .model import UNet
from .temporal import freeze_spatial, temporal_parameters
from .text import captions_for_all_combinations, encode_caption, null_ids
from .utils import EMA, Logger, count_params, count_trainable, save_strip, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-videos", type=int, default=8000)
    p.add_argument("--data-seed", type=int, default=5678)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--sample-every", type=int, default=500)
    p.add_argument("--out-dir", default="results/video")
    p.add_argument("--device", default=None)
    p.add_argument("--no-temporal-conv", action="store_true")
    p.add_argument("--no-temporal-attn", action="store_true")
    p.add_argument("--shared-noise", action="store_true",
                   help="share the diffusion noise across frames; forces temporal layers "
                        "to explain inter-frame differences (toy-scale motion seeding)")
    p.add_argument("--motion-loss", type=float, default=0.0,
                   help="weight of a self-supervised motion-consistency loss on the "
                        "predicted clean video (unlabelled video only)")
    p.add_argument("--init-video", default=None,
                   help="initialise temporal weights from a previous video checkpoint")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def load_base(model: UNet, path: str) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("ema", ckpt.get("model"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_unexpected = [k for k in unexpected]
    bad_missing = [k for k in missing if "temporal" not in k]
    assert not bad_unexpected, f"unexpected non-temporal keys: {bad_unexpected}"
    assert not bad_missing, f"missing non-temporal keys: {bad_missing}"
    print(f"loaded base checkpoint step={ckpt.get('step')} "
          f"(missing temporal keys={len(missing)}, unexpected={len(unexpected)})")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.steps = min(args.steps, 20)
        args.num_videos = min(args.num_videos, 64)
        args.batch_size = min(args.batch_size, 2)
        args.ckpt_every = 10**9
        args.sample_every = 10**9

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "train_log.jsonl"))

    pool = make_video_pool(args.num_videos, seed=args.data_seed, frames=VIDEO_FRAMES)
    ds = VideoPoolDataset(pool)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    model = UNet(temporal=True, temporal_conv=not args.no_temporal_conv,
                 temporal_attn=not args.no_temporal_attn).to(device)
    load_base(model, args.base_ckpt)
    if args.init_video:
        vc = torch.load(args.init_video, map_location="cpu", weights_only=False)
        state = vc.get("ema", vc.get("temporal"))
        model.load_state_dict(state, strict=False)
        print(f"initialised temporal weights from {args.init_video} step={vc.get('step')}")
    trainable, frozen = freeze_spatial(model)
    ema = EMA({k: v for k, v in model.state_dict().items() if "temporal" in k},
              decay=args.ema_decay)
    params = temporal_parameters(model)
    assert len(params) > 0
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    diffusion = Diffusion(device=device)

    logger.log(event="start", device=device, params_total=count_params(model),
               params_trainable=trainable, params_frozen=frozen,
               temporal_conv=not args.no_temporal_conv,
               temporal_attn=not args.no_temporal_attn,
               shared_noise=args.shared_noise, motion_loss=args.motion_loss,
               init_video=args.init_video,
               video_training_uses_text=False, steps=args.steps,
               batch_size=args.batch_size, num_videos=args.num_videos)

    data_iter = iter(dl)
    step = 0
    running = 0.0
    running_motion = 0.0
    while step < args.steps:
        try:
            frames = next(data_iter)
        except StopIteration:
            data_iter = iter(dl)
            frames = next(data_iter)
        frames = frames.to(device)
        B, T = frames.shape[:2]
        t = torch.randint(0, NUM_TIMESTEPS, (B,), device=device)
        text = null_ids(B, device=device)  # no captions anywhere in this loop
        if args.shared_noise:
            noise = torch.randn(B, 1, *frames.shape[2:], device=device).expand(B, T, *frames.shape[2:])
        else:
            noise = None

        if args.motion_loss > 0:
            if noise is None:
                noise = torch.randn_like(frames)
            xt = diffusion.q_sample(frames, t, noise)
            pred = model(xt, t, text, T=T)
            loss = F.mse_loss(pred, noise)
            ac = diffusion.alphas_cumprod[t].view(B, 1, 1, 1, 1)
            x0_pred = (xt - torch.sqrt(1.0 - ac) * pred) / torch.sqrt(ac)
            # only trust the predicted clean video where the signal dominates;
            # matching its frame differences to the real video teaches the
            # temporal layers to carry motion across frames.
            w = (ac > 0.5).float()
            dp = x0_pred[:, 1:] - x0_pred[:, :-1]
            dt = frames[:, 1:] - frames[:, :-1]
            motion = (w * (dp - dt).square().mean(dim=(1, 2, 3, 4))).mean()
            loss = loss + args.motion_loss * motion
        else:
            loss = diffusion.training_loss(model, frames, t, text, T=T, noise=noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)

        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        ema.update({k: v for k, v in model.state_dict().items() if "temporal" in k})

        step += 1
        running += loss.item()
        if args.motion_loss > 0:
            running_motion += motion.item()
        if step % args.log_every == 0:
            entry = dict(event="train", step=step, loss=round(running / args.log_every, 4), lr=lr)
            if args.motion_loss > 0:
                entry["motion"] = round(running_motion / args.log_every, 5)
                running_motion = 0.0
            logger.log(**entry)
            running = 0.0

        if step % args.ckpt_every == 0:
            _save(model, ema, args, step, os.path.join(args.out_dir, f"ckpt_{step:05d}.pt"))
        if step % args.sample_every == 0:
            _sample_preview(model, ema, diffusion, device, args.out_dir, step)

    _save(model, ema, args, step, os.path.join(args.out_dir, "ckpt_final.pt"))
    _sample_preview(model, ema, diffusion, device, args.out_dir, step)
    logger.log(event="done", step=step)


def _save(model: UNet, ema: EMA, args: argparse.Namespace, step: int, path: str) -> None:
    torch.save({
        "temporal": {k: v for k, v in model.state_dict().items() if "temporal" in k},
        "ema": ema.shadow,
        "base_ckpt": args.base_ckpt,
        "step": step,
        "config": vars(args),
    }, path)


@torch.no_grad()
def _sample_preview(model: UNet, ema: EMA, diffusion: Diffusion, device: str,
                    out_dir: str, step: int) -> None:
    raw_temporal = {k: v.detach().clone() for k, v in model.state_dict().items() if "temporal" in k}
    model.eval()
    model.load_state_dict(ema.shadow, strict=False)
    captions = ["a red circle", "a blue triangle"]
    text = torch.stack([encode_caption(c) for c in captions]).to(device)
    null = null_ids(len(captions), device=device)
    video = diffusion.sample(model, (len(captions), VIDEO_FRAMES, 3, 32, 32),
                             text, null, guidance=GUIDANCE_SCALE, T=VIDEO_FRAMES)
    for i, cap in enumerate(captions):
        save_strip(video[i], os.path.join(out_dir, f"preview_step{step:05d}_{i}.png"))
    # restore the raw (non-EMA) temporal weights so training continues normally
    model.load_state_dict(raw_temporal, strict=False)
    model.train()


if __name__ == "__main__":
    main()
