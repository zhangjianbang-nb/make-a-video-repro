"""Sample text-to-video, compare against per-frame T2I, and compute metrics.

Metrics:
  * text alignment: an independent colour/shape classifier on every generated frame;
  * temporal smoothness: shape-centroid speed / jerk (second difference);
  * appearance stability: flicker of the shape colour and area coefficient of variation.

The baseline is the *same* T2I model sampled independently per frame.  The video
model differs only by the temporal layers trained on unlabelled video.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .classifier import ShapeClassifier, load_classifier
from .config import BG, COLORS, DDIM_STEPS, GUIDANCE_SCALE, IMAGE_SIZE, SHAPES, VIDEO_FRAMES
from .diffusion import Diffusion
from .model import UNet
from .text import captions_for_all_combinations, encode_caption, null_ids, parse_caption
from .utils import Logger, save_strip, set_seed, tensor_to_pil

PREVIEW_CAPTIONS = [
    "a red circle", "a green square", "a blue triangle",
    "a yellow circle", "a purple square", "a cyan triangle",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--t2i-ckpt", default="results/t2i/ckpt_final.pt")
    p.add_argument("--video-ckpt", default="results/video/ckpt_final.pt")
    p.add_argument("--ablations", nargs="*", default=[])
    p.add_argument("--classifier-ckpt", default="results/classifier/ckpt_final.pt")
    p.add_argument("--interp-ckpt", default="results/interp/ckpt_final.pt")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--guidance", type=float, default=GUIDANCE_SCALE)
    p.add_argument("--ddim-steps", type=int, default=DDIM_STEPS)
    p.add_argument("--max-captions", type=int, default=0)
    p.add_argument("--noise-mode", choices=["independent", "warped", "shared"], default="independent")
    p.add_argument("--out-dir", default="results/eval")
    p.add_argument("--device", default=None)
    return p.parse_args()


def load_t2i(path: str, device: str) -> UNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet(temporal=False)
    model.load_state_dict(ckpt["ema"])
    return model.to(device).eval()


def load_video(base_ckpt: str, video_ckpt: str, device: str,
               temporal_conv: bool = True, temporal_attn: bool = True) -> UNet:
    base = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    model = UNet(temporal=True, temporal_conv=temporal_conv, temporal_attn=temporal_attn)
    missing, unexpected = model.load_state_dict(base["ema"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected}"
    vc = torch.load(video_ckpt, map_location="cpu", weights_only=False)
    state = vc.get("ema", vc.get("temporal"))
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


@torch.no_grad()
def warped_noise(frames: int, seed: int, device: str, batch: int = 1):
    """Noise whose content drifts smoothly across frames (motion seeding).

    A 32x32 base noise is reflection-padded by 8 px, rolled by at most 8 px and
    cropped back, so the frames are spatially correlated without wrap-around.
    This is an *engineering addition* for the toy scale: the paper's model learns
    motion from video, while this small model needs a motion seed.  The temporal
    layers still have to keep the sampled video coherent.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(0, 2 * math.pi))
    speed = float(rng.uniform(1.2, 1.7))  # px/frame, total <= 11.9 px
    vx, vy = speed * math.cos(angle), speed * math.sin(angle)
    pad = 12
    base = torch.randn(batch, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    padded = F.pad(base, (pad, pad, pad, pad), mode="reflect")
    outs = []
    for t in range(frames):
        dx, dy = int(round(vx * t)), int(round(vy * t))
        shifted = torch.roll(padded, shifts=(dy, dx), dims=(2, 3))
        outs.append(shifted[:, :, pad:pad + IMAGE_SIZE, pad:pad + IMAGE_SIZE])
    return torch.stack(outs, dim=1), vx, vy


def generate(model: UNet, diffusion: Diffusion, caption: str, seed: int,
             T: int, device: str, video_mode: bool, guidance: float,
             steps: int = DDIM_STEPS, init_noise: torch.Tensor | None = None) -> torch.Tensor:
    set_seed(seed)
    text = encode_caption(caption)[None].to(device)
    null = null_ids(1, device=device)
    if video_mode:
        out = diffusion.sample(model, (1, T, 3, IMAGE_SIZE, IMAGE_SIZE),
                               text, null, guidance=guidance, T=T, steps=steps,
                               init_noise=init_noise)
        return out[0]
    text = text.repeat(T, 1)
    null = null.repeat(T, 1)
    return diffusion.sample(model, (T, 3, IMAGE_SIZE, IMAGE_SIZE),
                            text, null, guidance=guidance, T=None, steps=steps,
                            init_noise=init_noise)


def segment(frame: torch.Tensor) -> dict | None:
    """Locate the coloured shape by distance from the known background colour."""
    x = ((frame.clamp(-1, 1) + 1) * 127.5).cpu().numpy().transpose(1, 2, 0)
    dist = np.linalg.norm(x - np.asarray(BG, dtype=np.float32), axis=-1)
    mask = dist > 40.0
    if mask.sum() < 4:
        return None
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return {
        "cx": float(xs.mean() / w),
        "cy": float(ys.mean() / h),
        "area": float(mask.sum() / (h * w)),
        "color": x[mask].mean(axis=0),
    }


def video_metrics(frames: torch.Tensor, caption: str, classifier: ShapeClassifier,
                  device: str) -> dict:
    segs = [segment(f) for f in frames]
    valid = [(i, s) for i, s in enumerate(segs) if s is not None]

    positions = [[s["cx"], s["cy"]] for _, s in valid]
    speeds, jerks = [], []
    for (i0, s0), (i1, s1) in zip(valid[:-1], valid[1:]):
        dt = i1 - i0
        speeds.append(float(np.hypot(s1["cx"] - s0["cx"], s1["cy"] - s0["cy"]) / dt))
    for (i0, s0), (i1, s1), (i2, s2) in zip(valid[:-2], valid[1:-1], valid[2:]):
        # only meaningful for consecutive frames
        if i1 - i0 == 1 and i2 - i1 == 1:
            ax = s2["cx"] - 2 * s1["cx"] + s0["cx"]
            ay = s2["cy"] - 2 * s1["cy"] + s0["cy"]
            jerks.append(float(ax * ax + ay * ay))

    areas = [s["area"] for _, s in valid]
    colors = np.stack([s["color"] for _, s in valid]) if valid else np.zeros((1, 3))
    flicker = float(np.mean(np.std(colors, axis=0))) if len(valid) > 1 else 0.0
    area_cv = float(np.std(areas) / max(np.mean(areas), 1e-6)) if len(areas) > 1 else 0.0

    color_name, shape_name = parse_caption(caption)
    with torch.no_grad():
        lc, ls = classifier(frames.to(device))
        pc = lc.argmax(1).cpu().numpy()
        ps = ls.argmax(1).cpu().numpy()
    true_c = [c for c, _ in COLORS].index(color_name)
    true_s = SHAPES.index(shape_name)
    frame_correct = (pc == true_c) & (ps == true_s)
    majority_correct = (np.bincount(pc).argmax() == true_c) and (np.bincount(ps).argmax() == true_s)

    return {
        "caption": caption,
        "missing_frames": len(frames) - len(valid),
        "speed": float(np.mean(speeds)) if speeds else 0.0,
        "jerk": float(np.mean(jerks)) if jerks else 0.0,
        "flicker": flicker,
        "area_cv": area_cv,
        "text_acc_frame": float(frame_correct.mean()),
        "text_acc_video": bool(majority_correct),
        "positions": positions,
    }


def aggregate(rows: list[dict]) -> dict:
    def mean(key):
        vals = [r[key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    out = {}
    for key in ["speed", "jerk", "flicker", "area_cv", "text_acc_frame", "missing_frames"]:
        m, s = mean(key)
        out[key] = {"mean": round(m, 5), "std": round(s, 5)}
    out["text_acc_video"] = round(float(np.mean([r["text_acc_video"] for r in rows])), 4)
    return out


def save_gif(frames: torch.Tensor, path: str, scale: int = 8, duration: int = 120) -> None:
    imgs = []
    for f in frames:
        img = tensor_to_pil(f)
        imgs.append(img.resize((img.width * scale, img.height * scale), Image.NEAREST))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=duration, loop=0)


def save_mp4(frames: torch.Tensor, path: str, fps: int = 8, scale: int = 8) -> bool:
    import subprocess
    import tempfile

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(frames):
            img = tensor_to_pil(f)
            img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
            img.save(os.path.join(td, f"f{i:03d}.png"))
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", os.path.join(td, "f%03d.png"), "-vf", "scale=256:256:flags=neighbor",
               "-pix_fmt", "yuv420p", path]
        try:
            subprocess.run(cmd, check=True)
            return True
        except Exception as e:  # pragma: no cover
            print(f"mp4 export failed: {e}")
            return False


def main() -> None:
    args = parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "eval_log.jsonl"))
    classifier = load_classifier(args.classifier_ckpt, device)
    diffusion = Diffusion(device=device)

    t2i = load_t2i(args.t2i_ckpt, device)
    video = load_video(args.t2i_ckpt, args.video_ckpt, device)
    models = {"baseline_per_frame": (t2i, False), "make_a_video_temporal": (video, True)}
    for spec in args.ablations:
        name, path = spec.split("=", 1)
        conv = ("conv" in name) or ("full" in name) or ("both" in name)
        attn = ("attn" in name) or ("full" in name) or ("both" in name)
        models[name] = (load_video(args.t2i_ckpt, path, device, conv, attn), True)

    captions = captions_for_all_combinations()
    if args.max_captions > 0:
        captions = captions[:args.max_captions]
    seeds = [args.seed_base + i for i in range(args.seeds)]
    all_results: dict[str, dict] = {}
    per_video: list[dict] = []

    for name, (model, video_mode) in models.items():
        rows = []
        for cap in captions:
            for seed in seeds:
                if args.noise_mode == "warped":
                    noise, vx, vy = warped_noise(VIDEO_FRAMES, seed, device, batch=1)
                    init = noise if video_mode else noise[0]
                elif args.noise_mode == "shared":
                    set_seed(seed)
                    base = torch.randn(1, 1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
                    init = (base.expand(1, VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE).contiguous()
                            if video_mode else
                            base[0].expand(VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE).contiguous())
                    vx, vy = 0.0, 0.0
                else:
                    init, vx, vy = None, None, None
                frames = generate(model, diffusion, cap, seed, VIDEO_FRAMES,
                                  device, video_mode, args.guidance, args.ddim_steps, init)
                m = video_metrics(frames, cap, classifier, device)
                m.update(model=name, seed=seed, motion_vx=vx, motion_vy=vy)
                rows.append(m)
                per_video.append(m)
                logger.log(event="sample", model=name, caption=cap, seed=seed,
                           text_acc=round(m["text_acc_frame"], 3),
                           jerk=round(m["jerk"], 5), speed=round(m["speed"], 4))
        all_results[name] = aggregate(rows)
        logger.log(event="aggregate", model=name, **{k: v for k, v in all_results[name].items()
                                                     if isinstance(v, dict)})

    # Visual previews: baseline vs video model, plus interpolated frames.
    interp = None
    if os.path.exists(args.interp_ckpt):
        from .sr import InterpNet
        ckpt = torch.load(args.interp_ckpt, map_location="cpu", weights_only=False)
        interp = InterpNet()
        interp.load_state_dict(ckpt["model"])
        interp.to(device).eval()

    for cap in PREVIEW_CAPTIONS:
        safe = cap.replace(" ", "_")
        seed = args.seed_base
        if args.noise_mode == "warped":
            noise, _, _ = warped_noise(VIDEO_FRAMES, seed, device, batch=1)
        elif args.noise_mode == "shared":
            set_seed(seed)
            base = torch.randn(1, 1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
            noise = base.expand(1, VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE).contiguous()
        else:
            noise = None
        base_frames = generate(t2i, diffusion, cap, seed, VIDEO_FRAMES, device, False,
                               args.guidance, args.ddim_steps,
                               noise[0] if noise is not None else None)
        vid_frames = generate(video, diffusion, cap, seed, VIDEO_FRAMES, device, True,
                              args.guidance, args.ddim_steps, noise)
        save_strip(base_frames, os.path.join(args.out_dir, "strips", f"{safe}_baseline.png"))
        save_strip(vid_frames, os.path.join(args.out_dir, "strips", f"{safe}_video.png"))
        save_gif(vid_frames, os.path.join(args.out_dir, "gifs", f"{safe}_video.gif"))
        save_mp4(vid_frames, os.path.join(args.out_dir, "mp4", f"{safe}_video.mp4"))
        if interp is not None:
            with torch.no_grad():
                mids = []
                for i in range(len(vid_frames) - 1):
                    mid = interp(torch.cat([vid_frames[i], vid_frames[i + 1]], dim=0)[None].to(device))
                    mids.append(mid[0].clamp(-1, 1))
                interp_frames = torch.stack([x for pair in zip(vid_frames[:-1], mids) for x in pair]
                                            + [vid_frames[-1]])
            save_strip(interp_frames, os.path.join(args.out_dir, "strips", f"{safe}_interp.png"))
            save_gif(interp_frames, os.path.join(args.out_dir, "gifs", f"{safe}_interp.gif"), duration=80)
            save_mp4(interp_frames, os.path.join(args.out_dir, "mp4", f"{safe}_interp.mp4"), fps=15)

    summary = {"models": all_results, "num_captions": len(captions), "seeds": seeds,
               "guidance": args.guidance, "noise_mode": args.noise_mode}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out_dir, "per_video.jsonl"), "w") as f:
        for row in per_video:
            f.write(json.dumps(row) + "\n")

    # Markdown table for the README.
    lines = ["| model | text acc (frame) | text acc (video) | speed | jerk | flicker | area CV |",
             "|---|---|---|---|---|---|---|"]
    for name, agg in all_results.items():
        lines.append(
            f"| {name} | {agg['text_acc_frame']['mean']:.3f} | {agg['text_acc_video']:.3f} | "
            f"{agg['speed']['mean']:.4f} | {agg['jerk']['mean']:.5f} | "
            f"{agg['flicker']['mean']:.2f} | {agg['area_cv']['mean']:.3f} |"
        )
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
