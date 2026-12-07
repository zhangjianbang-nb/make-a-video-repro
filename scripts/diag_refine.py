"""Diagnostic: can a joint temporal refinement pass smooth an independent-noise
per-frame baseline?  The baseline frames are correct but their positions jump;
we noise them to level t and denoise all frames jointly with the video model.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mav.classifier import load_classifier
from mav.config import IMAGE_SIZE, VIDEO_FRAMES
from mav.diffusion import Diffusion
from mav.eval import generate, load_t2i, load_video, save_gif, save_strip, video_metrics
from mav.utils import set_seed


@torch.no_grad()
def refine(video_model, diffusion, frames, caption, seed, device, t_level, steps=25):
    set_seed(seed)
    noise = torch.randn(1, VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    t = torch.tensor([t_level], device=device)
    xt = diffusion.q_sample(frames[None].to(device), t, noise)
    from mav.text import encode_caption, null_ids
    text = encode_caption(caption)[None].to(device)
    null = null_ids(1, device=device)
    out = diffusion.sample(video_model, (1, VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE),
                           text, null, guidance=3.0, T=VIDEO_FRAMES, steps=steps,
                           init_noise=xt, start_t=t_level)
    return out[0]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    classifier = load_classifier("results/classifier/ckpt_final.pt", device)
    diffusion = Diffusion(device=device)
    t2i = load_t2i("results/t2i/ckpt_final.pt", device)
    video = load_video("results/t2i/ckpt_final.pt", "results/video/ckpt_final.pt", device)

    out_dir = "results/diag_refine"
    os.makedirs(os.path.join(out_dir, "strips"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "gifs"), exist_ok=True)

    for cap in ["a red circle", "a blue triangle"]:
        safe = cap.replace(" ", "_")
        seed = 1000
        base = generate(t2i, diffusion, cap, seed, VIDEO_FRAMES, device, False, 3.0)
        mb = video_metrics(base, cap, classifier, device)
        print(f"{cap} baseline speed={mb['speed']:.4f} jerk={mb['jerk']:.5f} "
              f"acc={mb['text_acc_frame']:.2f} pos={[(round(p[0],2),round(p[1],2)) for p in mb['positions']]}")
        save_strip(base, os.path.join(out_dir, "strips", f"{safe}_baseline.png"))
        for t_level in [100, 200, 300]:
            ref = refine(video, diffusion, base, cap, seed, device, t_level)
            m = video_metrics(ref, cap, classifier, device)
            print(f"  refine t={t_level}: speed={m['speed']:.4f} jerk={m['jerk']:.5f} "
                  f"acc={m['text_acc_frame']:.2f} flicker={m['flicker']:.2f} "
                  f"pos={[(round(p[0],2),round(p[1],2)) for p in m['positions']]}")
            save_strip(ref, os.path.join(out_dir, "strips", f"{safe}_refine{t_level}.png"))
            save_gif(ref, os.path.join(out_dir, "gifs", f"{safe}_refine{t_level}.gif"))


if __name__ == "__main__":
    main()
