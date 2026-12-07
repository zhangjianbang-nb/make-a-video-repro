#!/bin/bash
# Full Mac (MPS) reproduction pipeline.  Reuses the existing ComfyUI venv;
# no packages are installed.  Override PY to point at another interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/Users/whu/ComfyUI/venv/bin/python}

echo "== 1/7 classifier (evaluation judge)"
$PY -m mav.classifier

echo "== 2/7 base text-to-image diffusion"
$PY -m mav.train_t2i --steps 6000 --sample-every 2000 --ckpt-every 2000

echo "== 3/7 temporal adaptation on unlabelled video"
$PY -m mav.train_video --base-ckpt results/t2i/ckpt_final.pt \
    --steps 2000 --sample-every 500 --ckpt-every 500

echo "== 4/7 ablation: pseudo-3D conv only"
$PY -m mav.train_video --base-ckpt results/t2i/ckpt_final.pt \
    --steps 1000 --no-temporal-attn --out-dir results/video_conv_only \
    --sample-every 100000 --ckpt-every 100000

echo "== 5/7 ablation: temporal attention only"
$PY -m mav.train_video --base-ckpt results/t2i/ckpt_final.pt \
    --steps 1000 --no-temporal-conv --out-dir results/video_attn_only \
    --sample-every 100000 --ckpt-every 100000

echo "== 6/7 temporal super-resolution (frame interpolation)"
$PY -m mav.train_interp

echo "== 7/7 spatial super-resolution (32 -> 64)"
$PY -m mav.train_sr

echo "== evaluation"
$PY -m mav.eval \
    --ablations video_conv_only=results/video_conv_only/ckpt_final.pt \
                video_attn_only=results/video_attn_only/ckpt_final.pt
