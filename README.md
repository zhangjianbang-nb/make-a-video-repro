# Make-A-Video: a minimal, runnable reproduction

Reproduction of **Make-A-Video: Text-to-Video Generation without Text-Video Data**
(arXiv:2209.14792) at toy scale, running on a single Apple M6 (24 GB) with PyTorch MPS.

The paper's central claim is that a text-to-video model can be obtained **without any
text-video pairs**: train a text-to-image model on captioned images, then add temporal
layers and train *only those* on unlabelled video. This repo reproduces exactly that
mechanism end-to-end, with honest scale disclosure.

![teaser](results/eval_final_headline/strips/a_red_circle_video.png)

## What is reproduced

| Paper component | This repo | Status |
|---|---|---|
| Base text-to-image model (DALL-E 2 style prior + decoder) | Small pixel-space DDPM UNet (5.35 M params) with text cross-attention, CFG | reproduced in miniature (prior network omitted; text tokens condition the UNet directly) |
| Temporal layers: pseudo-3D convolution + temporal attention | Depthwise `Conv3d(k=(3,1,1))` after every 2D conv, temporal attention after every spatial/text attention | reproduced |
| Temporal layers trained on **unlabelled video**, spatial layers frozen | `VideoPoolDataset` returns frames only; training uses the null token; all non-temporal weights frozen | reproduced (the core claim) |
| Temporal super-resolution (frame interpolation) | `InterpNet`: two frames -> in-between frame | reproduced at 32x32, interpolation only |
| Spatial super-resolution | `SRNet`: residual 32 -> 64 conv net | reproduced in miniature |
| Classifier-free guidance | 10% null-text dropout during T2I training; guidance at sampling | reproduced |

## Scale disclosure (not paper-scale)

| | Paper | This reproduction |
|---|---|---|
| Base model params | ~10 B (prior + decoder + SR stack) | 5.35 M |
| Resolution | 1024x256 video | 32x32 |
| Frames | 24 fps, seconds-long | 8 frames (16 after interpolation) |
| Training data | billions of image/video pairs | procedurally generated shapes (30 k images, 8 k videos) |
| Compute | thousands of GPUs | one Apple M6, ~40 min total |
| Text encoder | CLIP | tiny learned transformer over a 12-word vocabulary |

Consequently the numbers below are **not comparable to the paper**; they test whether
the *mechanism* works, not whether the paper's visual quality is reproduced.

## The "without text-video data" condition, concretely

* `mav/data.py::VideoPoolDataset.__getitem__` returns **only a frame tensor** - no
  caption, colour, shape, or any other label.
* `mav/train_video.py` conditions every video-training step on `null_ids` (the
  `<null>` token). The string "caption" never enters the loop.
* `mav/temporal.py::freeze_spatial` freezes all non-temporal parameters. The
  optimizer only receives `temporal_parameters(model)`.
* `tests/test_all.py` asserts that the video dataset returns a bare tensor and that
  spatial weights are bit-identical after a temporal training step.

Text supervision therefore comes exclusively from the image stage. Temporal
knowledge comes exclusively from unlabelled video.

## Results (Mac M6, MPS)

All numbers below: 18 captions, seed 1000, 50 DDIM steps, guidance 3.0. The
headline model is **1000 steps of temporal adaptation** (`results/video/ckpt_01000.pt`).
Motion is seeded with smoothly drifting noise (see "Sampling protocol" below).

| model | text acc (frame) | text acc (video) | speed | jerk (mean) | jerk (median) | flicker | area CV |
|---|---|---|---|---|---|---|---|
| baseline, per-frame T2I | 0.993 | 1.000 | 0.0441 | 0.00661 | 0.00137 | 3.21 | 0.037 |
| **temporal, 1k steps (headline)** | **1.000** | **1.000** | 0.0361 | 0.00103 | **0.00091** | 3.07 | 0.037 |
| temporal, 6k steps | 0.868 | 0.889 | 0.0334 | **0.00050** | **0.00050** | 2.82 | 0.039 |
| pseudo-3D conv only, 1k | 0.993 | 1.000 | 0.0483 | 0.01171 | 0.00101 | 3.16 | 0.035 |
| temporal attention only, 1k | 1.000 | 1.000 | 0.0364 | 0.00134 | 0.00114 | 3.04 | 0.038 |

Reading the table honestly:

* The baseline mean jerk is inflated by one caption (`a yellow square`, jerk 0.093)
  where the per-frame model flickered to the wrong shape for a frame. Excluding it,
  baseline mean jerk is 0.00150. The headline temporal model is still smoother
  (median 0.00091 vs 0.00137, ~35% lower) and fixes that failure (text acc 1.000).
* Longer temporal training (6k) gives the strongest smoothing (median 0.00050,
  ~64% below baseline) but **degrades text alignment**: `a yellow circle` and
  `a yellow square` are generated as yellow triangles, so frame text accuracy
  drops to 0.868. This is a toy-scale trade-off, not a paper claim.
* Pseudo-3D convolution alone is unstable: it is smooth on most captions but has
  a 0.098 jerk outlier. Temporal attention alone is stable and modestly smoother.
  The combination is the best trade-off.
* Text accuracy of the headline model is perfect on all 18 captions.

### Independent-noise sampling (the paper's default) does not work at this scale

With independent noise per frame, both models jump:

| model | text acc (frame) | text acc (video) | speed | jerk | flicker | area CV |
|---|---|---|---|---|---|---|
| baseline, per-frame T2I | 0.854 | 0.833 | 0.3055 | 0.31552 | 17.88 | 0.371 |
| temporal, 1k steps | 0.896 | 1.000 | 0.2967 | 0.29638 | 17.79 | 0.375 |

(6 captions, seed 1000.) The temporal layers learn local appearance consistency
(they denoise real video almost perfectly, jerk ~0.001 at t=50-700), but they do
not coordinate the independent noise modes into a single trajectory. This is the
main gap between this toy reproduction and the paper: at paper scale the temporal
prior is strong enough to generate motion from independent noise; at 5.9 M params
and 32x32 it is not.

### Sampling protocol (engineering addition, disclosed)

The headline numbers and visuals use `--noise-mode warped`: a 32x32 base noise is
reflection-padded by 12 px, rolled by 1.2-1.7 px/frame along a random direction,
and cropped back. This gives the sampler a smooth motion seed. It is **not** part
of the paper; it is a toy-scale workaround for the mode-coordination failure above.
The temporal layers still have to keep the video coherent, which is what the
baseline-vs-temporal comparison measures under identical seeds.

Two other attempts failed and are documented for honesty:

* **Shared noise across frames** (forces temporal layers to explain inter-frame
  differences): after 4000 steps the model generates essentially static videos
  (speed ~0, jerk ~0), because the training target itself is shared noise.
* **Motion-consistency auxiliary loss** on the predicted clean video (self-supervised,
  unlabelled video only): it reduced independent-noise jerk from 0.281 to 0.167 but
  did not produce coherent trajectories and worsened flicker. Not used for the
  headline result.
* **SDEdit-style joint refinement** of jumpy baseline frames at t=100-300 preserved
  the jumps (the temporal model faithfully denoises whatever trajectory it is given).

Metrics:

* **text acc (frame / video)**: an independent colour/shape classifier (100% on
  held-out synthetic images) judges every generated frame; video-level is majority vote.
* **speed / jerk**: centroid displacement and second difference of the tracked shape.
  A perfect constant-velocity video has jerk ~0; independent per-frame samples jump
  randomly and have large jerk.
* **flicker / area CV**: temporal stability of the shape's colour and area.

### Ablation: which temporal component matters?

At equal 1000-step training, temporal attention is the useful component (median
jerk 0.00114 vs baseline 0.00137, stable), while pseudo-3D convolution alone is
unstable (0.098 jerk outlier). The full model (conv + attention) is best
(0.00091 median). This is consistent with the paper's design: convolution gives
local temporal filtering, attention gives long-range frame consistency; at toy
scale the attention term carries most of the benefit.

Temporal super-resolution (frame interpolation) PSNR on 200 held-out real videos:
**35.66 dB** (`InterpNet`, 1500 steps, L1; even frame pairs -> odd frame).

Spatial super-resolution PSNR on 200 held-out images:
**50.65 dB** (`SRNet`, 1200 steps, L1; bicubic 32 -> 64 input, 64 target).

## Visuals

* `results/eval_final_headline/strips/*_baseline.png` - per-frame T2I samples
  (temporal layers off), same warped-noise seed
* `results/eval_final_headline/strips/*_video.png` - the same T2I model with
  1000-step temporal layers
* `results/eval_final_headline/strips/*_interp.png` - 8 -> 15 frames after
  temporal SR (frame interpolation)
* `results/eval_final_headline/gifs/` and `mp4/` - animations
* `results/eval_final_warped/` - full 18-caption metrics, including ablations
* `results/eval_final_independent/` - independent-noise failure case
* `results/video_motion/`, `results/video_shared/`, `results/diag_refine/` -
  negative experiments documented above

## Reproduce

Nothing is installed by this project; it reuses an existing PyTorch venv.

Model checkpoints (`*.pt`, about 50 MB in total) are **not committed**: they are
large binary artifacts and are fully regenerable with the commands below. The
evaluation strips, GIFs, MP4s and metrics produced from them *are* committed.

```bash
# all stages (about 40 minutes on an M6)
PY=/path/to/python bash scripts/run_mac.sh

# or stage by stage
python -m mav.classifier
python -m mav.train_t2i --steps 6000
# headline temporal model (1000 steps); use --steps 6000 for the longer run
python -m mav.train_video --base-ckpt results/t2i/ckpt_final.pt --steps 1000
python -m mav.train_interp
python -m mav.train_sr
# headline metrics: smoothly drifting noise seed
python -m mav.eval --video-ckpt results/video/ckpt_01000.pt --noise-mode warped
# the paper's independent-noise protocol (documents the failure case)
python -m mav.eval --video-ckpt results/video/ckpt_01000.pt --noise-mode independent
```

## Tests

```bash
python -m tests.test_all
# 11/11 tests passed
```

The suite checks data shapes and constant-velocity trajectories, text encoding,
image/video UNet forwards, **zero-init temporal identity** (the inflated model must
equal the per-frame image model before training), spatial-weight freezing, DDIM
determinism, SR identity at init, the unlabelled-video dataset contract, and the
temporal metrics on perfect vs random trajectories.

## Layout

```
mav/config.py          constants and scale knobs
mav/data.py            procedural captioned images + unlabelled videos
mav/model.py           text encoder + DDPM UNet with optional temporal layers
mav/temporal.py        pseudo-3D conv, temporal attention, freezing helpers
mav/diffusion.py       cosine schedule, training loss, DDIM + CFG
mav/train_t2i.py       stage 1: text-to-image
mav/train_video.py     stage 2: temporal adaptation on unlabelled video
mav/sr.py              InterpNet (temporal SR) + SRNet (spatial SR)
mav/train_interp.py    stage 3: frame interpolation
mav/train_sr.py        stage 4: spatial super-resolution
mav/classifier.py      independent colour/shape judge for evaluation
mav/eval.py            sampling, metrics, strips/GIFs/MP4s
tests/test_all.py      plain-assert test suite
scripts/run_mac.sh     full pipeline
```

## Limitations / honest notes

* Toy scale: 32x32, 8 frames, synthetic shapes. This is a mechanism reproduction.
* Pixel-space diffusion instead of a latent decoder; no DALL-E 2 prior network.
* Temporal SR is frame interpolation only (no joint interpolation + 256x256 SR).
* No FVD: computing it would require an I3D network and a real video benchmark.
  The reported metrics are task-specific and only meaningful relative to the
  per-frame baseline trained on the *same* data.
* The base T2I model is trained from scratch on 18 caption combinations; it is not
  a pretrained web-scale model.
* **Main gap:** the temporal layers do not coordinate independent per-frame noise
  into a single trajectory. They denoise real video almost perfectly (they have
  learned spatiotemporal structure) but do not spontaneously choose a motion.
  The headline demo therefore uses a smoothly drifting noise seed, which is an
  engineering addition, not the paper's method.
* **Text drift:** longer temporal training (6k steps) improves smoothness but can
  turn yellow circles/squares into triangles. The headline model stops at 1k
  steps to preserve text alignment. The paper freezes spatial layers too; at
  paper scale the temporal residual is presumably small enough not to overwhelm
  text conditioning, while at toy scale it is not.
* All results are from the Mac M6 (MPS). No 4090 or other GPU was used; the
  4090 stage is pending the user's explicit authorization.
