"""Plain-assert test suite (no pytest in the available venv).

Run with:  python -m tests.test_all
"""

from __future__ import annotations

import traceback

import numpy as np
import torch

from mav.config import IMAGE_SIZE, VIDEO_FRAMES
from mav.data import ImagePoolDataset, VideoPoolDataset, make_image_pool, make_video_pool, render_frame
from mav.diffusion import Diffusion
from mav.eval import segment
from mav.model import UNet
from mav.sr import InterpNet, SRNet
from mav.temporal import freeze_spatial, temporal_parameters
from mav.text import NULL_ID, VOCAB_SIZE, encode_caption, null_ids, parse_caption
from mav.utils import count_params, set_seed


def test_data_shapes():
    pool = make_image_pool(32, seed=1)
    assert pool["images"].shape == (32, IMAGE_SIZE, IMAGE_SIZE, 3)
    assert pool["images"].dtype == np.uint8
    assert len(pool["captions"]) == 32
    assert all(c.startswith("a ") for c in pool["captions"])

    vpool = make_video_pool(8, seed=2)
    assert vpool["videos"].shape == (8, VIDEO_FRAMES, IMAGE_SIZE, IMAGE_SIZE, 3)
    # constant-velocity trajectory: consecutive centroid displacements are equal
    for i in range(8):
        frames = torch.from_numpy(vpool["videos"][i]).float().permute(0, 3, 1, 2) / 127.5 - 1
        segs = [segment(f) for f in frames]
        assert all(s is not None for s in segs)
        pts = np.array([[s["cx"], s["cy"]] for s in segs])
        d = np.diff(pts, axis=0)
        assert np.all(np.linalg.norm(d - d.mean(0), axis=1) < 0.05), "trajectory not constant velocity"


def test_text():
    ids = encode_caption("a red circle")
    assert ids.shape == (6,)
    assert ids[0].item() == 2 and ids[1].item() == 3 and ids[2].item() == 9
    assert ids[3].item() == 0
    n = null_ids(3)
    assert n.shape == (3, 6) and torch.all(n == NULL_ID)
    assert parse_caption("a blue triangle") == ("blue", "triangle")
    assert VOCAB_SIZE == 12


def test_unet_image_forward():
    set_seed(0)
    m = UNet(temporal=False)
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    t = torch.tensor([10, 500])
    ids = torch.tensor([[2, 3, 9, 0, 0, 0], [2, 4, 10, 0, 0, 0]])
    y = m(x, t, ids)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert count_params(m) > 1_000_000


def test_unet_video_forward():
    set_seed(0)
    m = UNet(temporal=True)
    x = torch.randn(2, VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)
    t = torch.tensor([10, 500])
    ids = torch.tensor([[2, 3, 9, 0, 0, 0], [2, 4, 10, 0, 0, 0]])
    y = m(x, t, ids, T=VIDEO_FRAMES)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_temporal_identity_at_init():
    """The inflated model must equal the per-frame image model before training."""
    set_seed(0)
    img = UNet(temporal=False)
    vid = UNet(temporal=True)
    missing, unexpected = vid.load_state_dict(img.state_dict(), strict=False)
    assert not unexpected
    assert all("temporal" in k for k in missing)

    x = torch.randn(2, VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)
    t = torch.tensor([10, 500])
    ids = torch.tensor([[2, 3, 9, 0, 0, 0], [2, 4, 10, 0, 0, 0]])
    with torch.no_grad():
        yv = vid(x, t, ids, T=VIDEO_FRAMES)
        flat = x.reshape(2 * VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)
        yf = img(flat, t.repeat_interleave(VIDEO_FRAMES), ids.repeat_interleave(VIDEO_FRAMES, 0))
    assert torch.allclose(yv.reshape_as(yf), yf, atol=1e-4), "temporal layers are not zero-init identity"


def test_freeze_spatial_and_train_temporal():
    set_seed(0)
    m = UNet(temporal=True)
    trainable, frozen = freeze_spatial(m)
    assert trainable > 0 and frozen > trainable
    spatial_before = {n: p.detach().clone() for n, p in m.named_parameters() if "temporal" not in n}
    temporal_before = {n: p.detach().clone() for n, p in m.named_parameters() if "temporal" in n}

    opt = torch.optim.AdamW(temporal_parameters(m), lr=1e-3)
    x = torch.randn(2, VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)
    t = torch.tensor([10, 500])
    ids = torch.tensor([[1] * 6, [1] * 6])
    loss = m(x, t, ids, T=VIDEO_FRAMES).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    changed = 0
    for n, p in m.named_parameters():
        if "temporal" in n:
            if not torch.equal(p, temporal_before[n]):
                changed += 1
        else:
            assert torch.equal(p, spatial_before[n]), f"spatial param {n} changed"
    assert changed > 0, "no temporal parameter was updated"


def test_diffusion_sampler():
    set_seed(0)
    m = UNet(temporal=False)
    diff = Diffusion()
    ids = torch.tensor([[2, 3, 9, 0, 0, 0]])
    null = null_ids(1)
    out = diff.sample(m, (1, 3, IMAGE_SIZE, IMAGE_SIZE), ids, null, steps=4, guidance=2.0)
    assert out.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert torch.isfinite(out).all()
    assert out.min() >= -1.0 and out.max() <= 1.0

    # determinism with the same global seed
    set_seed(123)
    a = diff.sample(m, (1, 3, IMAGE_SIZE, IMAGE_SIZE), ids, null, steps=4, guidance=2.0)
    set_seed(123)
    b = diff.sample(m, (1, 3, IMAGE_SIZE, IMAGE_SIZE), ids, null, steps=4, guidance=2.0)
    assert torch.allclose(a, b)


def test_sr_models():
    interp = InterpNet()
    x = torch.randn(2, 6, IMAGE_SIZE, IMAGE_SIZE)
    y = interp(x)
    assert y.shape == (2, 3, IMAGE_SIZE, IMAGE_SIZE)

    sr = SRNet()
    z = torch.randn(2, 3, 64, 64)
    out = sr(z)
    assert out.shape == z.shape
    assert torch.allclose(out, z, atol=1e-6), "SR net must be identity at init"


def test_unlabelled_video_dataset():
    pool = make_video_pool(4, seed=3)
    ds = VideoPoolDataset(pool)
    item = ds[0]
    assert isinstance(item, torch.Tensor) and item.shape == (VIDEO_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)
    # No caption / label is returned: the temporal training loop cannot see text.
    assert not isinstance(item, tuple)


def test_metrics_perfect_vs_random():
    # perfect constant-velocity video
    pool = make_video_pool(1, seed=4)
    frames = torch.from_numpy(pool["videos"][0]).float().permute(0, 3, 1, 2) / 127.5 - 1
    segs = [segment(f) for f in frames]
    pts = np.array([[s["cx"], s["cy"]] for s in segs])
    jerk = np.mean(np.sum(np.diff(pts, n=2, axis=0) ** 2, axis=1))
    assert jerk < 1e-3, f"perfect trajectory jerk too high: {jerk}"

    # random per-frame positions (the baseline failure mode)
    rng = np.random.default_rng(0)
    rand_frames = []
    for _ in range(VIDEO_FRAMES):
        f = render_frame(0, 0, float(rng.uniform(7, 25)), float(rng.uniform(7, 25)))
        rand_frames.append(torch.from_numpy(f).float().permute(2, 0, 1) / 127.5 - 1)
    segs = [segment(f) for f in rand_frames]
    pts = np.array([[s["cx"], s["cy"]] for s in segs])
    jerk = np.mean(np.sum(np.diff(pts, n=2, axis=0) ** 2, axis=1))
    assert jerk > 1e-2, f"random baseline jerk unexpectedly low: {jerk}"


def test_image_dataset():
    pool = make_image_pool(8, seed=5)
    ds = ImagePoolDataset(pool)
    img, ids = ds[0]
    assert img.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert ids.shape == (6,)
    assert -1.0 <= img.min() <= img.max() <= 1.0


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failures += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
