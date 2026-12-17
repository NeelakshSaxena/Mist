"""pytest tests/test_cloak_eot.py - differentiable purifications used by the robust cloak.

Skipped when torch is not installed (the rest of mist2 does not need it)."""
import os
import sys

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import cloak  # noqa: E402


def _photo():
    from skimage import data
    return np.ascontiguousarray(cv2.resize(data.astronaut()[:, :, ::-1], (256, 256), interpolation=cv2.INTER_AREA))


def _psnr(a, b):
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


@pytest.mark.parametrize("q", [50, 75, 90])
def test_diff_jpeg_matches_real_jpeg(q):
    im = _photo()
    real = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    x = cloak._to_tensor(im, "cpu")
    ours = (cloak.diff_jpeg(x, q)[0].permute(1, 2, 0).numpy()[..., ::-1] * 255).round().astype(np.uint8)
    # the approximation must land much closer to real JPEG than real JPEG is to the input
    assert _psnr(ours, real) > _psnr(im, real) + 3, (q, _psnr(ours, real), _psnr(im, real))
    assert _psnr(ours, real) > 30


def test_purifications_are_differentiable():
    x = cloak._to_tensor(_photo(), "cpu").requires_grad_(True)
    rng = np.random.default_rng(0)
    for f in (lambda t: cloak.diff_jpeg(t, 75), lambda t: cloak.diff_blur(t, 1.0),
              lambda t: cloak.diff_resize(t, 0.5), lambda t: cloak._purify(t, rng)[0]):
        g, = torch.autograd.grad(f(x).pow(2).sum(), x)
        assert torch.isfinite(g).all() and g.abs().sum() > 0
        assert f(x).shape == x.shape


def test_robust_cloak_runs_and_respects_budget():
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKL
    torch.manual_seed(0)
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 3,
                        up_block_types=("UpDecoderBlock2D",) * 3, block_out_channels=(32, 64, 64),
                        latent_channels=4, layers_per_block=1, norm_num_groups=8, sample_size=128).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    im = cv2.resize(_photo(), (128, 128), interpolation=cv2.INTER_AREA)
    r = cloak.cloak(im, vae, eps=4 / 255, steps=8, robust=True)
    assert r.image.shape == im.shape and r.linf <= 4.5
    assert np.isfinite(r.loss_start) and np.isfinite(r.loss_end)


def test_jpeg_eot_mode_only_uses_jpeg(monkeypatch):
    """eot="jpeg" sends every step through the JPEG round trip, never the mixed purifier."""
    used = []
    monkeypatch.setattr(cloak, "_purify", lambda x, rng: (_ for _ in ()).throw(AssertionError("mixed used")))
    real = cloak.diff_jpeg

    def spy(x, q=75):
        used.append(q)
        return real(x, q)
    monkeypatch.setattr(cloak, "diff_jpeg", spy)

    class TinyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 8, stride=8)

        def encode(self, x):
            class D:
                pass
            d = D(); d.latent_dist = D(); d.latent_dist.mean = self.conv(x)
            return d
    vae = TinyVAE().eval()
    im = cv2.resize(_photo(), (64, 64), interpolation=cv2.INTER_AREA)
    r = cloak.cloak(im, vae, eps=8 / 255, steps=6, eot="jpeg")
    assert len(used) == 6 and all(60 <= q <= 90 for q in used)
    assert r.linf <= 8.5
    with pytest.raises(ValueError):
        cloak.cloak(im, vae, steps=1, eot="blur")
