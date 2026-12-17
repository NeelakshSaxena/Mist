"""
mist2.cloak - small, (near-)invisible perturbation that makes latent-diffusion
models read the image badly.

Method (PhotoGuard "encoder attack" / Mist-style textural target)
-----------------------------------------------------------------
Latent diffusion models (Stable Diffusion & derivatives) first encode the
image with a VAE: z = E(x).  We search, by projected gradient descent, for a
perturbation d with ||d||_inf <= eps such that E(x + d) is close to the latent
of an unrelated *target texture*.  Img2img, inpainting and LoRA/DreamBooth
fine-tuning then start from a latent that does not describe your picture.

Invisibility budget
-------------------
eps is spatially masked: full budget in textured regions (where the eye cannot
see noise), 35% of it in flat regions (where it can).  Default eps = 4/255.

Robustness (expectation over transformation)
--------------------------------------------
A first real test (SD 1.5 img2img, Modal L4, Dec 2026) showed the plain cloak
kept only ~48% of its effect after one JPEG-75 save, ~20% after a light blur
and ~25% after a 0.5x resize. So each PGD step now optimises the latent loss of
the clean cloaked image *plus* one randomly purified copy of it:

* differentiable JPEG (YCbCr, 4:2:0 chroma, 8x8 DCT, quality 50-90 tables,
  cubic soft rounding so gradients flow),
* Gaussian blur (sigma 0.5-1.5),
* area down-scale to 0.4-0.85x and bilinear back up,
* light Gaussian noise.

Measured on the same 8 photos it changed JPEG-75 retention only 48->53% (eps 4)
and 47->46% (eps 6), within noise, for ~45% more GPU time: see docs/MIST2.md,
*Measured results*. Pass `robust=False` for the old single-augmentation
behaviour (EOT-lite).

`eot="jpeg"` (Dec 2026, ARENA run 4) trains every step against a JPEG round
trip at quality 60-90 instead of a random mix, for the same GPU time per step.
JPEG-75 is the purification that removed most of the effect in ARENA runs 1-3.

HONEST LIMITS
-------------
* This is a cost-raising measure, not a guarantee.  Published work shows
  adversarial perturbations can be removed or bypassed (Hoenig et al., ICLR
  2025; LightShed, USENIX Sec 2025), and a perturbation tuned to one VAE
  transfers imperfectly to other models.
* Effectiveness here is only *checkable with real weights*.  Use
  `latent_shift()` / your own img2img test on the target model.
* Needs torch + diffusers and a VAE checkpoint (GPU strongly recommended).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_EPS = 4 / 255.0   # ~38 dB; 6/255 ~35 dB (faint grain); >=8/255 is visible


@dataclass
class CloakResult:
    image: np.ndarray            # uint8 BGR
    linf: float                  # max |delta| in 0..255 units
    psnr: float
    loss_start: float
    loss_end: float


def load_vae(name: str = "stabilityai/sd-vae-ft-mse", device: str | None = None):
    """Load the Stable Diffusion VAE encoder (needs network or a local cache)."""
    import torch
    from diffusers import AutoencoderKL
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vae = AutoencoderKL.from_pretrained(name).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def texture_mask(img_bgr: np.ndarray, floor: float = 0.35) -> np.ndarray:
    """(H,W) float in [floor,1]: 1 in busy regions, `floor` in flat ones."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), 3)
    var = cv2.GaussianBlur((g - mu) ** 2, (0, 0), 3)
    act = np.sqrt(var)
    m = np.clip(act / 12.0, 0, 1)
    m = cv2.GaussianBlur(m, (0, 0), 2)
    return (floor + (1 - floor) * m).astype(np.float32)


def default_target(h: int, w: int) -> np.ndarray:
    """Structured high-contrast texture (BGR uint8) used as the latent target."""
    yy, xx = np.mgrid[0:h, 0:w]
    a = ((xx // 16 + yy // 16) % 2) * 255
    b = ((xx // 5 + yy // 7) % 2) * 255
    c = (((xx + yy) // 11) % 2) * 255
    return np.stack([a, b, c], axis=-1).astype(np.uint8)


def _to_tensor(img_bgr, device):
    import torch
    rgb = img_bgr[..., ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device)


def _encode(vae, x01):
    return vae.encode(x01 * 2 - 1).latent_dist.mean


def _augment(x, rng):
    import torch
    import torch.nn.functional as F
    if rng.random() < 0.5:
        x = x + torch.randn_like(x) * (rng.uniform(0.0, 0.02))
    if rng.random() < 0.5:
        s = rng.uniform(0.6, 0.95)
        h, w = x.shape[-2:]
        x = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return x.clamp(0, 1)


# ───────────────────────── differentiable purifications (EOT) ─────────────────────────
_JPEG_Y = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], np.float32)
_JPEG_C = np.full((8, 8), 99, np.float32)
_JPEG_C[:4, :4] = np.array([[17, 18, 24, 47], [18, 21, 26, 66],
                            [24, 26, 56, 99], [47, 66, 99, 99]], np.float32)


def _qtable(base: np.ndarray, quality: int) -> np.ndarray:
    """libjpeg quality scaling of a base quantisation table."""
    q = int(np.clip(quality, 1, 100))
    scale = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((base * scale + 50) / 100), 1, 255).astype(np.float32)


def _dct_matrix(device):
    import torch
    k = torch.arange(8, dtype=torch.float32, device=device)
    m = torch.cos((2 * k[None, :] + 1) * k[:, None] * math.pi / 16)
    m[0] *= 1 / math.sqrt(2)
    return m * 0.5                                    # orthonormal 8-point DCT-II


def _soft_round(x):
    """round(x) in the forward pass, gradient of x + (x - round(x))^3 (Shin & Song 2017)."""
    r = x.round()
    return r + (x - r) ** 3


def diff_jpeg(x01, quality: int = 75):
    """Differentiable approximation of a baseline JPEG round trip. x01: (B,3,H,W) RGB in [0,1]."""
    import torch
    import torch.nn.functional as F
    B, _, H, W = x01.shape
    ph, pw = (-H) % 16, (-W) % 16
    x = F.pad(x01, (0, pw, 0, ph), mode="replicate") * 255.0
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    Hp, Wp = y.shape[-2:]
    # 4:2:0 chroma subsampling
    cb = F.avg_pool2d(cb[:, None], 2)[:, 0]
    cr = F.avg_pool2d(cr[:, None], 2)[:, 0]
    D = _dct_matrix(x.device)

    def code(ch, table):
        h, w = ch.shape[-2:]
        blocks = (ch - 128).reshape(B, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)
        coef = D @ blocks @ D.T
        q = torch.from_numpy(_qtable(table, quality)).to(x.device)
        coef = _soft_round(coef / q) * q
        blocks = D.T @ coef @ D
        return blocks.permute(0, 1, 3, 2, 4).reshape(B, h, w) + 128

    y = code(y, _JPEG_Y)
    cb = F.interpolate(code(cb, _JPEG_C)[:, None], size=(Hp, Wp), mode="bilinear", align_corners=False)[:, 0]
    cr = F.interpolate(code(cr, _JPEG_C)[:, None], size=(Hp, Wp), mode="bilinear", align_corners=False)[:, 0]
    r = y + 1.402 * (cr - 128)
    g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
    b = y + 1.772 * (cb - 128)
    out = torch.stack([r, g, b], 1)[..., :H, :W] / 255.0
    return out.clamp(0, 1)


def diff_blur(x01, sigma: float):
    import torch
    import torch.nn.functional as F
    rad = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-rad, rad + 1, dtype=torch.float32, device=x01.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    C = x01.shape[1]
    x = F.pad(x01, (rad, rad, rad, rad), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return x


def diff_resize(x01, scale: float):
    import torch.nn.functional as F
    h, w = x01.shape[-2:]
    small = F.interpolate(x01, size=(max(8, int(h * scale)), max(8, int(w * scale))),
                          mode="area")
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def _purify(x, rng):
    """One random purification for EOT; returns (tensor, name)."""
    import torch
    k = rng.integers(4)
    if k == 0:
        return diff_jpeg(x, int(rng.integers(50, 91))), "jpeg"
    if k == 1:
        return diff_blur(x, float(rng.uniform(0.5, 1.5))).clamp(0, 1), "blur"
    if k == 2:
        return diff_resize(x, float(rng.uniform(0.4, 0.85))).clamp(0, 1), "resize"
    return (x + torch.randn_like(x) * float(rng.uniform(0.005, 0.02))).clamp(0, 1), "noise"


def _purify_jpeg(x, rng):
    """JPEG-only purification for eot="jpeg": quality 60-90, centred on the 75 we test."""
    return diff_jpeg(x, int(rng.integers(60, 91))), "jpeg"


EOT_MODES = ("mixed", "jpeg")


def cloak(img_bgr: np.ndarray, vae, eps: float = DEFAULT_EPS, steps: int = 60,
          target_bgr: np.ndarray | None = None, max_side: int = 1024,
          augment: bool = True, seed: int = 0, robust: bool = True,
          eot: str = "mixed") -> CloakResult:
    """Return a cloaked copy of `img_bgr` (uint8 BGR, same size).

    robust=True (default): each step minimises the latent loss of the cloaked
    image and of one randomly purified copy (JPEG / blur / resize / noise), aiming
    for an effect that survives re-saving (measured gain so far: within noise).
    robust=False: old EOT-lite augmentation.
    eot="jpeg": the purified copy is always a JPEG round trip (quality 60-90)."""
    import torch
    if eot not in EOT_MODES:
        raise ValueError(f"eot must be one of {EOT_MODES}, not {eot!r}")
    purify = _purify_jpeg if eot == "jpeg" else _purify
    device = next(vae.parameters()).device
    H, W = img_bgr.shape[:2]
    s = min(1.0, max_side / max(H, W))
    work = cv2.resize(img_bgr, (max(8, int(W * s) // 8 * 8), max(8, int(H * s) // 8 * 8)),
                      interpolation=cv2.INTER_AREA) if s < 1 or (H % 8 or W % 8) else img_bgr
    h, w = work.shape[:2]

    x0 = _to_tensor(work, device)
    mask = torch.from_numpy(texture_mask(work))[None, None].to(device)
    tgt = target_bgr if target_bgr is not None else default_target(h, w)
    tgt = cv2.resize(tgt, (w, h), interpolation=cv2.INTER_NEAREST)
    with torch.no_grad():
        z_t = _encode(vae, _to_tensor(tgt, device))

    rng = np.random.default_rng(seed)
    alpha = eps / 6.0
    delta = torch.zeros_like(x0, requires_grad=True)
    loss0 = lossN = float("nan")
    for i in range(steps):
        x = (x0 + delta * mask).clamp(0, 1)
        if augment and robust:
            xp, _ = purify(x, rng)
            xin = torch.cat([x, xp], 0)                       # clean + purified copy
            loss = ((_encode(vae, xin) - z_t) ** 2).mean()   # pull both latents to target
        else:
            xin = _augment(x, rng) if augment else x
            loss = ((_encode(vae, xin) - z_t) ** 2).mean()   # pull latent to target
        if i == 0:
            loss0 = float(loss.detach())
        grad, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta -= alpha * grad.sign()
            delta.clamp_(-eps, eps)
        lossN = float(loss.detach())

    d = (delta * mask).detach()[0].permute(1, 2, 0).cpu().numpy()[..., ::-1]   # -> BGR
    if d.shape[:2] != (H, W):
        d = cv2.resize(d, (W, H), interpolation=cv2.INTER_CUBIC)
    out = np.clip(np.rint(img_bgr.astype(np.float32) + d * 255.0), 0, 255).astype(np.uint8)
    diff = out.astype(np.float32) - img_bgr.astype(np.float32)
    mse = float((diff ** 2).mean())
    return CloakResult(out, float(np.abs(diff).max()),
                       float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse),
                       loss0, lossN)


def latent_shift(original_bgr: np.ndarray, cloaked_bgr: np.ndarray, vae) -> dict:
    """How far the cloak moved the VAE latent (relative) and what the VAE
    reconstructs - run this on real weights to judge effectiveness."""
    import torch
    device = next(vae.parameters()).device
    h, w = (original_bgr.shape[0] // 8) * 8, (original_bgr.shape[1] // 8) * 8
    a = _to_tensor(original_bgr[:h, :w], device)
    b = _to_tensor(cloaked_bgr[:h, :w], device)
    with torch.no_grad():
        za, zb = _encode(vae, a), _encode(vae, b)
        rel = float(((za - zb).norm() / za.norm()))
        rec = vae.decode(zb).sample.add(1).div(2).clamp(0, 1)
        rec_err = float(((rec - a) ** 2).mean().sqrt())
    return {"relative_latent_shift": rel, "recon_rmse_vs_original": rec_err}
