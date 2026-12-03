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

Robustness
----------
Each PGD step applies a random augmentation (noise, down/up-scaling) so the
perturbation survives mild re-encoding (EOT-lite).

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


def cloak(img_bgr: np.ndarray, vae, eps: float = DEFAULT_EPS, steps: int = 60,
          target_bgr: np.ndarray | None = None, max_side: int = 1024,
          augment: bool = True, seed: int = 0) -> CloakResult:
    """Return a cloaked copy of `img_bgr` (uint8 BGR, same size)."""
    import torch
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
        xin = _augment(x, rng) if augment else x
        loss = ((_encode(vae, xin) - z_t) ** 2).mean()      # pull latent to target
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
