"""
mist2.cloak_sd - a stronger cloak aimed at the whole Stable Diffusion img2img
pipeline, trained to survive JPEG saves and resizing.

Why a second cloak
------------------
The face-recreation test (docs/results/2026-12-10-face-recreation.md) showed the
encoder cloak in `cloak.py` works at img2img strength 0.5 (70% -> 23% of outputs
still the same person) but one JPEG-75 save brings it back to 53%. That cloak
only attacks the VAE *encoder*, and its robustness trick (one random
purification per step) moved JPEG retention from 48% to 53%.

Method (PhotoGuard "diffusion attack" + expectation over transformation)
-----------------------------------------------------------------------
Salman et al. (PhotoGuard, ICML 2023) showed that attacking the full editing
pipeline, not just the encoder, gives a much stronger effect. Each PGD step
here:

1. takes the cloaked image x + d (same spatial texture mask and L_inf budget
   eps as `cloak.py`, default 4/255),
2. applies a random *differentiable* purification T: JPEG (quality 50-90,
   4:2:0, soft rounding), area down-scale to 0.4-0.85x and back, both, light
   noise, or nothing,
3. encodes T(x + d) with the SD VAE, noises the latent to a random img2img
   strength (0.35-0.65) with fresh noise, and runs a short DDIM chain
   (default 4 UNet steps, empty prompt, no CFG) down to a predicted clean latent,
4. minimises the distance of that predicted latent - and of the encoder
   latents of both the cloaked and the purified copy - to the latent of an
   unrelated target texture. Gradients are averaged with momentum (MI-FGSM),
   because each step sees a different purification, strength and noise draw.

So the perturbation is optimised for what img2img actually produces from the
photo *after* it has been saved as JPEG or resized, averaged over noise and
strength. The loss is taken in latent space (not on decoded pixels), which
skips back-propagating through the VAE decoder and roughly halves the cost.

Measured result (face-recreation test, 30 LFW faces, Dec 2026)
---------------------------------------------------------------
At SD img2img strength 0.5 after one JPEG-75 save: 40% of outputs still the
same person vs 43% with `cloak.py` (unprotected 63%), paired ArcFace cosine
-0.011 (95% CI -0.020..-0.003). Without JPEG it is slightly weaker than
`cloak.py`; after a 0.6x resize it ties. See
docs/results/2026-12-10-face-recreation-pipeline-cloak.md. So: a small,
real gain in robustness, not a different class of protection.

Honest limits
-------------
* It is white-box on SD 1.5 (encoder and UNet). The attack prompt is empty and
  differs from any prompt used in testing, but other models (SDXL, Flux, ...)
  are untested and transfer is usually weaker.
* The attacker moves last: diffusion-based purification (DiffPure, IMPRESS,
  "noisy upscaling") is not in the EOT set and is known to strip cloaks.
* It costs far more compute than `cloak.py`: about a GPU-minute or two per
  512 px photo on an L4 at the default settings, against a few seconds.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .cloak import (DEFAULT_EPS, CloakResult, _to_tensor, default_target, diff_jpeg,
                    diff_resize, texture_mask)

SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def coarse_target(h: int, w: int) -> np.ndarray:
    """Low-frequency high-contrast texture (BGR uint8). Pulling the latent towards a coarse
    pattern needs a coarse (low-frequency) perturbation, which JPEG and resizing keep, where the
    fine checkerboard of `cloak.default_target` needs fine detail that they remove."""
    yy, xx = np.mgrid[0:h, 0:w]
    a = ((xx // 64 + yy // 64) % 2) * 255
    b = ((yy // 40) % 2) * 255
    c = (((xx + yy) // 56) % 2) * 255
    return np.stack([a, b, c], axis=-1).astype(np.uint8)


def purify_eot(x, rng):
    """One random differentiable purification for EOT; returns (tensor, name)."""
    import torch
    k = rng.random()
    if k < 0.15:
        return x, "none"
    if k < 0.55:
        return diff_jpeg(x, int(rng.integers(50, 91))), "jpeg"
    if k < 0.75:
        return diff_resize(x, float(rng.uniform(0.4, 0.85))).clamp(0, 1), "resize"
    if k < 0.92:
        x = diff_resize(x, float(rng.uniform(0.5, 0.9))).clamp(0, 1)
        return diff_jpeg(x, int(rng.integers(60, 91))), "resize+jpeg"
    return (x + torch.randn_like(x) * float(rng.uniform(0.005, 0.02))).clamp(0, 1), "noise"


class PipelineCloaker:
    """Holds SD 1.5's VAE, UNet and text encoder and cloaks images against img2img.

    Pass `components=(vae, unet, tokenizer, text_encoder, scheduler)` to share an
    already-loaded pipeline (e.g. `pipe.vae, pipe.unet, ...`); otherwise they are
    loaded from `model`.
    """

    def __init__(self, model: str = SD_MODEL, device: str | None = None, components=None,
                 dtype=None):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device.startswith("cuda") else torch.float32)
        if components is None:
            from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
            from transformers import CLIPTextModel, CLIPTokenizer
            kw = {"torch_dtype": self.dtype}
            vae = AutoencoderKL.from_pretrained(model, subfolder="vae", **kw)
            unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", **kw)
            tok = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
            te = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", **kw)
            sched = DDPMScheduler.from_pretrained(model, subfolder="scheduler")
        else:
            vae, unet, tok, te, sched = components
        self.vae, self.unet = vae.to(self.device), unet.to(self.device)
        for m in (self.vae, self.unet, te):
            m.requires_grad_(False)
            m.eval()
        try:
            self.unet.enable_gradient_checkpointing()
        except Exception:  # noqa: BLE001 - tiny test models may not support it
            pass
        self.sf = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        with torch.no_grad():
            ids = tok("", padding="max_length", truncation=True, max_length=tok.model_max_length,
                      return_tensors="pt").input_ids.to(self.device)
            self.emb = te.to(self.device)(ids)[0].to(self.dtype)
        self.acp = sched.alphas_cumprod.to(self.device, torch.float32)
        self.T = int(sched.config.num_train_timesteps)
        self.seconds = 0.0           # total time spent cloaking (for cost reporting)
        self.images = 0

    # ------------------------------------------------------------------
    def _encode(self, x01):
        return self.vae.encode((x01 * 2 - 1).to(self.dtype)).latent_dist.mean.float()

    def _denoise(self, z, strength: float, k: int, g):
        """Noise latent z to `strength`, run k DDIM steps (empty prompt), return predicted z0."""
        torch = self.torch
        t0 = min(self.T - 1, max(1, int(round(strength * self.T)) - 1))
        ts = np.linspace(t0, 0, k + 1).round().astype(int)
        a0 = self.acp[t0]
        noise = torch.randn(z.shape, generator=g, device=z.device, dtype=torch.float32)
        x = a0.sqrt() * z + (1 - a0).sqrt() * noise
        z0 = z
        for i in range(k):
            t, tn = int(ts[i]), int(ts[i + 1])
            a = self.acp[t]
            eps = self.unet(x.to(self.dtype), torch.tensor([t], device=z.device), self.emb).sample.float()
            z0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            if i + 1 < k:
                an = self.acp[tn]
                x = an.sqrt() * z0 + (1 - an).sqrt() * eps
        return z0

    def __call__(self, img_bgr: np.ndarray, **kw) -> CloakResult:
        return self.cloak(img_bgr, **kw)

    def cloak(self, img_bgr: np.ndarray, eps: float = DEFAULT_EPS, steps: int = 100,
              k: int = 4, strengths=(0.35, 0.65), enc_weight: float = 1.0, momentum: float = 0.9,
              target_bgr: np.ndarray | None = None, target: str = "coarse", max_side: int = 512,
              seed: int = 0, eot: bool = True) -> CloakResult:
        """Return a cloaked copy of `img_bgr` (uint8 BGR, same size)."""
        torch = self.torch
        tstart = time.time()
        H, W = img_bgr.shape[:2]
        s = min(1.0, max_side / max(H, W))
        if s < 1 or H % 8 or W % 8:
            work = cv2.resize(img_bgr, (max(8, int(W * s) // 8 * 8), max(8, int(H * s) // 8 * 8)),
                              interpolation=cv2.INTER_AREA)
        else:
            work = img_bgr
        h, w = work.shape[:2]
        x0 = _to_tensor(work, self.device)
        mask = torch.from_numpy(texture_mask(work))[None, None].to(self.device)
        tgt = target_bgr if target_bgr is not None else (coarse_target(h, w) if target == "coarse"
                                                          else default_target(h, w))
        tgt = cv2.resize(tgt, (w, h), interpolation=cv2.INTER_NEAREST)
        with torch.no_grad():
            z_t = self._encode(_to_tensor(tgt, self.device))

        rng = np.random.default_rng(seed)
        g = torch.Generator(self.device).manual_seed(seed)
        alpha = eps / 6.0
        delta = torch.zeros_like(x0, requires_grad=True)
        mom = torch.zeros_like(x0)
        norm = None
        first = last = float("nan")
        for i in range(steps):
            x = (x0 + delta * mask).clamp(0, 1)
            xp, _ = purify_eot(x, rng) if eot else (x, "none")
            zz = self._encode(torch.cat([x, xp], 0))          # clean and purified copy
            z = zz[1:]
            st = float(rng.uniform(*strengths)) if len(strengths) == 2 else float(rng.choice(strengths))
            z0 = self._denoise(z * self.sf, st, k, g) / self.sf
            l_diff = ((z0 - z_t) ** 2).mean()
            l_enc = ((zz - z_t) ** 2).mean()
            if norm is None:
                norm = (float(l_diff.detach()) + 1e-8, float(l_enc.detach()) + 1e-8)
            loss = l_diff / norm[0] + enc_weight * l_enc / norm[1]
            if i == 0:
                first = float(loss.detach())
            grad, = torch.autograd.grad(loss * 256.0, delta)   # scale: fp16 grads underflow
            if torch.isfinite(grad).all():
                with torch.no_grad():
                    # MI-FGSM momentum: averages the noisy EOT / diffusion-noise gradients
                    mom.mul_(momentum).add_(grad / (grad.abs().mean() + 1e-12))
                    delta -= alpha * mom.sign()
                    delta.clamp_(-eps, eps)
            last = float(loss.detach())

        d = (delta * mask).detach()[0].permute(1, 2, 0).cpu().numpy()[..., ::-1]   # -> BGR
        if d.shape[:2] != (H, W):
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_CUBIC)
        out = np.clip(np.rint(img_bgr.astype(np.float32) + d * 255.0), 0, 255).astype(np.uint8)
        diff = out.astype(np.float32) - img_bgr.astype(np.float32)
        mse = float((diff ** 2).mean())
        self.seconds += time.time() - tstart
        self.images += 1
        return CloakResult(out, float(np.abs(diff).max()),
                           float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse),
                           first, last)
