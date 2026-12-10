"""
mist2.pipeline - protect -> watermark -> self-test -> register, and verify/find.

    protect()  : cloak (optional) -> watermark with self-calibrated strength
                 -> encode as published -> register (signed, hash-chained).
    verify()   : did *this* image come from this registry?  (watermark + sigs)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import watermark as W
from . import finder as F
from .registry import Registry, Record

STRENGTH_LADDER = (4.0, 5.0, 6.0, 7.0, 8.5)


def _reencode(img, fmt: str, quality: int = 95):
    ext = ".png" if fmt == "png" else ".jpg"
    params = [] if fmt == "png" else [cv2.IMWRITE_JPEG_QUALITY, quality]
    ok, buf = cv2.imencode(ext, img, params)
    raw = bytes(buf)
    return raw, cv2.imdecode(np.frombuffer(raw, np.uint8), 1)


def _jpeg(q):
    return lambda i: cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


SELF_TESTS = {
    "jpeg75": _jpeg(75),
    "jpeg50": _jpeg(50),
    "resize0.6": lambda i: cv2.resize(cv2.resize(i, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                                      (i.shape[1], i.shape[0]), interpolation=cv2.INTER_CUBIC),
    "blur1.0": lambda i: cv2.GaussianBlur(i, (0, 0), 1.0),
    "noise6": lambda i: np.clip(i + np.random.default_rng(5).normal(0, 6, i.shape), 0, 255).astype(np.uint8),
}


def self_test(img, key, image_id) -> dict[str, bool]:
    out = {}
    for name, atk in SELF_TESTS.items():
        d = W.detect(atk(img), key)
        out[name] = bool(d.verified and d.image_id == image_id)
    return out


@dataclass
class ProtectResult:
    image: np.ndarray                  # the image to publish (decoded form)
    published_bytes: bytes             # exactly the bytes to publish
    image_id: int
    record: Record
    strength: float
    psnr_total: float                  # vs the original
    cloak: dict | None
    checks: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def protect(img_bgr: np.ndarray, embed_key: bytes, owner_priv, reg: Registry,
            vae=None, cloak_eps: float | None = 4 / 255.0, cloak_steps: int = 60,
            fmt: str = "png", min_psnr: float = 34.0, original_bytes: bytes | None = None,
            note: str = "", cloaker=None) -> ProtectResult:
    """cloaker: optional callable img -> CloakResult used instead of the encoder cloak,
    e.g. `cloak_sd.PipelineCloaker` (stronger, JPEG/resize-robust, much slower)."""
    from . import cloak as C
    warnings, cloak_info, base = [], None, img_bgr
    if cloaker is not None and cloak_eps:
        cr = cloaker(img_bgr, eps=cloak_eps, steps=cloak_steps)
        base = cr.image
        cloak_info = {"method": "pipeline-eot", "eps_255": cloak_eps * 255, "linf": cr.linf,
                      "psnr": cr.psnr, "loss_start": cr.loss_start, "loss_end": cr.loss_end}
    elif vae is not None and cloak_eps:
        cr = C.cloak(img_bgr, vae, eps=cloak_eps, steps=cloak_steps)
        base = cr.image
        cloak_info = {"method": "encoder", "eps_255": cloak_eps * 255, "linf": cr.linf, "psnr": cr.psnr,
                      "loss_start": cr.loss_start, "loss_end": cr.loss_end}
    elif vae is None:
        warnings.append("no VAE supplied: image is watermarked but NOT cloaked against AI")

    image_id = reg.new_image_id()
    chosen = None
    for s in STRENGTH_LADDER:
        wm = W.embed(base, embed_key, image_id, s)
        raw, pub = _reencode(wm, fmt)
        checks = self_test(pub, embed_key, image_id)
        psnr_total = W.psnr(img_bgr, pub)
        chosen = (s, raw, pub, checks, psnr_total)
        if all(checks.values()):
            break
        if psnr_total < min_psnr:
            warnings.append(f"quality floor {min_psnr} dB reached at strength {s}")
            break
    s, raw, pub, checks, psnr_total = chosen
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        warnings.append(f"watermark does not pass self-test vs {failed}; "
                        "image is small/flat or quality floor too strict")

    rec = reg.register(pub, raw, owner_priv, image_id, original_bytes, note)
    return ProtectResult(pub, raw, image_id, rec, s, psnr_total, cloak_info, checks, warnings)


def verify(img_bgr: np.ndarray, embed_key: bytes, reg: Registry) -> dict:
    """Does this image carry a valid mist2 mark that this registry knows?"""
    f = F.check_image("input", img_bgr, reg, embed_key)
    if f is None:
        return {"found": False}
    rec = reg.get(f.image_id) if f.image_id is not None else None
    return {
        "found": True, "route": f.route, "watermark_verified": f.verified,
        "image_id": f.image_id, "owner_pub": f.owner_pub,
        "registered_at": rec.body["created_at"] if rec else None,
        "signature_valid": Registry.verify_signature(rec) if rec else None,
        "false_accept_bound": f.false_accept, "note": f.note,
    }
