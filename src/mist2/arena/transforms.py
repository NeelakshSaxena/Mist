"""Named, deterministic image transforms (what happens to a photo after it is
posted). Each entry: name -> (family, function)."""
from __future__ import annotations

import cv2
import numpy as np


def _jpeg(q):
    return lambda i: cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def _webp(q):
    return lambda i: cv2.imdecode(cv2.imencode(".webp", i, [cv2.IMWRITE_WEBP_QUALITY, q])[1], 1)


def _blur(s):
    return lambda i: cv2.GaussianBlur(i, (0, 0), s)


def _noise(s):
    def f(i):
        r = np.random.default_rng(1).normal(0, s, i.shape)
        return np.clip(i + r, 0, 255).astype(np.uint8)
    return f


def _resize(s):
    return lambda i: cv2.resize(i, None, fx=s, fy=s,
                                interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def _bright(p):
    return lambda i: np.clip(i.astype(np.float32) * (1 + p), 0, 255).astype(np.uint8)


def _contrast(p):
    return lambda i: np.clip((i.astype(np.float32) - 128) * (1 + p) + 128, 0, 255).astype(np.uint8)


def _gamma(g):
    return lambda i: (255.0 * (i / 255.0) ** g).astype(np.uint8)


def _crop(p):
    def f(i):
        h, w = i.shape[:2]
        m, n = int(h * p / 2), int(w * p / 2)
        return i[m:h - m, n:w - n]
    return f


def _rotate(deg):
    def f(i):
        h, w = i.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        return cv2.warpAffine(i, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return f


def _flip(i):
    return i[:, ::-1].copy()


def _screenshot(i):
    return _jpeg(80)(_gamma(1.1)(_resize(0.9)(i)))


def _social(i):
    j = _jpeg(70)(_resize(0.7)(i))
    k = cv2.GaussianBlur(j, (0, 0), 1.0)
    return np.clip(1.5 * j.astype(np.float32) - 0.5 * k, 0, 255).astype(np.uint8)


TRANSFORMS = {
    "none": ("identity", lambda i: i),
    "jpeg90": ("compression", _jpeg(90)), "jpeg75": ("compression", _jpeg(75)),
    "jpeg50": ("compression", _jpeg(50)), "jpeg30": ("compression", _jpeg(30)),
    "webp60": ("compression", _webp(60)),
    "resize0.5": ("resample", _resize(0.5)), "resize0.75": ("resample", _resize(0.75)),
    "resize1.5": ("resample", _resize(1.5)),
    "blur1.0": ("filter", _blur(1.0)), "blur2.0": ("filter", _blur(2.0)),
    "noise8": ("noise", _noise(8)),
    "bright+20%": ("colour", _bright(0.2)), "contrast-20%": ("colour", _contrast(-0.2)),
    "gamma1.2": ("colour", _gamma(1.2)),
    "screenshot": ("pipeline", _screenshot), "social-reshare": ("pipeline", _social),
    "crop5%": ("geometric", _crop(0.05)), "crop20%": ("geometric", _crop(0.20)),
    "rotate2deg": ("geometric", _rotate(2)), "hflip": ("geometric", _flip),
}

TINY = ["none", "jpeg75", "resize0.5", "crop20%", "hflip"]
