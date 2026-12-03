"""
scripts/bench_v2.py - honest benchmark for mist2.watermark.

Reports, per attack:  TPR = fraction of watermarked images whose ID is verified
AND correct.  Also reports the false-positive rate on UNMARKED images (verified
or presence p < 1e-6) and a ROC AUC over the `score` statistic.

Usage:
    python -m scripts.bench_v2                      # bundled sample photos
    python -m scripts.bench_v2 --images path/to/jpgs --max 200
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import watermark as W  # noqa: E402


def sample_images(n_crops: int = 8, size: int = 512) -> list[np.ndarray]:
    """Bundled natural photos -> many crops at different zooms."""
    from skimage import data
    from sklearn.datasets import load_sample_images
    base = [data.astronaut(), data.chelsea(), data.coffee(), data.rocket()]
    base += list(load_sample_images().images)
    rng = np.random.default_rng(7)
    out = []
    for im in base:
        im = np.ascontiguousarray(im[:, :, ::-1])
        h, w = im.shape[:2]
        for _ in range(n_crops):
            s = int(rng.uniform(0.45, 1.0) * min(h, w))
            y0 = int(rng.integers(0, h - s + 1)); x0 = int(rng.integers(0, w - s + 1))
            crop = im[y0:y0 + s, x0:x0 + s]
            out.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
    return out


def load_dir(path: str, max_n: int) -> list[np.ndarray]:
    files = sorted(sum((glob.glob(os.path.join(path, e)) for e in
                        ("*.jpg", "*.jpeg", "*.png", "*.webp")), []))[:max_n]
    return [cv2.imread(f) for f in files if cv2.imread(f) is not None]


# ───────────────────────────── attacks ──────────────────────────────────────

def jpeg(q):
    def f(i):
        _, b = cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(b, 1)
    return f

def webp(q):
    def f(i):
        _, b = cv2.imencode(".webp", i, [cv2.IMWRITE_WEBP_QUALITY, q]); return cv2.imdecode(b, 1)
    return f

def blur(s): return lambda i: cv2.GaussianBlur(i, (0, 0), s)

def noise(s):
    def f(i):
        r = np.random.default_rng(1).normal(0, s, i.shape)
        return np.clip(i + r, 0, 255).astype(np.uint8)
    return f

def resize(s): return lambda i: cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

def bright(p): return lambda i: np.clip(i.astype(np.float32) * (1 + p), 0, 255).astype(np.uint8)

def contrast(p): return lambda i: np.clip((i.astype(np.float32) - 128) * (1 + p) + 128, 0, 255).astype(np.uint8)

def gamma(g): return lambda i: (255.0 * (i / 255.0) ** g).astype(np.uint8)

def screenshot(i):
    """Resize 0.9 -> gamma shift -> JPEG 80 (typical re-share pipeline)."""
    return jpeg(80)(gamma(1.1)(resize(0.9)(i)))

def social(i):
    """Downscale to ~70%, JPEG 70, sharpen slightly (platform re-encode)."""
    j = jpeg(70)(resize(0.7)(i))
    k = cv2.GaussianBlur(j, (0, 0), 1.0)
    return np.clip(1.5 * j.astype(np.float32) - 0.5 * k, 0, 255).astype(np.uint8)

def diffusion_sim(i):
    from src.attacks.diffusion import attack_diffusion_sim
    return attack_diffusion_sim(i, strength=0.3)

def crop_center(p):
    def f(i):
        h, w = i.shape[:2]; m = int(h * p / 2); n = int(w * p / 2)
        return i[m:h - m, n:w - n]
    return f

def rotate(deg):
    def f(i):
        h, w = i.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        return cv2.warpAffine(i, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return f


ATTACKS = {
    "none": lambda i: i,
    "jpeg90": jpeg(90), "jpeg75": jpeg(75), "jpeg50": jpeg(50), "jpeg30": jpeg(30),
    "webp60": webp(60),
    "blur1.0": blur(1.0), "blur1.5": blur(1.5),
    "noise4": noise(4), "noise8": noise(8),
    "resize0.5": resize(0.5), "resize0.75": resize(0.75), "resize1.5": resize(1.5),
    "bright+20%": bright(0.2), "contrast-20%": contrast(-0.2), "gamma1.2": gamma(1.2),
    "screenshot": screenshot, "social-reshare": social,
    "diffusion-SIM0.3": diffusion_sim,
    # known limits (documented, not hidden):
    "crop5%(edges)": crop_center(0.05), "crop20%": crop_center(0.20),
    "rotate2deg": rotate(2),
}


def auc(pos: list[float], neg: list[float]) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--max", type=int, default=100)
    ap.add_argument("--strength", type=float, default=W.DEFAULT_STRENGTH)
    ap.add_argument("--shift", action="store_true", help="enable shift search")
    a = ap.parse_args()

    imgs = load_dir(a.images, a.max) if a.images else sample_images()
    key = b"bench-key-0123456789"
    print(f"{len(imgs)} images, strength={a.strength}, shift_search={a.shift}\n")

    marked, psnrs, t_emb = [], [], []
    for n, im in enumerate(imgs):
        t = time.time(); wm = W.embed(im, key, 1000 + n, a.strength); t_emb.append(time.time() - t)
        marked.append(wm); psnrs.append(W.psnr(im, wm))
    print(f"PSNR mean {np.mean(psnrs):.1f} dB (min {np.min(psnrs):.1f}) | embed {np.mean(t_emb)*1000:.0f} ms/img\n")

    neg_scores, neg_ver = [], 0
    t = time.time()
    for im in imgs:
        d = W.detect(im, key, search_shift=a.shift)
        neg_scores.append(d.score); neg_ver += d.verified or d.presence_p < 1e-6
    t_det = (time.time() - t) / len(imgs)
    print(f"UNMARKED false positives: {neg_ver}/{len(imgs)} | detect {t_det*1000:.0f} ms/img\n")

    print(f"{'attack':<18}{'TPR(id ok)':>11}{'AUC':>7}")
    for name, atk in ATTACKS.items():
        ok, pos = 0, []
        for n, wm in enumerate(marked):
            d = W.detect(atk(wm), key, search_shift=a.shift)
            ok += d.verified and d.image_id == 1000 + n
            pos.append(d.score)
        print(f"{name:<18}{ok/len(marked):>10.0%}{auc(pos, neg_scores):>7.3f}")


if __name__ == "__main__":
    main()
