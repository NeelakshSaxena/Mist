"""
scripts/make_doc_examples.py - regenerate the example figures used in README.md.

Uses only freely licensed photos that ship with scikit-image (see docs/assets/CREDITS.md)
and a fixed, public *demo* embed key, so anyone can reproduce the figures and re-check
the bundled protected sample.  CPU only, about 30 s.

    pip install -r requirements-mist2.txt
    python -m scripts.make_doc_examples            # writes docs/assets/examples/

Never use the demo key for real images: anyone can read it here.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts import bench_v2 as B  # noqa: E402
from src.mist2 import pipeline, registry as R, watermark as W  # noqa: E402

OUT = os.path.join(ROOT, "docs", "assets", "examples")
DEMO_KEY = hashlib.sha256(b"mist-docs-demo-key (public, do not use)").digest()
TILE = 300          # px, width of each panel in the figures
FIG_JPEG_Q = 90     # figures are for viewing; the sample PNG is the real artefact


def photos() -> dict[str, np.ndarray]:
    from skimage import data
    return {"coffee": data.coffee()[:, :, ::-1].copy(),
            "chelsea": data.chelsea()[:, :, ::-1].copy(),
            "rocket": data.rocket()[:, :, ::-1].copy()}


# ───────────────────────────── drawing helpers ──────────────────────────────

def _font(size):
    return ImageFont.load_default(size=size)


def tile(img_bgr: np.ndarray, title: str, sub: str = "", colour=(30, 30, 30),
         w: int = TILE) -> Image.Image:
    h = int(round(img_bgr.shape[0] * w / img_bgr.shape[1]))
    im = Image.fromarray(cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    pad = 46 if sub else 28
    canvas = Image.new("RGB", (w, h + pad), "white")
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((6, h + 4), title, fill=(20, 20, 20), font=_font(15))
    if sub:
        d.text((6, h + 24), sub, fill=colour, font=_font(14))
    return canvas


def grid(rows: list[list[Image.Image]], gap: int = 8) -> Image.Image:
    rh = [max(t.height for t in r) for r in rows]
    rw = max(sum(t.width for t in r) + gap * (len(r) - 1) for r in rows)
    out = Image.new("RGB", (rw + 2 * gap, sum(rh) + gap * (len(rows) + 1)), "white")
    y = gap
    for r, h in zip(rows, rh):
        x = gap
        for t in r:
            out.paste(t, (x, y)); x += t.width + gap
        y += h + gap
    return out


def heatmap(a: np.ndarray, b: np.ndarray, gain: float = 30.0) -> np.ndarray:
    d = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    return cv2.applyColorMap(np.clip(d * gain, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


# ───────────────────────────── figures ──────────────────────────────────────

def fig_how_it_looks(pics, owner) -> dict:
    """Original | protected | amplified difference, one row per photo."""
    rows, facts = [], {}
    for name, img in pics.items():
        reg = R.Registry()
        r = pipeline.protect(img, DEMO_KEY, owner, reg)
        facts[name] = {"size": f"{img.shape[1]}x{img.shape[0]}", "strength": r.strength,
                       "psnr_db": round(r.psnr_total, 1), "ssim": round(ssim(img, r.image), 3),
                       "self_test": r.checks}
        rows.append([
            tile(img, f"{name}: original"),
            tile(r.image, "protected (watermark + registry)",
                 f"PSNR {r.psnr_total:.1f} dB, SSIM {facts[name]['ssim']:.3f}"),
            tile(heatmap(img, r.image), "difference x30 (brighter = more change)"),
        ])
        if name == "coffee":
            with open(os.path.join(OUT, "coffee_protected.png"), "wb") as f:
                f.write(r.published_bytes)
            facts[name]["sample_image_id"] = r.image_id
    grid(rows).save(os.path.join(OUT, "how_it_looks.jpg"), quality=FIG_JPEG_Q)
    # 1:1 crop so the (lack of) visible change can be judged at full resolution
    img = pics["coffee"]; pub = cv2.imread(os.path.join(OUT, "coffee_protected.png"))
    y, x, s = 120, 180, 200
    grid([[tile(img[y:y + s, x:x + s], "original, 1:1 crop", w=s * 2),
           tile(pub[y:y + s, x:x + s], "protected, 1:1 crop", w=s * 2)]]
         ).save(os.path.join(OUT, "zoom_crop.png"))
    return facts


ATTACKS = [
    ("JPEG quality 75", B.jpeg(75)),
    ("JPEG quality 50", B.jpeg(50)),
    ("resized to 50%", B.resize(0.5)),
    ("blur sigma 1.0", B.blur(1.0)),
    ("screenshot sim", B.screenshot),
    ("social re-share sim", B.social),
    ("mirrored", lambda i: cv2.flip(i, 1)),
    ("crop 20%", B.crop_center(0.20)),
    ("rotate 10 deg", B.rotate(10)),
    ("crop 20% + rotate 5 + resize 0.6",          # known gap, shown on purpose
     lambda i: B.resize(0.6)(B.rotate(5)(B.crop_center(0.20)(i)))),
]


def _label(v: dict) -> tuple[str, tuple]:
    if not v.get("found"):
        return "not found", (170, 30, 30)
    if v["watermark_verified"]:
        how = "watermark" if v["route"] == "watermark" else "fingerprint + align"
        return f"PROVEN via {how}", (20, 120, 40)
    return "similar only (not proven)", (180, 110, 0)


def fig_survives(pics, owner) -> dict:
    """Protect one photo, attack it, and ask the verifier."""
    reg = R.Registry()
    r = pipeline.protect(pics["coffee"], DEMO_KEY, owner, reg)
    tiles, facts = [], {}
    for name, atk in ATTACKS:
        out = atk(r.image)
        v = pipeline.verify(out, DEMO_KEY, reg)
        ok = v.get("found") and v.get("watermark_verified") and v.get("image_id") == r.image_id
        lab, col = _label(v)
        facts[name] = {"result": lab, "correct_id": bool(ok)}
        tiles.append(tile(out, name, lab, col, w=240))
    v = pipeline.verify(pics["chelsea"], DEMO_KEY, reg)          # never registered
    lab, col = _label(v)
    lab = "no match (correct)" if not v.get("found") else lab
    facts["unrelated photo (control)"] = {"result": lab}
    tiles.append(tile(pics["chelsea"], "unrelated photo (control)", lab, (60, 60, 60), w=240))
    grid([tiles[i:i + 4] for i in range(0, len(tiles), 4)]).save(
        os.path.join(OUT, "survives_edits.jpg"), quality=FIG_JPEG_Q)
    return facts


def main():
    os.makedirs(OUT, exist_ok=True)
    pics = photos()
    owner, _ = R.generate_owner_keys()
    facts = {"how_it_looks": fig_how_it_looks(pics, owner),
             "survives_edits": fig_survives(pics, owner)}
    # the bundled sample really carries the demo watermark
    d = W.detect(cv2.imread(os.path.join(OUT, "coffee_protected.png")), DEMO_KEY)
    facts["sample_check"] = {"verified": d.verified, "image_id": d.image_id,
                             "false_accept_bound": d.false_accept}
    with open(os.path.join(OUT, "examples.json"), "w") as f:
        json.dump(facts, f, indent=2, default=str)
    print(json.dumps(facts, indent=2, default=str))


if __name__ == "__main__":
    main()
