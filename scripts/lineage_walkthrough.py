"""AI lineage walkthrough on CPU, in a few seconds: `python -m scripts.lineage_walkthrough`.

Registers six sample photos, makes an "AI copy" of one of them, and shows what
Mist records and what `lineage.trace()` and `pipeline.verify()` answer for:

  A. the copy recorded and stamped by the generator, then re-shared (resize + JPEG 75),
  B. the same copy with no record and no stamp,
  C. a photo Mist never saw.

The "AI copy" here is a CPU stand-in for img2img (OpenCV stylisation plus a
colour shift), so the example runs anywhere. Real Stable Diffusion copies are in
the README figures and docs/assets/lineage/lineage_examples.json.

Writes docs/assets/lineage/walkthrough.txt (the printed output) and
docs/assets/lineage/walkthrough.jpg (the pictures)."""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stdout

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import lineage, pipeline, registry as R  # noqa: E402
from src.mist2.veil.keystore import Keyring  # noqa: E402

OUT = "docs/assets/lineage"


def photos() -> dict:
    from skimage import data
    pics = {"coffee": data.coffee(), "cat": data.chelsea(), "rocket": data.rocket(),
            "astronaut": data.astronaut(), "cells": data.immunohistochemistry(), "camera": data.camera()}
    out = {}
    for k, v in pics.items():
        v = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) if v.ndim == 2 else v[:, :, ::-1]
        out[k] = np.ascontiguousarray(cv2.resize(v, (512, int(512 * v.shape[0] / v.shape[1])),
                                                 interpolation=cv2.INTER_AREA))
    return out


def stand_in_ai_edit(img: np.ndarray) -> np.ndarray:
    """CPU stand-in for an img2img 'oil painting' edit: flattened texture, warmer colours."""
    x = cv2.stylization(img, sigma_s=60, sigma_r=0.45)
    hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + 6) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.25, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def reshare(img: np.ndarray) -> np.ndarray:
    """What a social site does: downscale to 80% and save as JPEG 75."""
    small = cv2.resize(img, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], 1)


def show_trace(t) -> dict:
    return {k: getattr(t, k) for k in ("found", "proven", "route", "image_id", "source_id", "chain",
                                       "method", "note")} | ({"score": round(t.score, 3)} if t.score is not None else {})


def show_verify(v: dict) -> dict:
    keep = ("verdict", "found", "image_id", "key_status", "matches_registered_image", "fingerprint_distance")
    return {k: v.get(k) for k in keep if k in v}


def label(img, text):
    out = cv2.resize(img, (384, int(384 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    bar = np.full((56, out.shape[1], 3), 255, np.uint8)
    for i, line in enumerate(text.split("\n")):
        cv2.putText(bar, line, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([out, bar])


def main(write: bool = True):
    ring = Keyring.generate()                # your watermark keys (passphrase-encrypted on disk in real use)
    owner, _ = R.generate_owner_keys()      # your signing key
    reg = R.Registry()
    pics = photos()
    prot = {name: pipeline.protect(img, ring, owner, reg) for name, img in pics.items()}
    ids = {name: r.image_id for name, r in prot.items()}
    src = "coffee"
    ai = stand_in_ai_edit(pics[src])
    found_b = reshare(ai)
    res = {"B": lineage.trace(found_b, ring, reg)}   # traced before A's record exists, so A cannot help it

    print("Registered photos (image IDs):", json.dumps(ids))
    print()
    print(f"A. The generator records its output: lineage.record_derivative(ai_image, source={src})")
    rec = lineage.record_derivative(ai, ids[src], ring, owner, reg, model="stand-in img2img",
                                    prompt="an oil painting, impressionist style")
    body = rec.record.body
    print("   signed record for the AI image:")
    for k in ("image_id", "derived_from", "model", "prompt_sha256", "note"):
        print(f"     {k}: {body.get(k)}")
    print(f"     signature: {rec.record.signature[:24]}... ({len(rec.record.signature) // 2} bytes, Ed25519)")
    print(f"   stamp costs {rec.psnr_total:.1f} dB PSNR")
    stamped = cv2.imdecode(np.frombuffer(rec.published_bytes, np.uint8), 1)
    found_a = reshare(stamped)
    print("   someone re-shares it (80% size, JPEG 75); you trace that copy:")
    res["A"] = lineage.trace(found_a, ring, reg)
    print("   lineage.trace ->", json.dumps(show_trace(res["A"])))
    print()
    print("B. The same AI copy, but nothing was recorded or stamped; re-shared the same way\n"
          "   (traced against the six photos only, before A's record was added)")
    print("   lineage.trace ->", json.dumps(show_trace(res["B"])))
    print()
    print("C. A photo Mist never registered, re-shared the same way")
    from skimage import data
    other = data.stereo_motorcycle()[0][:, :, ::-1]
    other = np.ascontiguousarray(cv2.resize(other, (512, int(512 * other.shape[0] / other.shape[1]))))
    res["C"] = lineage.trace(reshare(other), ring, reg)
    print("   lineage.trace ->", json.dumps(show_trace(res["C"])))
    print()
    print("D. The registered coffee photo itself, re-shared: the ordinary check")
    own = reshare(cv2.imdecode(np.frombuffer(prot[src].published_bytes, np.uint8), 1))
    res["D"] = pipeline.verify(own, ring, reg)
    print("   pipeline.verify ->", json.dumps(show_verify(res["D"])))

    if write:
        def verdict(t):
            if not t.found:
                return "not found"
            return ("PROVEN: " if t.proven else "likely: ") + f"photo #{t.source_id}"
        strip = [label(pics[src], f"registered photo #{ids[src]}\n(coffee)"),
                 label(found_a, f"A: stand-in AI copy, stamped\n{verdict(res['A'])}"),
                 label(found_b, f"B: same copy, no stamp\n{verdict(res['B'])}"),
                 label(reshare(other), f"C: never registered\n{verdict(res['C'])}")]
        h = max(x.shape[0] for x in strip)
        strip = [np.vstack([x, np.full((h - x.shape[0], x.shape[1], 3), 255, np.uint8)]) for x in strip]
        os.makedirs(OUT, exist_ok=True)
        cv2.imwrite(os.path.join(OUT, "walkthrough.jpg"), np.hstack(strip), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return res


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text, end="")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "walkthrough.txt"), "w").write(text)
