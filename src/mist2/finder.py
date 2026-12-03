"""
mist2.finder - check candidate images (from a crawl, a reverse-image-search
API, a folder, or a URL list) against the registry.

Two independent routes, both cheap:
  1. Watermark route : run the calibrated detector directly (~4 ms/image).
                       Verified => authentic ID (keyed MAC), survives JPEG/
                       resize/blur/noise/screenshots.
  2. Fingerprint route: perceptual hash lookup -> registered original ->
                       SIFT alignment -> watermark detection on the aligned
                       copy.  Recovers cropped / rotated / perspective copies.

Where candidates come from is deliberately pluggable (see iter_folder /
iter_urls).  Mist does not ship a web crawler; feed it URLs from your own
crawler, Common Crawl, or a reverse-image-search provider you are licensed to use.
"""
from __future__ import annotations

import glob
import os
import urllib.request
from dataclasses import dataclass
from typing import Iterable, Iterator

import cv2
import numpy as np

from . import align
from . import watermark as W
from .registry import Registry, Record


@dataclass
class Finding:
    source: str
    route: str                 # "watermark" | "fingerprint+align" | "fingerprint-only"
    image_id: int | None
    owner_pub: str | None
    verified: bool             # watermark MAC verified (strong proof)
    hamming: int | None        # fingerprint distance if a fingerprint hit
    presence_p: float
    false_accept: float
    note: str = ""


def iter_folder(path: str) -> Iterator[tuple[str, np.ndarray]]:
    for f in sorted(glob.glob(os.path.join(path, "**", "*"), recursive=True)):
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
            im = cv2.imread(f)
            if im is not None:
                yield f, im


def iter_urls(urls: Iterable[str], timeout: float = 10.0,
              max_bytes: int = 25_000_000) -> Iterator[tuple[str, np.ndarray]]:
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "mist-finder/2"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read(max_bytes)
            im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            if im is not None:
                yield u, im
        except Exception:
            continue


def check_image(source: str, img: np.ndarray, reg: Registry, key: bytes,
                max_hamming: int = 64) -> Finding | None:
    from . import fingerprint as FP
    # Route 1: direct watermark read (also on mirrored / 90-degree variants:
    # 8 hypotheses -> false-accept bound is multiplied accordingly).
    d = W.detect(img, key)
    n_hyp = 1
    if not d.verified:
        for v in list(FP.dihedral_variants(img))[1:]:
            n_hyp += 1
            dv = W.detect(v, key)
            if dv.verified:
                d = dv
                break
    if d.verified:
        rec = reg.get(d.image_id)
        return Finding(source, "watermark", d.image_id,
                       rec.body["owner_pub"] if rec else None, True, None,
                       d.presence_p, min(1.0, d.false_accept * n_hyp),
                       "" if rec else "ID verified by key but not in this registry")

    # Route 2: fingerprint -> align -> detect
    for rec, dist in reg.search(img, max_hamming):
        ref = reg.reference(rec.image_id)
        if ref is not None:
            for v in FP.dihedral_variants(img):
                d2, info = align.detect_aligned(v, ref, key)
                if d2.verified and d2.image_id == rec.image_id:
                    return Finding(source, "fingerprint+align", rec.image_id,
                                   rec.body["owner_pub"], True, dist,
                                   d2.presence_p, d2.false_accept * 8,
                                   f"aligned={info['aligned']} inliers={info['inliers']}")
        return Finding(source, "fingerprint-only", rec.image_id, rec.body["owner_pub"],
                       False, dist, d.presence_p, 1.0,
                       "visually similar to a registered image; watermark not confirmed "
                       "(possible re-creation, heavy edit, or false match)")
    return None


def scan(candidates: Iterable[tuple[str, np.ndarray]], reg: Registry, key: bytes,
         max_hamming: int = 64) -> list[Finding]:
    out = []
    for src, im in candidates:
        f = check_image(src, im, reg, key, max_hamming)
        if f is not None:
            out.append(f)
    return out
