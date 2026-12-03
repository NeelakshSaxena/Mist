"""
mist2.align - undo crop / rotation / perspective by registering a candidate
image against the owner's stored reference, then run the watermark detector.

Why here and not inside the watermark?  The finder already knows which
registered original a candidate is a suspected copy of (fingerprint hit), so
we can register the two with SIFT + RANSAC instead of spending watermark
capacity on a sync template.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import watermark as W

MIN_INLIERS = 18


def reference_thumbnail(wm_img: np.ndarray, side: int = W.CANON) -> np.ndarray:
    """Canonical-frame copy of the *watermarked* image, stored in the registry."""
    return cv2.resize(wm_img, (side, side), interpolation=cv2.INTER_AREA)


def register(candidate: np.ndarray, reference: np.ndarray):
    """Warp `candidate` into `reference` geometry.  Returns (warped, n_inliers) or (None, 0)."""
    sift = cv2.SIFT_create(nfeatures=3000)
    g1 = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, 0
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    good = []
    for pair in matcher.knnMatch(d1, d2, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return None, 0
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None, 0
    n_in = int(mask.sum())
    if n_in < MIN_INLIERS:
        return None, n_in
    h, w = reference.shape[:2]
    warped = cv2.warpPerspective(candidate, H, (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, n_in


def detect_aligned(candidate: np.ndarray, reference: np.ndarray, key: bytes):
    """Try direct detection first; fall back to registration against reference."""
    d = W.detect(candidate, key)
    if d.verified:
        return d, {"aligned": False, "inliers": None}
    warped, n_in = register(candidate, reference)
    if warped is None:
        return d, {"aligned": False, "inliers": n_in}
    d2 = W.detect(warped, key)
    best = d2 if (d2.verified, d2.score) > (d.verified, d.score) else d
    return best, {"aligned": True, "inliers": n_in}
