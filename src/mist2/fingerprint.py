"""
mist2.fingerprint - perceptual fingerprint + Hamming index.

A cryptographic hash (SHA-256) changes completely if one pixel changes, so it
can only find *byte-identical* files.  To find re-encoded / resized / lightly
edited copies you need a *perceptual* hash: similar images -> similar bits.

phash256: 64x64 grayscale -> 2-D DCT -> 16x16 lowest frequencies (DC removed)
-> threshold at the median -> 256 bits.  Compare with Hamming distance.

Known limit: global DCT hashes do not survive heavy crops or rotation.  The
`Fingerprinter` interface is deliberately small so a learned copy-detection
descriptor (SSCD, DINOv2) can replace it; registry + finder do not care.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.fft import dctn

HASH_BITS = 256
HASH_BYTES = HASH_BITS // 8
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash256(img_bgr: np.ndarray) -> bytes:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    d = dctn(g, norm="ortho")[:16, :16].copy()
    flat = d.reshape(-1)
    flat[0] = np.median(flat[1:])          # DC carries brightness only
    bits = (flat > np.median(flat)).astype(np.uint8)
    return bytes(np.packbits(bits))


def hamming(a: bytes, b: bytes) -> int:
    x = np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)
    return int(_POP[x].sum())


def multi_view_hashes(img_bgr: np.ndarray) -> list[bytes]:
    """Hashes of the full image plus crop windows and small rotations.

    Registered alongside the main hash so cropped / rotated copies of the
    image land close to *some* registered view.  1 + 45 crops + 6 rotations.
    """
    h, w = img_bgr.shape[:2]
    views = [img_bgr]
    for frac in (0.9, 0.8, 0.7, 0.6, 0.5):
        ch, cw = int(h * frac), int(w * frac)
        for oy in (0.0, 0.5, 1.0):
            for ox in (0.0, 0.5, 1.0):
                y0, x0 = int((h - ch) * oy), int((w - cw) * ox)
                views.append(img_bgr[y0:y0 + ch, x0:x0 + cw])
    for deg in (-15, -8, -3, 3, 8, 15):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        views.append(cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT))
    return [phash256(v) for v in views]


def dihedral_variants(img_bgr: np.ndarray):
    """Query-side: the 8 flips/rotations, so mirrored/rotated-90 copies match."""
    for k in range(4):
        r = np.rot90(img_bgr, k)
        yield np.ascontiguousarray(r)
        yield np.ascontiguousarray(r[:, ::-1])


class HashIndex:
    """In-memory brute-force Hamming index (fine to ~10^6 images; use
    multi-index hashing / FAISS binary indexes beyond that)."""

    def __init__(self):
        self._ids: list[int] = []
        self._mat = np.zeros((64, HASH_BYTES), dtype=np.uint8)   # capacity grows by doubling
        self._n = 0

    def __len__(self):
        return self._n

    def add(self, key: int, h: bytes) -> None:
        # Amortised O(1): the old np.vstack copied the whole matrix on every add,
        # so loading n records took O(n^2) time.
        if self._n == len(self._mat):
            grown = np.zeros((2 * len(self._mat), HASH_BYTES), dtype=np.uint8)
            grown[:self._n] = self._mat
            self._mat = grown
        self._mat[self._n] = np.frombuffer(h, np.uint8)
        self._ids.append(key)
        self._n += 1

    def search(self, h: bytes, max_dist: int = 64):
        if not self._n:
            return []
        x = self._mat[:self._n] ^ np.frombuffer(h, np.uint8)[None]
        dist = _POP[x].sum(axis=1)
        hits = np.nonzero(dist <= max_dist)[0]
        return sorted(((self._ids[i], int(dist[i])) for i in hits), key=lambda t: t[1])
