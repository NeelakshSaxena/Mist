"""
mist2.watermark - short-payload, spread-spectrum image watermark.

Design (fixes for the problems found in the v1 review)
------------------------------------------------------
* Short payload: 40-bit image ID + 24-bit keyed MAC tag + 4 RS parity bytes
  = 96 coded bits.  The Ed25519 signature lives in the registry, not in pixels.
* Spread spectrum: every coded bit is spread over hundreds of (block, coeff)
  samples with a key-derived +/-1 chip sequence and detected by correlation.
  This is far more robust to JPEG / blur / noise than a +/-delta QIM pair.
* Canonical frame: the pattern is defined on a 512x512 resize of the image and
  the residual is resized back, so uniform rescaling of the whole image
  (e.g. a 4000px original posted as 1080px) is handled by resizing the suspect
  image to the canonical frame before detection.
* Calibrated detection: decoding is accepted only if the keyed MAC verifies
  (false-accept 2^-24 per hypothesis), and a chi-square presence p-value is
  reported even when the ID cannot be read.
* Soft decoding: RS decoding retries with the least-confident bytes erased.

Not handled: cropping that changes the aspect ratio, rotation, perspective.
(`detect(..., search_shift=True)` recovers small translations only.)
"""
from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import reedsolo
from scipy.fft import dctn, idctn
from scipy.stats import chi2

CANON = 512                      # canonical frame (square)
BLK = 8
ID_BYTES = 5                     # 40-bit image id
TAG_BYTES = 3                    # 24-bit keyed MAC
PARITY = 4                       # RS parity bytes (corrects 2 byte errors)
MSG_BYTES = ID_BYTES + TAG_BYTES
CODE_BYTES = MSG_BYTES + PARITY  # 12
NBITS = CODE_BYTES * 8           # 96

# Mid/low-frequency DCT positions: below the JPEG zero-out zone, above DC.
COEFS = [(0, 2), (2, 0), (1, 1), (1, 2), (2, 1), (0, 3), (3, 0), (2, 2),
         (1, 3), (3, 1), (0, 4), (4, 0)]
K = len(COEFS)

DEFAULT_STRENGTH = 4.0           # DCT-domain amplitude (orthonormal units)

_rs = reedsolo.RSCodec(PARITY)


# ───────────────────────────── keys & payload ───────────────────────────────

def _prng(key: bytes, label: bytes) -> np.random.Generator:
    d = hmac.new(key, b"mist2/" + label, hashlib.sha256).digest()
    return np.random.default_rng(np.frombuffer(d, dtype=np.uint32))


def make_tag(key: bytes, image_id: int) -> bytes:
    msg = image_id.to_bytes(ID_BYTES, "big")
    return hmac.new(key, b"mist2/tag" + msg, hashlib.sha256).digest()[:TAG_BYTES]


def encode_payload(key: bytes, image_id: int) -> np.ndarray:
    if not 0 <= image_id < 2 ** (8 * ID_BYTES):
        raise ValueError("image_id must fit in 40 bits")
    msg = image_id.to_bytes(ID_BYTES, "big") + make_tag(key, image_id)
    code = bytes(_rs.encode(msg))
    return np.unpackbits(np.frombuffer(code, dtype=np.uint8)).astype(np.int8)


def _layout(key: bytes, nblocks: int):
    """chips (nblocks,K) in {-1,+1}; bit_idx (nblocks,K) in [0,NBITS)."""
    rng = _prng(key, b"layout")
    chips = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(nblocks, K))
    assign = np.arange(nblocks * K) % NBITS
    rng.shuffle(assign)
    return chips, assign.reshape(nblocks, K)


# ───────────────────────────── block DCT helpers ────────────────────────────

def _luma(img_bgr: np.ndarray) -> np.ndarray:
    b, g, r = [img_bgr[..., i].astype(np.float32) for i in range(3)]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _to_canon(y: np.ndarray) -> np.ndarray:
    h, w = y.shape
    interp = cv2.INTER_AREA if (h > CANON or w > CANON) else cv2.INTER_CUBIC
    return cv2.resize(y, (CANON, CANON), interpolation=interp)


def _blocks(y: np.ndarray) -> np.ndarray:
    n = y.shape[0] // BLK
    b = y[: n * BLK, : n * BLK].reshape(n, BLK, n, BLK).transpose(0, 2, 1, 3)
    return dctn(b, axes=(2, 3), norm="ortho")          # (n, n, 8, 8)


def _unblocks(c: np.ndarray) -> np.ndarray:
    n = c.shape[0]
    b = idctn(c, axes=(2, 3), norm="ortho")
    return b.transpose(0, 2, 1, 3).reshape(n * BLK, n * BLK)


def _block_activity(c: np.ndarray) -> np.ndarray:
    """sqrt(AC energy) of each block, (n, n)."""
    e = (c ** 2).sum(axis=(2, 3)) - c[:, :, 0, 0] ** 2
    return np.sqrt(np.maximum(e, 0.0) / 63.0)


# ───────────────────────────── embedding ────────────────────────────────────

def embed(img_bgr: np.ndarray, key: bytes, image_id: int,
          strength: float = DEFAULT_STRENGTH) -> np.ndarray:
    """Return a watermarked copy of `img_bgr` (uint8 BGR)."""
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("expected BGR image")
    h, w = img_bgr.shape[:2]
    yc = _to_canon(_luma(img_bgr))
    c = _blocks(yc)
    n = c.shape[0]
    chips, bit_idx = _layout(key, n * n)
    bits = encode_payload(key, image_id).astype(np.float32) * 2 - 1     # +/-1
    sym = (chips * bits[bit_idx])                                       # (nb, K)

    # Perceptual masking: stronger in textured blocks, weaker in flat ones.
    act = _block_activity(c).reshape(-1, 1)
    gain = np.clip(0.55 + act / 14.0, 0.55, 1.9).astype(np.float32)

    cc = c.reshape(n * n, BLK, BLK).copy()
    for j, (u, v) in enumerate(COEFS):
        cc[:, u, v] += strength * gain[:, 0] * sym[:, j]
    resid_c = _unblocks(cc.reshape(n, n, BLK, BLK)) - _unblocks(c)

    interp = cv2.INTER_CUBIC
    resid = cv2.resize(resid_c.astype(np.float32), (w, h), interpolation=interp)
    out = img_bgr.astype(np.float32) + resid[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ───────────────────────────── detection ────────────────────────────────────

@dataclass
class Detection:
    verified: bool                 # MAC tag verified -> ID is authentic
    image_id: int | None
    presence_p: float              # chi-square p-value for "a watermark exists"
    score: float                   # -log10(presence_p), the ROC statistic
    n_errors: int                  # RS byte errors corrected (-1 if not decoded)
    false_accept: float            # upper bound on P(false verify | no mark)
    shift: tuple[int, int] = (0, 0)
    bit_z: np.ndarray = field(default=None, repr=False)

    def as_dict(self) -> dict:
        return {"verified": self.verified, "image_id": self.image_id,
                "presence_p": self.presence_p, "score": self.score,
                "rs_errors": self.n_errors, "false_accept": self.false_accept,
                "shift": self.shift}


def _bit_statistics(yc: np.ndarray, key: bytes) -> np.ndarray:
    """Standardised correlation z_b for every coded bit (len NBITS)."""
    c = _blocks(yc)
    n = c.shape[0]
    chips, bit_idx = _layout(key, n * n)
    act = _block_activity(c).reshape(-1)
    x = np.stack([c[:, :, u, v].reshape(-1) for (u, v) in COEFS], axis=1)
    # Down-weight blocks with a lot of host energy (they are the noise).
    wgt = 1.0 / (act + 4.0)
    x = x * wgt[:, None]
    prod = x * chips
    num = np.bincount(bit_idx.reshape(-1), weights=prod.reshape(-1),
                      minlength=NBITS)
    cnt = np.bincount(bit_idx.reshape(-1), minlength=NBITS).astype(np.float64)
    sd = np.sqrt((prod ** 2).mean())
    return (num / (sd * np.sqrt(cnt))).astype(np.float64)


def _decode(z: np.ndarray, key: bytes):
    """Soft RS decode with erasures; returns (image_id, n_errors, tries) or None."""
    hard = (z > 0).astype(np.uint8)
    code = bytes(np.packbits(hard))
    conf = np.abs(z).reshape(CODE_BYTES, 8).sum(axis=1)
    order = np.argsort(conf)                       # least confident first
    tries = 0
    for n_erase in range(0, PARITY + 1):
        erase = sorted(int(i) for i in order[:n_erase])
        tries += 1
        try:
            msg, _, errata = _rs.decode(code, erase_pos=erase)
        except reedsolo.ReedSolomonError:
            continue
        msg = bytes(msg)
        image_id = int.from_bytes(msg[:ID_BYTES], "big")
        if hmac.compare_digest(msg[ID_BYTES:], make_tag(key, image_id)):
            return image_id, len(errata), tries
    return None


def _presence_p(z: np.ndarray) -> float:
    return float(chi2.sf(float((z ** 2).sum()), df=NBITS))


def detect(img_bgr: np.ndarray, key: bytes, search_shift: bool = False) -> Detection:
    """Detect and decode a mist2 watermark.  `key` is the secret embed key."""
    yc = _to_canon(_luma(img_bgr))
    shifts = [(0, 0)]
    if search_shift:
        shifts += [(dx, dy) for dy in range(BLK) for dx in range(BLK) if (dx, dy) != (0, 0)]

    best = None
    hyp = 0
    for dx, dy in shifts:
        ys = yc[dy:, dx:]
        m = (min(ys.shape) // BLK) * BLK
        ys = ys[:m, :m]
        if m != CANON:  # shifted frames are smaller: pad back with edge replicate
            ys = np.pad(ys, ((0, CANON - m), (0, CANON - m)), mode="edge")
        z = _bit_statistics(ys, key)
        hyp += 1
        dec = _decode(z, key)
        p = _presence_p(z)
        cand = (dec is not None, -p, dx, dy, z, dec)
        if best is None or cand[:2] > best[:2]:
            best = cand
        if dec is not None:
            break

    ok, negp, dx, dy, z, dec = best
    p = -negp
    # Verification false-accept bound: 2^-24 per tag check, <= (PARITY+1) checks
    # per hypothesis, `hyp` hypotheses.
    fa = min(1.0, hyp * (PARITY + 1) * 2.0 ** (-8 * TAG_BYTES))
    return Detection(
        verified=ok,
        image_id=dec[0] if dec else None,
        presence_p=p,
        score=float(min(300.0, -math.log10(max(p, 1e-300)))),
        n_errors=dec[1] if dec else -1,
        false_accept=fa,
        shift=(dx, dy),
        bit_z=z,
    )


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
