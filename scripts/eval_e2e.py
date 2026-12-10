"""End-to-end test of Mist as a user runs it: protect photos into a registry, let them
travel the way photos do (social media, screenshots, filters, crops, captions, AI edits),
then ask `lineage.trace()` where each copy came from. Nothing is tuned here: it measures
the code on main with its defaults (pHash cut-off 25 bits).

Run on Modal through scripts/modal_e2e.py.

Sources     100 fresh public photos, protected with `pipeline.protect` (default settings,
            no VAE cloak)
Registries  500 photos (the 100 sources + 400 others) and 5,000 photos (the same 500 +
            4,500 more), all protected the same way, so the effect of a 10x larger
            registry on wrong matches shows
Queries     each source after every condition below; 2,000 fresh unrelated photos (never
            registered), each once after an everyday edit and once after an AI edit, to count
            wrong matches
Outcome     proven (watermark verified, right photo), linked (fingerprint, right photo),
            wrong (any wrong photo), missed (nothing found)
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

N_SOURCES = 100
N_SMALL, N_LARGE = 500, 5000
N_NEG = 2000
KEY = b"mist-e2e-test-key-not-secret-0001"
SEED_SRC, SEED_NEG = 120_000, 130_000
AI_PROMPT = "photo"
AI_CONDS = (("sd15", 0.3), ("sd15", 0.5), ("sd15", 0.7), ("sdxl-turbo", 0.5), ("sdxl-turbo", 0.7))


# ───────────────────────────── everyday edits (CPU) ─────────────────────────

def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def resize(img, f):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def crop(img, frac, oy=.5, ox=.5):
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y0, x0 = int((h - ch) * oy), int((w - cw) * ox)
    return img[y0:y0 + ch, x0:x0 + cw].copy()


def warm_filter(img):
    """An Instagram-style look: warmer, more saturated, darker corners."""
    f = img.astype(np.float32)
    f[..., 2] = f[..., 2] * 1.08 + 10
    f[..., 0] = f[..., 0] * 0.90
    hsv = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.3, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2) / math.sqrt(2)
    return np.clip(out * (1 - 0.35 * r ** 2)[..., None], 0, 255).astype(np.uint8)


def screenshot(img):
    """A phone screenshot of the photo in an app: 1.5x scale, status bar, app bars, margins."""
    big = resize(img, 1.5)
    h, w = big.shape[:2]
    canvas = np.full((h + 300, w + 60, 3), 250, np.uint8)
    canvas[:70] = 30
    canvas[70:150] = 245
    cv2.putText(canvas, "9:41", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.putText(canvas, "photos_daily", (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    canvas[150:150 + h, 30:30 + w] = big
    cv2.putText(canvas, "Liked by 1,204 others", (30, 150 + h + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (20, 20, 20), 2)
    return canvas


def text_overlay(img):
    out = img.copy()
    h, w = out.shape[:2]
    cv2.putText(out, "WHEN THE WEEKEND", (int(w * .06), int(h * .12)), cv2.FONT_HERSHEY_DUPLEX, w / 520,
                (255, 255, 255), max(2, w // 170))
    out[int(h * .84):] = (out[int(h * .84):] * 0.25).astype(np.uint8)
    cv2.putText(out, "finally arrives #mood", (int(w * .05), int(h * .94)), cv2.FONT_HERSHEY_SIMPLEX, w / 700,
                (255, 255, 255), max(1, w // 260))
    return out


def rotate(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.12)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def reshared_3x(img):
    out = jpeg(img, 80)
    out = jpeg(resize(out, 0.85), 70)
    return jpeg(resize(out, 0.9), 75)


EDITS = {
    "as_is": lambda i: i,
    "social_1080_jpeg80": lambda i: jpeg(cv2.resize(i, (1080, 1080), interpolation=cv2.INTER_CUBIC), 80),
    "messenger_0.75x_jpeg60": lambda i: jpeg(resize(i, 0.75), 60),
    "reshared_3x": reshared_3x,
    "screenshot": screenshot,
    "warm_filter_jpeg85": lambda i: jpeg(warm_filter(i), 85),
    "grayscale": lambda i: cv2.cvtColor(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR),
    "brighter_contrast": lambda i: cv2.convertScaleAbs(i, alpha=1.15, beta=25),
    "hue_shift": lambda i: cv2.cvtColor(
        ((cv2.cvtColor(i, cv2.COLOR_BGR2HSV).astype(np.int16) + [12, 0, 0]) % [180, 256, 256]).astype(np.uint8),
        cv2.COLOR_HSV2BGR),
    "crop_10pct": lambda i: crop(i, 0.9),
    "crop_25pct_corner": lambda i: crop(i, 0.75, 0, 0),
    "crop_50pct": lambda i: crop(i, 0.5),
    "text_overlay": text_overlay,
    "mirror": lambda i: cv2.flip(i, 1),
    "rotate_5deg": lambda i: rotate(i, 5),
    "combo_mirror_crop_filter_jpeg70": lambda i: jpeg(resize(warm_filter(crop(cv2.flip(i, 1), 0.85)), 0.75), 70),
}


def ai_name(c):
    return f"ai_{c[0]}@{c[1]}"


CONDS = list(EDITS) + [ai_name(c) for c in AI_CONDS]


# ───────────────────────────── query plan ───────────────────────────────────

def queries():
    """(who, index, condition) for every query; AI ones are made on the GPU first."""
    q = [("src", j, c) for c in CONDS for j in range(N_SOURCES)]
    names = list(EDITS)
    for k in range(N_NEG):
        q.append(("neg", k, names[k % len(names)]))
        q.append(("neg", k, ai_name(AI_CONDS[k % len(AI_CONDS)])))
    return q


def ai_jobs():
    """(who, index, (model, strength), seed) for every AI edit."""
    jobs = [("src", j, c, SEED_SRC + j) for c in AI_CONDS for j in range(N_SOURCES)]
    jobs += [("neg", k, AI_CONDS[k % len(AI_CONDS)], SEED_NEG + k) for k in range(N_NEG)]
    return jobs


def trace_one(img, reg):
    from src.mist2 import lineage as L
    t0 = time.time()
    t = L.trace(img, KEY, reg)
    return {"found": bool(t.found), "proven": bool(t.proven), "route": t.route,
            "source": t.source_id, "score": None if t.score is None else float(t.score),
            "s": round(time.time() - t0, 3)}


# ───────────────────────────── analysis (CPU) ───────────────────────────────

def upper95(k, n):
    from scripts.eval_phash_cutoff import upper95 as u
    return u(k, n)


def outcome(r, truth):
    if not r["found"]:
        return "missed"
    if r["source"] != truth:
        return "wrong"
    return "proven" if r["proven"] else "linked"


def analyze(qs, results, src_ids):
    """qs: the query plan; results: {"small": [...], "large": [...]} aligned with qs;
    src_ids[j]: image id that source j was registered under."""
    out = {"sources": {}, "negatives": {}, "speed": {}}
    for size, res in results.items():
        cells = {}
        for (who, j, c), r in zip(qs, res):
            if who == "src":
                cc = cells.setdefault(c, {"proven": 0, "linked": 0, "wrong": 0, "missed": 0, "n": 0})
                cc[outcome(r, src_ids[j])] += 1
                cc["n"] += 1
        out["sources"][size] = cells
        neg = [(c, r) for (who, _, c), r in zip(qs, res) if who == "neg"]
        bad = [{"cond": c, "proven": r["proven"], "route": r["route"], "score": r["score"]}
               for c, r in neg if r["found"]]
        out["negatives"][size] = {
            "queries": len(neg), "wrong": len(bad), "wrong_upper95": upper95(len(bad), len(neg)),
            "wrong_proven": sum(b["proven"] for b in bad),
            "wrong_ai": sum(b["cond"].startswith("ai_") for b in bad),
            "wrong_everyday": sum(not b["cond"].startswith("ai_") for b in bad),
            "cases": bad}
        secs = [r["s"] for r in res]
        out["speed"][size] = {"median_s": float(np.median(secs)), "p95_s": float(np.percentile(secs, 95))}
    return out


def report_md(A, meta) -> str:
    sizes = list(A["sources"])
    lab = {"small": f"{N_SMALL} registered", "large": f"{N_LARGE} registered"}
    L_ = ["# Mist end to end: protect, share, trace", "", f"{meta['date']}. {meta.get('note', '')}", "",
          f"{N_SOURCES} photos were protected with `pipeline.protect` and registered, then copied the ways "
          "listed below and traced with `lineage.trace()` on main (defaults, pHash cut-off 25 bits). "
          "**Proven** = Mist's watermark read and verified, right photo. **Linked** = fingerprint match, "
          "right photo (evidence, not proof). **Wrong** = named another photo. **Missed** = found nothing.", "",
          "## Your photos (100 per row)", "",
          "| copy | " + " | ".join(f"{lab[s]}: proven / linked / wrong / missed" for s in sizes) + " |",
          "|---|" + "---|" * len(sizes)]
    for c in CONDS:
        row = []
        for s in sizes:
            x = A["sources"][s].get(c)
            row.append(f"{x['proven']} / {x['linked']} / {x['wrong']} / {x['missed']}" if x else "-")
        L_.append(f"| {c} | " + " | ".join(row) + " |")
    L_ += ["", f"## Wrong matches on {N_NEG:,} unrelated photos (never registered)", "",
           "Each photo was queried once after an everyday edit and once after an AI edit.", "",
           "| registry | queries | wrong matches | of which by watermark | after AI edit | after everyday edit "
           "| 95% upper bound per 1,000 |", "|---|---|---|---|---|---|---|"]
    for s in sizes:
        n = A["negatives"][s]
        L_.append(f"| {lab[s]} | {n['queries']} | {n['wrong']} | {n['wrong_proven']} | {n['wrong_ai']} | "
                  f"{n['wrong_everyday']} | {n['wrong_upper95'] * 1e3:.2f} |")
    L_ += ["", "## Speed", "", "| registry | trace() median | 95th percentile | opening the registry file |",
           "|---|---|---|---|"]
    for s in sizes:
        sp = A["speed"][s]
        L_.append(f"| {lab[s]} | {sp['median_s']:.2f} s | {sp['p95_s']:.2f} s | {meta['open_s'][s]:.0f} s |")
    L_ += ["", "## Setup", ""] + [f"- {x}" for x in meta["setup_lines"]] + [f"- {meta['cost']}", ""]
    return "\n".join(L_)
