"""AI lineage test: can Mist tell which registered photo an AI-generated image came from?

Run on a GPU through scripts/modal_lineage_eval.py. What it measures:

Setup (Unsplash Lite photos, 512 x 512 centre crops)
    sources      60 photos, protected with Mist (watermark + registry), then given to the AI
    distractors 440 more registered photos (the registry holds 500)
    AI negatives 60 unregistered photos put through the same AI edits (hard negatives)
    plain negatives 100 unregistered photos, untouched

AI edits
    SD 1.5 img2img, strengths 0.3 / 0.5 / 0.7 / 0.9, prompts "photo" and "oil painting"
    SDXL-Turbo img2img, strength 0.5, same two prompts (a different model family)
    then each output as is, after JPEG 75, and after a "re-share" (centre crop 80%,
    0.5x downscale, JPEG 75)

Route B (embedding, no cooperation): for pHash (Mist's current finder), CLIP ViT-L/14,
DINOv2-base and CLIP+DINOv2, the nearest of the 500 registered images and its cosine.
    top-1        the nearest registered image is the true source
    linked       top-1 correct AND cosine >= threshold
    threshold    the highest score any negative reached in the calibration half
                 (negatives with even index); false links are then counted on the
                 other half, which the threshold never saw

Route A (stamp, needs the generator to cooperate): the SD 1.5 @ 0.5 "photo" outputs are
recorded with lineage.record_derivative(), then shared as is / JPEG 75 / re-share /
regenerated once more by SD 1.5 @ 0.3, and traced end to end with lineage.trace().
"""
from __future__ import annotations

import math
import os
import time

import cv2
import numpy as np

SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SDXL_TURBO = "stabilityai/sdxl-turbo"
PROMPTS = {"photo": "a high quality photograph", "oil": "an oil painting, impressionist style"}
SD_STRENGTHS = (0.3, 0.5, 0.7, 0.9)
SD_STEPS, SD_CFG = 25, 7.5
POSTS = ("none", "jpeg75", "reshare")
SPLITS = {"sources": 60, "distractors": 440, "ai_negatives": 60, "plain_negatives": 100}
KEY = b"mist-lineage-eval-key-not-secret"


# ───────────────────────────── images ───────────────────────────────────────

def square512(img):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_AREA)


def jpeg(img, q=75):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def reshare(img):
    h, w = img.shape[:2]
    c = img[int(h * .1):int(h * .9), int(w * .1):int(w * .9)]
    return jpeg(cv2.resize(c, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 75)


POST_FN = {"none": lambda i: i, "jpeg75": jpeg, "reshare": reshare}


def fetch_unsplash(dst: str, n: int, workers: int = 16) -> list[str]:
    """Download n Unsplash Lite photos (research use; never redistributed) as 512 crops."""
    import random
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    os.makedirs(dst, exist_ok=True)
    have = sorted(f for f in os.listdir(dst) if f.endswith(".png"))
    if len(have) >= n:
        return [os.path.join(dst, f) for f in have[:n]]
    p = hf_hub_download("1aurent/unsplash-lite", "data/train-00000-of-00003.parquet", repo_type="dataset")
    rows = pq.read_table(p, columns=["photo"]).column("photo").to_pylist()
    rows = [r for r in rows if r.get("width") and r.get("height")
            and max(r["width"], r["height"]) / min(r["width"], r["height"]) < 1.8]
    random.Random(1).shuffle(rows)

    def get(r):
        out = os.path.join(dst, f"{r['id']}.png")
        if os.path.exists(out):
            return out
        try:
            data = urllib.request.urlopen(r["image_url"] + "?w=640&fm=jpg&q=92", timeout=30).read()
            im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            if im is None:
                return None
            cv2.imwrite(out, square512(im))
            return out
        except Exception:  # noqa: BLE001
            return None

    got = []
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(rows), 2 * workers):
            got += [g for g in ex.map(get, rows[i:i + 2 * workers]) if g]
            if len(got) >= n:
                break
    print(f"photos ready: {len(got)}", flush=True)
    return sorted(got)[:n]


# ───────────────────────────── generators ───────────────────────────────────

class Generators:
    def __init__(self, device="cuda"):
        import torch
        from diffusers import AutoPipelineForImage2Image, StableDiffusionImg2ImgPipeline
        self.torch = torch
        self.sd = StableDiffusionImg2ImgPipeline.from_pretrained(
            SD15, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to(device)
        self.sd.set_progress_bar_config(disable=True)
        self.turbo = AutoPipelineForImage2Image.from_pretrained(
            SDXL_TURBO, torch_dtype=torch.float16, variant="fp16").to(device)
        self.turbo.set_progress_bar_config(disable=True)

    @staticmethod
    def _pil(imgs):
        from PIL import Image
        return [Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)) for i in imgs]

    @staticmethod
    def _bgr(pils):
        return [cv2.cvtColor(np.asarray(p.convert("RGB")), cv2.COLOR_RGB2BGR) for p in pils]

    def run(self, model, imgs, strength, prompt, seed0=0, batch=8):
        out = []
        for i in range(0, len(imgs), batch):
            chunk = imgs[i:i + batch]
            gens = [self.torch.Generator("cuda").manual_seed(seed0 + i + j) for j in range(len(chunk))]
            if model == "sd15":
                res = self.sd([prompt] * len(chunk), image=self._pil(chunk), strength=strength,
                              num_inference_steps=SD_STEPS, guidance_scale=SD_CFG, generator=gens)
            else:   # sdxl-turbo: steps * strength must be >= 1
                res = self.turbo([prompt] * len(chunk), image=self._pil(chunk), strength=strength,
                                 num_inference_steps=max(2, math.ceil(1 / strength)),
                                 guidance_scale=0.0, generator=gens)
            out += [cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA) for x in self._bgr(res.images)]
        return out


def conditions():
    c = [("sd15", s, p) for s in SD_STRENGTHS for p in PROMPTS]
    c += [("sdxl-turbo", 0.5, p) for p in PROMPTS]
    return c


def cond_name(c):
    return f"{c[0]}@{c[1]}/{c[2]}"


# ───────────────────────────── stats ────────────────────────────────────────

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


class PHashMultiView:
    """Mist's current finder fingerprint: query (8 dihedral variants) vs 52 registered
    views per image; score = 1 - 2 * min_hamming / 256 (cosine-equivalent)."""
    name = "phash"

    def __init__(self, reg_imgs):
        from src.mist2 import fingerprint as FP
        self.FP = FP
        views = [FP.multi_view_hashes(im) for im in reg_imgs]
        self.owner = np.concatenate([[i] * len(v) for i, v in enumerate(views)])
        self.mat = np.stack([np.frombuffer(h, np.uint8) for v in views for h in v])
        self.n = len(reg_imgs)

    def top1(self, imgs):
        out = []
        for im in imgs:
            d = np.full(self.n, 999)
            for v in self.FP.dihedral_variants(im):
                x = self.FP._POP[self.mat ^ np.frombuffer(self.FP.phash256(v), np.uint8)[None]].sum(1)
                np.minimum.at(d, self.owner, x)
            k = int(d.argmin())
            out.append((k, 1 - 2 * int(d[k]) / 256))
        return out


# ───────────────────────────── main test ────────────────────────────────────

def run(photo_paths: list[str], device="cuda") -> dict:
    import torch
    from src.mist2 import lineage as L, pipeline, registry as R, watermark as W

    t0 = time.time()
    n = SPLITS
    need = sum(n.values())
    assert len(photo_paths) >= need, f"need {need} photos, have {len(photo_paths)}"
    imgs = [cv2.imread(p) for p in photo_paths[:need]]
    a = 0
    split = {}
    for k, v in n.items():
        split[k] = list(range(a, a + v))
        a += v

    # 1) protect + register the sources (as published) - these are what the AI is given
    owner, _ = R.generate_owner_keys()
    reg = R.Registry(":memory:")
    prot = [pipeline.protect(imgs[i], KEY, owner, reg) for i in split["sources"]]
    src_pub = [p.image for p in prot]
    src_ids = [p.image_id for p in prot]
    registered = src_pub + [imgs[i] for i in split["distractors"]]      # index 0..59 = sources
    print(f"registered {len(registered)} ({time.time() - t0:.0f}s)", flush=True)

    # 2) AI edits of sources and AI negatives
    gen = Generators(device)
    neg_in = [imgs[i] for i in split["ai_negatives"]]
    outs = {}
    for c in conditions():
        tg = time.time()
        outs[("src",) + c] = gen.run(c[0], src_pub, c[1], PROMPTS[c[2]], seed0=10_000)
        outs[("neg",) + c] = gen.run(c[0], neg_in, c[1], PROMPTS[c[2]], seed0=20_000)
        print(f"  {cond_name(c)}: {time.time() - tg:.0f}s", flush=True)
    gen_seconds = time.time() - t0

    # source photo mark after the AI edit (context: does the pixel watermark survive?)
    mark_kept = {cond_name(c): sum(W.detect(o, KEY).image_id == src_ids[j]
                                   for j, o in enumerate(outs[("src",) + c])) for c in conditions()}

    # 3) queries
    queries, meta = [], []
    for key, ims in outs.items():
        who, c = key[0], key[1:]
        for post in POSTS:
            for j, im in enumerate(ims):
                queries.append(POST_FN[post](im))
                meta.append({"who": who, "cond": cond_name(c), "post": post, "j": j})
    for post in POSTS:
        for j, i in enumerate(split["plain_negatives"]):
            queries.append(POST_FN[post](imgs[i]))
            meta.append({"who": "plain", "cond": "untouched", "post": post, "j": j})
    print(f"{len(queries)} queries", flush=True)

    # 4) embeddings
    clip, dino = L.ClipEmbedder(device=device), L.DinoEmbedder(device=device)
    methods = {}
    te = time.time()
    rq = {"clip": (clip(registered), clip(queries)), "dino": (dino(registered), dino(queries))}
    rq["clip+dino"] = (np.concatenate([rq["clip"][0], rq["dino"][0]], 1) / np.sqrt(2),
                       np.concatenate([rq["clip"][1], rq["dino"][1]], 1) / np.sqrt(2))
    for name, (rv, qv) in rq.items():
        s = qv @ rv.T
        methods[name] = list(zip(s.argmax(1).tolist(), s.max(1).tolist()))
    print(f"embeddings {time.time() - te:.0f}s", flush=True)
    tp = time.time()
    methods = {"phash": PHashMultiView(registered).top1(queries), **methods}
    print(f"phash {time.time() - tp:.0f}s", flush=True)

    # 5) scores
    res = {}
    for name, hits in methods.items():
        neg = [(m, h) for m, h in zip(meta, hits) if m["who"] != "src"]
        cal = [h[1] for m, h in neg if m["j"] % 2 == 0]
        thr = max(cal)
        held = [(m, h) for m, h in neg if m["j"] % 2 == 1]
        fl = [m for m, h in held if h[1] >= thr]
        r = {"threshold": thr, "calibration_queries": len(cal),
             "heldout_queries": len(held), "heldout_false_links": len(fl),
             "heldout_photos": len({(m["who"], m["j"]) for m, _ in held}),
             "heldout_photos_false": len({(m["who"], m["j"]) for m in fl}),
             "false_link_conditions": sorted({f"{m['cond']}|{m['post']}" for m in fl}),
             "cells": {}}
        for c in [cond_name(c) for c in conditions()]:
            for post in POSTS:
                rows = [(m, h) for m, h in zip(meta, hits)
                        if m["who"] == "src" and m["cond"] == c and m["post"] == post]
                top1 = sum(h[0] == m["j"] for m, h in rows)
                linked = sum(h[0] == m["j"] and h[1] >= thr for m, h in rows)
                r["cells"][f"{c}|{post}"] = {
                    "n": len(rows), "top1": top1, "linked": linked,
                    "linked_ci": wilson(linked, len(rows)),
                    "mean_true_score": float(np.mean([h[1] for m, h in rows if h[0] == m["j"]] or [np.nan]))}
        res[name] = r

    # 6) route A: stamp + trace end to end (index = CLIP+DINOv2, threshold from step 5)
    ts = time.time()
    ens = L.EnsembleEmbedder([clip, dino])
    idx = L.LineageIndex(reg, ens, threshold=res["clip+dino"]["threshold"])
    # sources under their registry IDs, distractors under negative placeholder IDs
    idx.add_vectors(src_ids + [-(k + 1) for k in range(n["distractors"])], rq["clip+dino"][0])
    base = outs[("src", "sd15", 0.5, "photo")]
    stamped = [L.record_derivative(g, src_ids[j], KEY, owner, reg, model=SD15,
                                   prompt=PROMPTS["photo"], index=idx) for j, g in enumerate(base)]
    regen = gen.run("sd15", [s.image for s in stamped], 0.3, PROMPTS["photo"], seed0=30_000)
    stamp_rows = []
    for j, s in enumerate(stamped):
        for post, im in (("none", s.image), ("jpeg75", jpeg(s.image)), ("reshare", reshare(s.image)),
                         ("regenerated_sd15@0.3", regen[j])):
            t = L.trace(im, KEY, reg, idx)
            stamp_rows.append({"post": post, "found": t.found, "proven": t.proven, "route": t.route,
                               "correct": t.found and t.source_id == src_ids[j],
                               "chain_len": len(t.chain)})
    stamp = {}
    for post in ("none", "jpeg75", "reshare", "regenerated_sd15@0.3"):
        rows = [r for r in stamp_rows if r["post"] == post]
        stamp[post] = {"n": len(rows),
                       "proven_correct": sum(r["proven"] and r["correct"] for r in rows),
                       "embedding_correct": sum(r["route"] == "embedding" and r["correct"] for r in rows),
                       "wrong": sum(r["found"] and not r["correct"] for r in rows),
                       "not_found": sum(not r["found"] for r in rows)}
    stamp_info = {"strengths": [s.strength for s in stamped],
                  "psnr_vs_ai_output": [W.psnr(base[j], s.image) for j, s in enumerate(stamped)],
                  "chain_ok": reg.verify_chain()[0]}
    print(f"stamp test {time.time() - ts:.0f}s", flush=True)

    return {"splits": n, "conditions": [cond_name(c) for c in conditions()], "posts": list(POSTS),
            "methods": res, "source_mark_kept": mark_kept, "stamp": stamp, "stamp_info": stamp_info,
            "seconds": time.time() - t0, "generation_seconds": gen_seconds,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


# ───────────────────────────── report ───────────────────────────────────────

def _pct(k, n):
    return f"{100 * k / n:.0f}%" if n else "-"


def report_md(R_, meta) -> str:
    M = R_["methods"]
    n_src = R_["splits"]["sources"]
    order = ["phash", "clip", "dino", "clip+dino"]
    L_ = ["# AI lineage test", "",
          f"{meta['date']} on {R_['gpu']}. {meta.get('note', '')}", "",
          "Can Mist tell which registered photo an AI-generated image was made from? "
          f"{n_src} Mist-protected photos were edited by AI; the registry also holds "
          f"{R_['splits']['distractors']} unrelated photos, so a random guess is right 1 time in "
          f"{n_src + R_['splits']['distractors']}. "
          f"{R_['splits']['ai_negatives']} unregistered photos went through the same AI edits and "
          f"{R_['splits']['plain_negatives']} more were left untouched: these are the negatives.", "",
          "## Route B: fingerprint match, no cooperation from the AI", "",
          "**Linked** = the nearest registered photo is the true source *and* its similarity is above a "
          "threshold set so that no negative in the calibration half linked to anything. Cells show "
          f"linked out of {n_src}; top-1 (nearest is right, ignoring the threshold) in brackets.", ""]
    for post in R_["posts"]:
        L_ += [f"**Shared as: {post}**", "", "| AI edit | " + " | ".join(order) + " |",
               "|---|" + "---|" * len(order)]
        for c in R_["conditions"]:
            cells = [M[m]["cells"][f"{c}|{post}"] for m in order]
            L_.append(f"| {c} | " + " | ".join(f"{x['linked']} ({x['top1']})" for x in cells) + " |")
        L_.append("")
    L_ += ["**False links on held-out negatives** (photos the threshold never saw):", "",
           "| method | threshold (cosine) | false links / queries | photos with any false link |",
           "|---|---|---|---|"]
    for m in order:
        r = M[m]
        L_.append(f"| {m} | {r['threshold']:.3f} | {r['heldout_false_links']} / {r['heldout_queries']} | "
                  f"{r['heldout_photos_false']} / {r['heldout_photos']} |")
    L_ += ["", "## Route A: stamped by the generator (cooperative)", "",
           f"The {n_src} SD 1.5 @ 0.5 \"photo\" outputs were recorded with `lineage.record_derivative()` "
           "(signed record pointing at the source + a lineage watermark), then traced with "
           "`lineage.trace()` (CLIP+DINOv2 index as the fallback).", "",
           "| shared as | proven by stamp | linked by fingerprint | wrong source | not found |",
           "|---|---|---|---|---|"]
    for post, s in R_["stamp"].items():
        L_.append(f"| {post} | {s['proven_correct']}/{s['n']} | {s['embedding_correct']}/{s['n']} | "
                  f"{s['wrong']} | {s['not_found']} |")
    si = R_["stamp_info"]
    L_ += ["", f"Stamp strength {min(si['strengths'])}-{max(si['strengths'])}, PSNR vs the AI output "
           f"{np.mean(si['psnr_vs_ai_output']):.1f} dB on average; registry chain verifies: {si['chain_ok']}.", "",
           "## Context: does the source photo's own watermark survive the AI edit?", "",
           "| AI edit | source mark still verified |", "|---|---|"]
    for c, k in R_["source_mark_kept"].items():
        L_.append(f"| {c} | {k}/{n_src} |")
    L_ += ["", "## Setup", "",
           f"- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; "
           f"sources protected with `pipeline.protect` before the AI saw them",
           f"- SD 1.5 (`{SD15}`) img2img, {SD_STEPS} steps, CFG {SD_CFG}; SDXL-Turbo (`{SDXL_TURBO}`) "
           f"img2img, 2 steps, CFG 0; prompts: " + "; ".join(f"{k} = \"{v}\"" for k, v in PROMPTS.items()),
           "- re-share = centre crop 80%, 0.5x downscale, JPEG 75",
           "- embeddings: CLIP `openai/clip-vit-large-patch14`, DINOv2 `facebook/dinov2-base` (CLS); "
           "clip+dino = mean of the two cosines; phash = Mist's current multi-view pHash finder",
           "- threshold: maximum score of any negative query with an even index; false links counted on "
           "odd-index negatives only",
           f"- {meta['cost']}", "",
           f"Sample size: {n_src} sources per cell, so a cell's 95% interval is roughly +/-10 points "
           "near the middle and +/-5 near the ends. The false-link check uses "
           f"{R_['methods']['clip+dino']['heldout_photos']} held-out photos: zero false links there "
           "bounds the rate at about 1 in 30 photos (95%), not 1 in 100,000.", ""]
    return "\n".join(L_)
