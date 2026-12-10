"""Heavy-edit lineage test: can Mist name the source of a photo after a strong AI img2img
edit (SD 1.5 at strength 0.7 or 0.9) when the generator added no stamp?

Run on Modal through scripts/modal_lineage_heavy.py, in two phases:

pilot  (development set) The same 60 sources, seeds and SD 1.5 settings as the 2026-12-10
       lineage test, so every method sees exactly the images the baseline saw. Negatives are
       that test's 60 AI-edited and 100 plain photos (even index = calibration, odd = held out).
       Used to see which methods work and to fix the method, score and fusion to adopt.
full   (test set) 60 *different* sources (registry photos 60-119, fresh seeds) and a fresh
       set of unrelated photos never used before: N_CAL of them only to choose each cut-off,
       N_TEST of them only to count false links. Nothing is tuned on this phase.

Registry: 500 photos (Unsplash Lite, 512 x 512), as in the earlier test.

Methods: each gives one score per (query, registered photo); spatial methods also try 8
crop windows of each registered photo (full, centre 90/80/70 %, four 80 % corners) and keep
the best, which is what lets them follow a cropped re-share.
    phash      Mist's current multi-view pHash finder (baseline)
    clip, dino CLIP ViT-L/14 and DINOv2-base global embeddings (baseline)
    lab8/16    colour layout: the image as an 8x8 / 16x16 grid of Lab colours, each channel
               standardised (survives restyling that keeps where things are)
    dino_grid  DINOv2 patch features on an 8x8 grid, compared position by position
    lat0       SD 1.5's own VAE latent of the query vs the registered photo's latent
    inv<t>     DDIM inversion: the query is run *backwards* through SD 1.5 (empty prompt, no
               guidance) to noise level t, then correlated with the registered photo's
               latent. img2img starts from sqrt(a_t) * source + noise, so a faithful
               inversion still holds a trace of the source even when the output looks new.
               Strength 0.5 / 0.7 / 0.9 start at t = 481 / 681 / 881; the tracer does not
               know the strength, so `inv` takes the best of the three levels.
    *_hp       the same on high-passed latents (fine detail only)
    fusions    each method's 500 scores are standardised per query (z-scores) and averaged

Decision scores (each method): top = best score; margin = best minus runner-up;
z = how many standard deviations the best stands above the other 499.
Cut-off = the highest value any calibration negative reached (zero false links there).
"""
from __future__ import annotations

import itertools
import math
import os
import time

import cv2
import numpy as np

from scripts import eval_lineage as B

SD15 = B.SD15
PROMPTS = B.PROMPTS
POSTS = B.POSTS
STRENGTHS = (0.7, 0.9)
SDXL_TURBO = B.SDXL_TURBO
TURBO_STEPS = 10   # trailing spacing: strength 0.7 / 0.9 start at t = 699 / 899, a real heavy edit
MODELS = {"pilot": ("sd15",), "full": ("sd15", "sdxl-turbo")}
VIEWS = ((1.0, .5, .5), (0.9, .5, .5), (0.8, .5, .5), (0.7, .5, .5),
         (0.8, 0., 0.), (0.8, 0., 1.), (0.8, 1., 0.), (0.8, 1., 1.))
INV_LEVELS = (481, 681, 881)            # img2img start for strength 0.5 / 0.7 / 0.9 (PNDM, 25 steps)
INV_GRID = tuple(range(1, 882, 40))     # 1, 41, ..., 881: the 25-step grid img2img itself uses
N_REG = 500
N_CAL, N_TEST = 500, 2000               # full phase: fresh unrelated photos
KEY = B.KEY
STATS = ("top", "margin", "z")

# Base methods and which registry feature each query feature is compared with.
SPECS = {"clip": ("clip", "clip"), "dino": ("dino", "dino"),
         "lab8": ("lab8", "lab8"), "lab16": ("lab16", "lab16"), "dino_grid": ("dino_grid", "dino_grid"),
         "lat0": ("lat0", "lat"), "lat0_hp": ("lat0_hp", "lat_hp")}
for _t in INV_LEVELS:
    SPECS[f"inv{_t}"] = (f"inv{_t}", "lat")
    SPECS[f"inv{_t}_hp"] = (f"inv{_t}_hp", "lat_hp")
BASE = ["phash"] + list(SPECS)
# Derived: best inversion level (per candidate, after per-query standardising).
MAXOF = {"inv": [f"inv{t}" for t in INV_LEVELS], "inv_hp": [f"inv{t}_hp" for t in INV_LEVELS]}
# Fusions named before any result was seen; the pilot also searches all small combinations.
FUSIONS = {"layout": ["lab16", "dino_grid"],
           "cheap": ["phash", "lab16", "dino_grid"],
           "inv_both": ["inv", "inv_hp"],
           "all": ["phash", "lab16", "dino_grid", "inv", "inv_hp"]}
SEARCH_POOL = ["phash", "clip", "dino", "lab8", "lab16", "dino_grid", "lat0", "lat0_hp", "inv", "inv_hp"]

# Fixed after the pilot (development) phase and used unchanged in the full phase:
# the best combination in the pilot's search with no false links there
# (docs/results/2026-12-10-ai-lineage-heavy-pilot.md). Before the pilot it was "all" / "z".
FUSIONS["adopt"] = ["lab8", "lab16", "inv", "inv_hp"]
ADOPT = {"method": "adopt", "stat": "margin"}


# ───────────────────────────── images ───────────────────────────────────────

def view(img, frac, oy, ox, size=512):
    h, w = img.shape[:2]
    ch, cw = int(round(h * frac)), int(round(w * frac))
    y0, x0 = int((h - ch) * oy), int((w - cw) * ox)
    v = img[y0:y0 + ch, x0:x0 + cw]
    return v if v.shape[:2] == (size, size) else cv2.resize(v, (size, size), interpolation=cv2.INTER_CUBIC)


def to512(img):
    return img if img.shape[:2] == (512, 512) else cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC)


def lab_grid(img, n):
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    g = cv2.resize(lab, (n, n), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    g = (g - g.mean(0)) / (g.std(0) + np.array([2.0, 2.0, 2.0]))   # floor keeps flat channels quiet
    return g.reshape(-1)


def l2(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ───────────────────────────── models ───────────────────────────────────────

class Models:
    """SD 1.5 (img2img + VAE + UNet for inversion), CLIP and DINOv2."""

    def __init__(self, device="cuda"):
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
        from src.mist2 import lineage as L
        self.torch, self.device = torch, device
        self.sd = StableDiffusionImg2ImgPipeline.from_pretrained(
            SD15, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to(device)
        self.sd.set_progress_bar_config(disable=True)
        self.vae, self.unet = self.sd.vae, self.sd.unet
        self.scale = self.vae.config.scaling_factor
        self.ab = self.sd.scheduler.alphas_cumprod.to(device, torch.float32)
        with torch.inference_mode():
            ids = self.sd.tokenizer([""], padding="max_length", max_length=self.sd.tokenizer.model_max_length,
                                    return_tensors="pt").input_ids.to(device)
            self.empty = self.sd.text_encoder(ids)[0]
        self.clip = L.ClipEmbedder(device=device)
        self.dino = L.DinoEmbedder(device=device)

        self.turbo = None

    def edit(self, model, imgs, strength, prompt, seeds, batch=8):
        """img2img. SD 1.5 exactly as scripts/eval_lineage.py (same seeds give the same images);
        SDXL-Turbo with TURBO_STEPS so that the strength is the real starting noise level."""
        out = []
        if model == "sdxl-turbo" and self.turbo is None:
            from diffusers import AutoPipelineForImage2Image
            self.turbo = AutoPipelineForImage2Image.from_pretrained(
                SDXL_TURBO, torch_dtype=self.torch.float16, variant="fp16").to(self.device)
            self.turbo.set_progress_bar_config(disable=True)
        for i in range(0, len(imgs), batch):
            chunk = imgs[i:i + batch]
            gens = [self.torch.Generator("cuda").manual_seed(int(s)) for s in seeds[i:i + batch]]
            if model == "sd15":
                res = self.sd([prompt] * len(chunk), image=B.Generators._pil(chunk), strength=strength,
                              num_inference_steps=B.SD_STEPS, guidance_scale=B.SD_CFG, generator=gens)
            else:
                res = self.turbo([prompt] * len(chunk), image=B.Generators._pil(chunk), strength=strength,
                                 num_inference_steps=TURBO_STEPS, guidance_scale=0.0, generator=gens)
            out += [cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA) for x in B.Generators._bgr(res.images)]
        return out


# ───────────────────────────── features ─────────────────────────────────────

def _tensor(imgs, size, mean, std, dev):
    import torch
    x = np.stack([cv2.cvtColor(cv2.resize(i, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                  for i in imgs]).astype(np.float32) / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(dev)


def dino_grid(M, imgs, batch=32):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(imgs), batch):
            px = _tensor(imgs[i:i + batch], 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), M.device)
            tok = M.dino.model(pixel_values=px).last_hidden_state[:, 1:]          # (b, 256, 768)
            b, n, d = tok.shape
            s = int(math.isqrt(n))
            g = tok.reshape(b, s, s, d).permute(0, 3, 1, 2)
            g = torch.nn.functional.avg_pool2d(g, s // 8).permute(0, 2, 3, 1)    # (b, 8, 8, d)
            g = torch.nn.functional.normalize(g.float(), dim=-1).reshape(b, -1) / 8.0
            out.append(g.half().cpu().numpy())
    return np.concatenate(out)


def latents(M, imgs, batch=16):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(imgs), batch):
            px = _tensor([to512(x) for x in imgs[i:i + batch]], 512, (0.5,) * 3, (0.5,) * 3, M.device)
            out.append(M.vae.encode(px.to(M.vae.dtype)).latent_dist.mean.float() * M.scale)
    return torch.cat(out)


def lat_feats(z):
    """centred (per channel) and high-passed versions, flattened and L2-normalised."""
    import torch
    F = torch.nn.functional
    c = z - z.mean(dim=(2, 3), keepdim=True)
    hp = z - F.avg_pool2d(z, 5, stride=1, padding=2, count_include_pad=False)
    return (F.normalize(c.flatten(1), dim=1).half().cpu().numpy(),
            F.normalize(hp.flatten(1), dim=1).half().cpu().numpy())


def invert(M, z0, batch=16):
    """DDIM inversion with empty prompt, no guidance, along INV_GRID; returns {t: latents}."""
    import torch
    outs = {t: [] for t in INV_LEVELS}
    with torch.inference_mode():
        for i in range(0, len(z0), batch):
            z = z0[i:i + batch].float()
            emb = M.empty.expand(len(z), -1, -1)
            for t, tn in zip(INV_GRID[:-1], INV_GRID[1:]):
                eps = M.unet(z.to(M.unet.dtype), t, encoder_hidden_states=emb).sample.float()
                a, an = M.ab[t], M.ab[tn]
                x0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
                z = an.sqrt() * x0 + (1 - an).sqrt() * eps
                if tn in outs:
                    outs[tn].append(z.clone())
    return {t: torch.cat(v) for t, v in outs.items()}


def query_features(M, imgs):
    """All query-side features for a list of BGR images (any size)."""
    t0 = time.time()
    q = [to512(i) for i in imgs]
    f = {"clip": M.clip(q), "dino": M.dino(q),
         "lab8": l2([lab_grid(i, 8) for i in q]), "lab16": l2([lab_grid(i, 16) for i in q]),
         "dino_grid": dino_grid(M, q)}
    z = latents(M, q)
    f["lat0"], f["lat0_hp"] = lat_feats(z)
    ti = time.time()
    for t, zt in invert(M, z).items():
        f[f"inv{t}"], f[f"inv{t}_hp"] = lat_feats(zt)
    timing = {"features_s": time.time() - t0, "inversion_s": time.time() - ti, "n": len(imgs)}
    return f, timing


def registry_features(M, imgs):
    """Registry side: (n, V, d) per feature; spatial features over the 8 VIEWS."""
    n = len(imgs)
    views = [view(im, *v) for im in imgs for v in VIEWS]
    V = len(VIEWS)
    f = {"clip": M.clip(imgs)[:, None], "dino": M.dino(imgs)[:, None],
         "lab8": l2([lab_grid(i, 8) for i in views]).reshape(n, V, -1),
         "lab16": l2([lab_grid(i, 16) for i in views]).reshape(n, V, -1),
         "dino_grid": dino_grid(M, views).reshape(n, V, -1)}
    c, hp = lat_feats(latents(M, views))
    f["lat"], f["lat_hp"] = c.reshape(n, V, -1), hp.reshape(n, V, -1)
    return f


def score_all(M, qf, rf, chunk=256):
    """{method: (nq, N_REG) float16}: best over registry views of the cosine."""
    import torch
    out = {}
    for m, (qk, rk) in SPECS.items():
        R = torch.from_numpy(rf[rk]).to(M.device)
        n, V, d = R.shape
        R = R.reshape(n * V, d)
        Q = qf[qk]
        rows = []
        for i in range(0, len(Q), chunk):
            q = torch.from_numpy(np.ascontiguousarray(Q[i:i + chunk])).to(M.device, R.dtype)
            rows.append((q @ R.T).float().reshape(len(q), n, V).amax(-1).half().cpu().numpy())
        out[m] = np.concatenate(rows)
        del R
    return out


class PHashFull(B.PHashMultiView):
    def scores(self, imgs):
        out = np.empty((len(imgs), self.n), np.float16)
        for r, im in enumerate(imgs):
            d = np.full(self.n, 999)
            for v in self.FP.dihedral_variants(im):
                x = self.FP._POP[self.mat ^ np.frombuffer(self.FP.phash256(v), np.uint8)[None]].sum(1)
                np.minimum.at(d, self.owner, x)
            out[r] = 1 - 2 * d / 256
        return out


# ───────────────────────────── phase layout ─────────────────────────────────

def phase_plan(phase):
    """Which photos play which part. Indices into the sorted 700-photo set from the
    earlier test (/cache/lineage_photos); fresh negatives live in a separate folder."""
    if phase == "pilot":
        return {"sources": list(range(0, 60)), "protect": list(range(0, 60)), "seed": 10_000,
                "ai_negatives": list(range(500, 560)), "plain_negatives": list(range(560, 660))}
    return {"sources": list(range(60, 120)), "protect": list(range(0, 120)), "seed": 50_000}


def negative_jobs(phase, n_fresh=0):
    """One entry per negative query: photo, AI edit (or none), post, split."""
    jobs = []
    if phase == "pilot":
        P = phase_plan(phase)
        for j, i in enumerate(P["ai_negatives"]):
            for s in STRENGTHS:
                for p in PROMPTS:
                    for post in POSTS:
                        jobs.append({"photo": ("old", i), "edit": ("sd15", s, p), "seed": 20_000 + j, "post": post,
                                     "split": "cal" if j % 2 == 0 else "test", "j": j, "kind": "ai"})
        for j, i in enumerate(P["plain_negatives"]):
            for post in POSTS:
                jobs.append({"photo": ("old", i), "edit": None, "seed": None, "post": post,
                             "split": "cal" if j % 2 == 0 else "test", "j": 60 + j, "kind": "plain"})
        return jobs
    for k in range(n_fresh):
        split = "cal" if k < N_CAL else "test"
        models = MODELS[phase]
        mdl = models[(k // 2) % len(models)]
        s, p = STRENGTHS[k % 2], list(PROMPTS)[(k // (2 * len(models))) % 2]
        jobs.append({"photo": ("new", k), "edit": (mdl, s, p), "seed": 70_000 + k, "post": POSTS[k % 3],
                     "split": split, "j": k, "kind": "ai"})
        jobs.append({"photo": ("new", k), "edit": None, "seed": None, "post": POSTS[(k + 1) % 3],
                     "split": split, "j": k, "kind": "plain"})
    return jobs


def build_registry(M, photos, phase):
    """Protect this phase's sources (and the earlier test's) and register: images + features."""
    from src.mist2 import pipeline, registry as R
    t0 = time.time()
    owner, _ = R.generate_owner_keys()
    reg = R.Registry(":memory:")
    imgs = [cv2.imread(p) for p in photos[:N_REG]]
    protect = set(phase_plan(phase)["protect"])
    for i in range(N_REG):
        if i in protect:
            imgs[i] = pipeline.protect(imgs[i], KEY, owner, reg).image
    feats = registry_features(M, imgs)
    return imgs, feats, time.time() - t0


def source_jobs(phase):
    P = phase_plan(phase)
    jobs = []
    for mdl in MODELS[phase]:
        for s in STRENGTHS:
            for p in PROMPTS:
                for post in POSTS:
                    for j, i in enumerate(P["sources"]):
                        jobs.append({"photo": ("old", i), "edit": (mdl, s, p), "seed": P["seed"] + j,
                                     "post": post, "j": j, "kind": "ai"})
    return jobs


def run_queries(M, inputs, jobs, reg_imgs, reg_feats, chunk=240):
    """AI edits + sharing for each job, then every method's scores against the registry.
    inputs[k] is the photo for jobs[k]. Returns {"meta", "scores", "timing"}."""
    t0 = time.time()
    qimgs = edit_jobs(M, inputs, jobs)
    t_gen = time.time() - t0
    ph = PHashFull(reg_imgs)
    parts, timing = [], {"generation_s": t_gen, "features_s": 0.0, "inversion_s": 0.0, "phash_s": 0.0}
    for i in range(0, len(qimgs), chunk):
        q = qimgs[i:i + chunk]
        f, tm = query_features(M, q)
        timing["features_s"] += tm["features_s"]
        timing["inversion_s"] += tm["inversion_s"]
        sc = score_all(M, f, reg_feats)
        tp = time.time()
        sc["phash"] = ph.scores(q)
        timing["phash_s"] += time.time() - tp
        parts.append(sc)
        print(f"  queries {i + len(q)}/{len(qimgs)} ({time.time() - t0:.0f}s)", flush=True)
    scores = {m: np.concatenate([p[m] for p in parts]) for m in parts[0]}
    meta = []
    for jb in jobs:
        mdl, s, p = jb["edit"] if jb["edit"] else (None, None, None)
        meta.append({"cond": f"{mdl}@{s}/{p}" if s else "untouched", "strength": s, "model": mdl,
                     "group": f"{mdl}@{s}" if s else None, "post": jb["post"],
                     "j": jb["j"], "split": jb.get("split"), "kind": jb["kind"]})
    timing["total_s"] = time.time() - t0
    return {"meta": meta, "scores": scores, "timing": timing}


def edit_jobs(M, imgs, jobs):
    """Run the AI edits of `jobs` (grouped by strength/prompt for batching)."""
    out = [None] * len(jobs)
    groups: dict = {}
    for k, jb in enumerate(jobs):
        if jb["edit"] is None:
            out[k] = imgs[k]
        else:
            groups.setdefault(jb["edit"], []).append(k)
    for (mdl, s, p), ks in groups.items():
        # identical inputs and seeds share one generation (pilot: 3 posts of one edit)
        uniq: dict = {}
        for k in ks:
            uniq.setdefault((id(imgs[k]), jobs[k]["seed"]), []).append(k)
        keys = list(uniq)
        gen = M.edit(mdl, [imgs[uniq[u][0]] for u in keys], s, PROMPTS[p], [u[1] for u in keys])
        for u, g in zip(keys, gen):
            for k in uniq[u]:
                out[k] = g
    return [B.POST_FN[jb["post"]](o) for jb, o in zip(jobs, out)]


# ───────────────────────────── analysis (CPU, no GPU needed) ────────────────

def zrows(S):
    S = S.astype(np.float32)
    mu, sd = S.mean(1, keepdims=True), S.std(1, keepdims=True)
    return (S - mu) / np.maximum(sd, 1e-6)


def derive(scores):
    """Add z-scored max-of-levels and fusion methods to a {method: (nq, n)} dict."""
    Z = {}

    def z(m):
        if m not in Z:
            Z[m] = zrows(scores[m]) if m in scores else zrows(derived[m])
        return Z[m]

    derived = {}
    for name, parts in MAXOF.items():
        derived[name] = np.max(np.stack([z(p) for p in parts]), 0)
    for name, parts in FUSIONS.items():
        derived[name] = np.mean([z(p) for p in parts], 0)
    return derived, z


def decision(S):
    """per query: (argmax, top, margin, z) for an (nq, n) score matrix."""
    S = S.astype(np.float32)
    part = np.partition(S, -2, axis=1)
    top, second = part[:, -1], part[:, -2]
    arg = S.argmax(1)
    mu = (S.sum(1) - top) / (S.shape[1] - 1)
    sd = np.sqrt(np.maximum(((S ** 2).sum(1) - top ** 2) / (S.shape[1] - 1) - mu ** 2, 1e-12))
    return arg, {"top": top, "margin": top - second, "z": (top - mu) / sd}


def evaluate(S, qmeta, src_index):
    """Top-1 and linked counts per cell, cut-offs from calibration negatives, false links."""
    arg, st = decision(S)
    is_src = np.array([m["who"] == "src" for m in qmeta])
    cal = np.array([m["who"] == "neg" and m["split"] == "cal" for m in qmeta])
    test = np.array([m["who"] == "neg" and m["split"] == "test" for m in qmeta])
    correct = np.array([is_src[r] and arg[r] == src_index[qmeta[r]["j"]] for r in range(len(qmeta))])
    res = {}
    for k, v in st.items():
        thr = float(v[cal].max())
        linked = correct & (v >= thr)
        fl = test & (v >= thr)
        cells = {}
        for r in np.where(is_src)[0]:
            c = f"{qmeta[r]['cond']}|{qmeta[r]['post']}"
            cc = cells.setdefault(c, {"n": 0, "top1": 0, "linked": 0})
            cc["n"] += 1
            cc["top1"] += int(correct[r])
            cc["linked"] += int(linked[r])
        by_s = {}
        for g in sorted({qmeta[r]["group"] for r in np.where(is_src)[0]}):
            sel = np.array([is_src[r] and qmeta[r]["group"] == g for r in range(len(qmeta))])
            by_s[g] = {"n": int(sel.sum()), "top1": int(correct[sel].sum()), "linked": int(linked[sel].sum())}
        res[k] = {"threshold": thr, "cal_queries": int(cal.sum()), "test_queries": int(test.sum()),
                  "test_false_links": int(fl.sum()),
                  "test_false_links_ai": int((fl & np.array([m.get("kind") == "ai" for m in qmeta])).sum()),
                  "test_photos": len({qmeta[r]["j"] for r in np.where(test)[0]}),
                  "test_photos_false": len({qmeta[r]["j"] for r in np.where(fl)[0]}),
                  "by_group": by_s, "cells": cells,
                  "linked_total": int(linked.sum()), "top1_total": int(correct.sum())}
    return res


def analyze(src, neg, phase, search=None):
    """src/neg: {"meta": [...], "scores": {method: array}} as returned by the GPU steps."""
    qmeta = [dict(m, who="src") for m in src["meta"]] + [dict(m, who="neg") for m in neg["meta"]]
    scores = {m: np.concatenate([src["scores"][m], neg["scores"][m]]) for m in BASE}
    derived, z = derive(scores)
    allm = {**scores, **derived}
    src_index = src["index"]
    res = {m: evaluate(S, qmeta, src_index) for m, S in allm.items()}
    out = {"methods": res, "order": BASE + list(derived)}
    if search is None:
        search = phase == "pilot"
    if search:   # every combination of 2-4 methods from SEARCH_POOL, z-averaged
        found = []
        for k in (2, 3, 4):
            for combo in itertools.combinations(SEARCH_POOL, k):
                S = np.mean([z(p) if p in scores else zrows(derived[p]) for p in combo], 0)
                r = evaluate(S, qmeta, src_index)
                for stat, v in r.items():
                    found.append({"combo": list(combo), "stat": stat, "linked_total": v["linked_total"],
                                  "top1_total": v["top1_total"], "by_group": v["by_group"],
                                  "test_false_links": v["test_false_links"]})
        found.sort(key=lambda x: (-x["linked_total"], x["test_false_links"]))
        out["search"] = found[:25]
    return out


# ───────────────────────────── report ───────────────────────────────────────

def _cell(r, g):
    b = r["by_group"].get(g)
    return f"{b['linked']} ({b['top1']})" if b else "-"


def report_md(A, meta, phase, stat_choice=None) -> str:
    M_ = A["methods"]
    how = "score (fixed from pilot)" if stat_choice else "score (best on this set)"
    groups = sorted(M_["phash"]["top"]["by_group"])
    n_g = M_["phash"]["top"]["by_group"][groups[0]]["n"]
    title = "pilot (development set)" if phase == "pilot" else "full (fresh test set)"
    gh = " | ".join(f"{g} linked (top-1)" for g in groups)
    L_ = [f"# AI lineage after heavy AI edits: {title}", "",
          f"{meta['date']} on {meta['gpu']}. {meta.get('note', '')}", "",
          "Can Mist name the registered photo that an AI image was made from, when img2img ran at "
          "strength 0.7 or 0.9 and nobody stamped the output? The registry holds 500 photos, so a random "
          "guess is right 1 time in 500. " + meta["setup"], "",
          f"Cells: **linked** (top-1 correct and above the cut-off), with top-1 correct in brackets, out of "
          f"{n_g} queries per column (60 sources x 2 prompts x 3 ways of sharing). Cut-off = highest score "
          "any calibration negative reached; false links are counted on separate test negatives.", "",
          f"| method | {how} | {gh} | false links / test queries | cut-off |",
          "|---|---|" + "---|" * len(groups) + "---|---|"]
    for m in A["order"]:
        if stat_choice and m in stat_choice:
            best = stat_choice[m]
        else:
            best = max(STATS, key=lambda s: (M_[m][s]["linked_total"], -M_[m][s]["test_false_links"]))
        r = M_[m][best]
        flag = " **(adopted)**" if (m, best) == (ADOPT["method"], ADOPT["stat"]) else ""
        L_.append(f"| {m}{flag} | {best} | " + " | ".join(_cell(r, g) for g in groups) +
                  f" | {r['test_false_links']} / {r['test_queries']} | {r['threshold']:.3f} |")
    a = M_[ADOPT["method"]][ADOPT["stat"]]
    L_ += ["", f"## Adopted method: `{ADOPT['method']}` = {' + '.join(FUSIONS.get(ADOPT['method'], []))}, "
           f"score `{ADOPT['stat']}`", "",
           f"Linked {a['linked_total']} of {len(groups) * n_g} source queries; "
           f"{a['test_false_links']} false links on {a['test_queries']} test negative queries "
           f"({a['test_photos_false']} of {a['test_photos']} photos; {a['test_false_links_ai']} of the false "
           "links were AI-edited negatives).", "",
           "| AI edit | none | jpeg75 | reshare |", "|---|---|---|---|"]
    conds = sorted({c.split("|")[0] for c in a["cells"]})
    for c in conds:
        cs = [a["cells"].get(f"{c}|{p}") for p in POSTS]
        L_.append(f"| {c} | " + " | ".join(f"{x['linked']} ({x['top1']}) of {x['n']}" if x else "-"
                                          for x in cs) + " |")
    if "search" in A:
        L_ += ["", "## Best combinations found by search (chosen on these sources: optimistic)", "",
               f"| methods | score | {gh} | false links (test) |",
               "|---|---|" + "---|" * len(groups) + "---|"]
        for f in A["search"][:12]:
            L_.append(f"| {' + '.join(f['combo'])} | {f['stat']} | " + " | ".join(_cell(f, g) for g in groups) +
                      f" | {f['test_false_links']} |")
    L_ += ["", "## Setup", ""] + [f"- {x}" for x in meta["setup_lines"]] + [f"- {meta['cost']}", ""]
    return "\n".join(L_)
