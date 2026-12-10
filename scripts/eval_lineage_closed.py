"""Closed-model lineage test: can Mist name the source photo when the AI edit was made by a
model whose weights Mist does not have (as with Nano Banana or ChatGPT)?

Mist's best tracer (DDIM inversion, docs/results/2026-12-10-ai-lineage-heavy-full.md) needs
the editing model's weights. Closed services never release them, so this test tries the
"rebuild" route instead: use open AI tools of the same kind to guess what the photo looked
like *before* the edit, then look that guess up in the registry.

Stand-ins for a closed editor (Mist never inverts these):
    sdxl-turbo   stabilityai/sdxl-turbo img2img, 10 steps (same edits as the full heavy test)
    sd-turbo     stabilityai/sd-turbo   img2img, 10 steps (SD 2.1 family)
at strength 0.7 / 0.9, prompts "photo" / "oil", shared as none / JPEG 75 / re-share.

Rebuilds of every query (the tracer does not know which model or strength made it):
    ip2p   "undo" with an open instruction editor (InstructPix2Pix): "turn this into a
           realistic, natural photograph"
    ctrl   describe + redraw: BLIP caption (style words removed) + Depth-Anything-V2 depth
           map, then SD 1.5 + depth ControlNet img2img from the edited image with the prompt
           "a high quality photograph of <caption>" -> a "likely original"
Structure-only features of the query itself (no generation):
    depth16  16x16 grid of the estimated depth map, standardised
    edge32   32x32 grid of edge density (Canny after blur), standardised

Each rebuild is then matched with the same features Mist already uses (pHash, CLIP, DINOv2,
Lab colour layout, DINOv2 patch grid, SD latent). Baselines: pHash and the adopted fusion of
the heavy test (lab8 + lab16 + DDIM inversion, margin score).

Honest split: fusions are *chosen* on sources 0-29 with calibration negatives only, and the
chosen one is *reported* on sources 30-59 with separate test negatives. Cut-off = highest
score any calibration negative reached (zero false links there).
"""
from __future__ import annotations

import itertools
import re
import time

import cv2
import numpy as np

from scripts import eval_lineage as B
from scripts import eval_lineage_heavy as H

EDITORS = {"sdxl-turbo": "stabilityai/sdxl-turbo", "sd-turbo": "stabilityai/sd-turbo"}
TURBO_STEPS = 10
STRENGTHS = (0.7, 0.9)
PROMPTS = B.PROMPTS
POSTS = B.POSTS
IP2P = "timbrooks/instruct-pix2pix"
IP2P_STEPS, IP2P_IMG_CFG, IP2P_CFG = 10, 1.5, 7.0
UNDO_INSTRUCTION = "turn this into a realistic, natural photograph"
CN_DEPTH = "lllyasviel/control_v11f1p_sd15_depth"
CTRL_STEPS, CTRL_STRENGTH, CTRL_CFG = 15, 0.8, 7.0
CTRL_NEGATIVE = "painting, drawing, illustration, cartoon, brush strokes, blurry, distorted"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
CAPTIONER = "Salesforce/blip-image-captioning-base"
N_REG = 500
SRC_FIRST, N_SRC = 60, 60            # registry photos 60-119, as in the full heavy test
SRC_SEED = 50_000                    # same seeds as the full heavy test (SDXL-Turbo edits match)
DEV_SOURCES = N_SRC // 2             # sources j < 30 choose; j >= 30 report (half in smoke too)
N_CAL, N_TEST = 300, 900             # fresh unrelated photos (each once AI-edited, once not)
SMOKE = {"sources": 4, "cal": 8, "test": 8}
STATS = H.STATS
REBUILDS = ("ip2p", "ctrl")

# method -> (query feature key, registry feature key)
RAW_SPECS = dict(H.SPECS)
RAW_SPECS.update({"depth16": ("depth16", "depth16"), "edge32": ("edge32", "edge32")})
REB_KEYS = {"clip": "clip", "dino": "dino", "lab8": "lab8", "lab16": "lab16",
            "dino_grid": "dino_grid", "lat0": "lat", "edge32": "edge32"}
SPECS = dict(RAW_SPECS)
for _r in REBUILDS:
    for _k, _rk in REB_KEYS.items():
        SPECS[f"{_r}_{_k}"] = (f"{_r}_{_k}", _rk)
BASE = ["phash", "ip2p_phash", "ctrl_phash"] + list(SPECS)
MAXOF = dict(H.MAXOF)
# Named before any result was seen.
FUSIONS = {
    "adopt": ["lab8", "lab16", "inv", "inv_hp"],          # Mist's current best (baseline)
    "structure": ["depth16", "edge32", "lab16"],
    "undo": ["ip2p_lab16", "ip2p_dino_grid", "ip2p_clip"],
    "regen": ["ctrl_lab16", "ctrl_dino_grid", "ctrl_clip"],
    "rebuild_all": ["ip2p_lab16", "ctrl_lab16", "ip2p_dino_grid", "ctrl_dino_grid", "depth16"],
    "adopt+structure": ["lab8", "lab16", "inv", "inv_hp", "depth16", "edge32"],
    "adopt+rebuild": ["lab8", "lab16", "inv", "inv_hp", "ip2p_lab16", "ctrl_lab16", "depth16"],
}
BASELINES = {"phash": "margin", "adopt": "margin"}     # score types fixed by the heavy test
SEARCH_POOL = ["phash", "lab8", "lab16", "dino_grid", "lat0", "inv", "inv_hp", "depth16", "edge32",
               "ip2p_phash", "ip2p_clip", "ip2p_dino", "ip2p_lab16", "ip2p_dino_grid", "ip2p_lat0",
               "ctrl_phash", "ctrl_clip", "ctrl_dino", "ctrl_lab16", "ctrl_dino_grid", "ctrl_lat0"]
STYLE_WORDS = re.compile(r"\b(an? )?(oil |impressionist |watercolou?r |digital )?(painting|paintings|drawing|"
                         r"illustration|artwork|art|sketch|canvas|painted|impressionist|style)( of)?\b", re.I)


# ───────────────────────────── small helpers (CPU) ─────────────────────────

def clean_caption(text: str) -> str:
    """Drop style words so the redraw asks for a photo of the *content*."""
    t = STYLE_WORDS.sub(" ", text.lower())
    t = re.sub(r"^(there is |this is |arafed |araffe )", "", t.strip())
    t = re.sub(r"\s+", " ", t).strip(" ,.")
    return t or "a scene"


def grid_feat(m, n):
    g = cv2.resize(np.asarray(m, np.float32), (n, n), interpolation=cv2.INTER_AREA).reshape(-1)
    g = (g - g.mean()) / (g.std() + 1e-6)
    return g


def edge_map(img):
    g = cv2.GaussianBlur(cv2.cvtColor(H.to512(img), cv2.COLOR_BGR2GRAY), (0, 0), 2.0)
    med = float(np.median(g))
    return cv2.Canny(g, int(max(0, 0.66 * med)), int(min(255, 1.33 * med) + 1)).astype(np.float32) / 255.0


def edge_feats(imgs, n=32):
    return H.l2([grid_feat(edge_map(i), n) for i in imgs]).astype(np.float16)


def source_jobs(smoke=False):
    n = SMOKE["sources"] if smoke else N_SRC
    jobs = []
    for ed in EDITORS:
        for s in STRENGTHS:
            for p in PROMPTS:
                for post in POSTS:
                    for j in range(n):
                        jobs.append({"photo": ("old", SRC_FIRST + j), "edit": (ed, s, p), "seed": SRC_SEED + j,
                                     "post": post, "j": j, "kind": "ai",
                                     "split": "dev" if j < n // 2 else "test"})
    return jobs


def negative_jobs(smoke=False):
    n_cal, n_test = (SMOKE["cal"], SMOKE["test"]) if smoke else (N_CAL, N_TEST)
    eds = list(EDITORS)
    jobs = []
    for k in range(n_cal + n_test):
        split = "cal" if k < n_cal else "test"
        ed, s, p = eds[k % 2], STRENGTHS[(k // 2) % 2], list(PROMPTS)[(k // 4) % 2]
        jobs.append({"photo": ("new", k), "edit": (ed, s, p), "seed": 90_000 + k, "post": POSTS[k % 3],
                     "split": split, "j": k, "kind": "ai"})
        jobs.append({"photo": ("new", k), "edit": None, "seed": None, "post": POSTS[(k + 1) % 3],
                     "split": split, "j": k, "kind": "plain"})
    return jobs


# ───────────────────────────── models (GPU) ────────────────────────────────

class Models(H.Models):
    """H.Models (SD 1.5, CLIP, DINOv2) + the closed-model stand-ins and the rebuild tools."""

    def __init__(self, device="cuda"):
        super().__init__(device)
        self.editors = {}
        self.ip2p = self.ctrl = self.cap = self.depth = None

    # -- the AI edit (stand-in for the closed model) --
    def edit(self, model, imgs, strength, prompt, seeds, batch=8):
        import torch
        from diffusers import AutoPipelineForImage2Image
        if model not in self.editors:
            kw = {"variant": "fp16"}
            self.editors[model] = AutoPipelineForImage2Image.from_pretrained(
                EDITORS[model], torch_dtype=torch.float16, **kw).to(self.device)
            self.editors[model].set_progress_bar_config(disable=True)
        pipe, out = self.editors[model], []
        for i in range(0, len(imgs), batch):
            chunk = imgs[i:i + batch]
            gens = [torch.Generator("cuda").manual_seed(int(s)) for s in seeds[i:i + batch]]
            res = pipe([prompt] * len(chunk), image=B.Generators._pil(chunk), strength=strength,
                       num_inference_steps=TURBO_STEPS, guidance_scale=0.0, generator=gens)
            out += [cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA) for x in B.Generators._bgr(res.images)]
        return out

    def drop_editors(self):
        import torch
        self.editors.clear()
        torch.cuda.empty_cache()

    # -- rebuild tools --
    def load_rebuild(self):
        import torch
        from diffusers import (ControlNetModel, StableDiffusionControlNetImg2ImgPipeline,
                               StableDiffusionInstructPix2PixPipeline, UniPCMultistepScheduler)
        from transformers import (AutoImageProcessor, AutoModelForDepthEstimation, BlipForConditionalGeneration,
                                  BlipProcessor)
        f16 = torch.float16
        self.ip2p = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            IP2P, torch_dtype=f16, safety_checker=None, requires_safety_checker=False).to(self.device)
        self.ip2p.set_progress_bar_config(disable=True)
        cn = ControlNetModel.from_pretrained(CN_DEPTH, torch_dtype=f16)
        sd = self.sd
        self.ctrl = StableDiffusionControlNetImg2ImgPipeline(
            vae=sd.vae, text_encoder=sd.text_encoder, tokenizer=sd.tokenizer, unet=sd.unet, controlnet=cn,
            scheduler=UniPCMultistepScheduler.from_config(sd.scheduler.config), safety_checker=None,
            feature_extractor=None, requires_safety_checker=False).to(self.device)
        self.ctrl.set_progress_bar_config(disable=True)
        self.cap_proc = BlipProcessor.from_pretrained(CAPTIONER)
        self.cap = BlipForConditionalGeneration.from_pretrained(CAPTIONER, torch_dtype=f16).to(self.device).eval()
        self.depth_proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(self.device).eval()

    def depth_maps(self, imgs, batch=16):
        """relative inverse depth (near = high), 512 x 512 float32 per image."""
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(imgs), batch):
                pil = B.Generators._pil([H.to512(x) for x in imgs[i:i + batch]])
                px = self.depth_proc(images=pil, return_tensors="pt").to(self.device)
                d = self.depth(**px).predicted_depth[:, None].float()
                d = torch.nn.functional.interpolate(d, size=(512, 512), mode="bicubic", align_corners=False)
                out += list(d[:, 0].cpu().numpy())
        return out

    def captions(self, imgs, batch=16):
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(imgs), batch):
                pil = B.Generators._pil([H.to512(x) for x in imgs[i:i + batch]])
                px = self.cap_proc(images=pil, return_tensors="pt").to(self.device, torch.float16)
                ids = self.cap.generate(**px, max_new_tokens=30)
                out += self.cap_proc.batch_decode(ids, skip_special_tokens=True)
        return out

    def undo(self, imgs, batch=8):
        import torch
        out = []
        for i in range(0, len(imgs), batch):
            chunk = [H.to512(x) for x in imgs[i:i + batch]]
            gens = [torch.Generator("cuda").manual_seed(1234 + i + k) for k in range(len(chunk))]
            res = self.ip2p([UNDO_INSTRUCTION] * len(chunk), image=B.Generators._pil(chunk),
                            num_inference_steps=IP2P_STEPS, image_guidance_scale=IP2P_IMG_CFG,
                            guidance_scale=IP2P_CFG, generator=gens)
            out += [cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA) for x in B.Generators._bgr(res.images)]
        return out

    def redraw(self, imgs, caps, depths, batch=8):
        import torch
        out = []
        for i in range(0, len(imgs), batch):
            chunk = [H.to512(x) for x in imgs[i:i + batch]]
            ctl = []
            for d in depths[i:i + batch]:
                d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
                ctl.append(np.repeat((d * 255).astype(np.uint8)[..., None], 3, 2))
            prompts = [f"a high quality photograph of {clean_caption(c)}" for c in caps[i:i + batch]]
            gens = [torch.Generator("cuda").manual_seed(4321 + i + k) for k in range(len(chunk))]
            res = self.ctrl(prompt=prompts, negative_prompt=[CTRL_NEGATIVE] * len(chunk),
                            image=B.Generators._pil(chunk), control_image=B.Generators._pil(ctl),
                            strength=CTRL_STRENGTH, num_inference_steps=CTRL_STEPS, guidance_scale=CTRL_CFG,
                            generator=gens)
            out += [cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA) for x in B.Generators._bgr(res.images)]
        return out


# ───────────────────────────── features (GPU) ──────────────────────────────

def base_feats(M, imgs, inversion):
    q = [H.to512(i) for i in imgs]
    f = {"clip": M.clip(q), "dino": M.dino(q),
         "lab8": H.l2([H.lab_grid(i, 8) for i in q]), "lab16": H.l2([H.lab_grid(i, 16) for i in q]),
         "dino_grid": H.dino_grid(M, q), "edge32": edge_feats(q)}
    z = H.latents(M, q)
    f["lat0"], f["lat0_hp"] = H.lat_feats(z)
    if inversion:
        for t, zt in H.invert(M, z).items():
            f[f"inv{t}"], f[f"inv{t}_hp"] = H.lat_feats(zt)
    return f


def registry_extra(M, imgs):
    """depth16 / edge32 over the 8 registry views: {key: (n, V, d)}."""
    n, V = len(imgs), len(H.VIEWS)
    views = [H.view(im, *v) for im in imgs for v in H.VIEWS]
    dm = M.depth_maps(views)
    return {"depth16": H.l2([grid_feat(d, 16) for d in dm]).astype(np.float16).reshape(n, V, -1),
            "edge32": edge_feats(views).reshape(n, V, -1)}


def score_specs(M, qf, rf, specs, chunk=256):
    import torch
    out = {}
    for m, (qk, rk) in specs.items():
        R = torch.from_numpy(np.ascontiguousarray(rf[rk])).to(M.device, torch.float16)
        n, V, d = R.shape
        R = R.reshape(n * V, d)
        Q = qf[qk]
        rows = []
        for i in range(0, len(Q), chunk):
            q = torch.from_numpy(np.ascontiguousarray(Q[i:i + chunk])).to(M.device, torch.float16)
            rows.append((q @ R.T).float().reshape(len(q), n, V).amax(-1).half().cpu().numpy())
        out[m] = np.concatenate(rows)
        del R
    return out


def process(M, qimgs, reg_imgs, reg_feats, keep=()):
    """Rebuilds + every method's scores for already-edited, already-shared query images.
    `keep`: indices whose rebuilt images and captions are returned (for figures)."""
    t0 = time.time()
    tm = {}
    depths = M.depth_maps(qimgs)
    caps = M.captions(qimgs)
    tm["depth_caption_s"] = time.time() - t0
    t = time.time()
    rb = {"ip2p": M.undo(qimgs)}
    tm["ip2p_s"] = time.time() - t
    t = time.time()
    rb["ctrl"] = M.redraw(qimgs, caps, depths)
    tm["ctrl_s"] = time.time() - t
    t = time.time()
    qf = base_feats(M, qimgs, inversion=True)
    qf["depth16"] = H.l2([grid_feat(d, 16) for d in depths]).astype(np.float16)
    for r in REBUILDS:
        for k, v in base_feats(M, rb[r], inversion=False).items():
            qf[f"{r}_{k}"] = v
    tm["features_s"] = time.time() - t
    t = time.time()
    sc = score_specs(M, qf, reg_feats, SPECS)
    ph = H.PHashFull(reg_imgs)
    sc["phash"] = ph.scores(qimgs)
    for r in REBUILDS:
        sc[f"{r}_phash"] = ph.scores(rb[r])
    tm["scoring_s"] = time.time() - t
    kept = {int(k): {"caption": caps[k], "ip2p": rb["ip2p"][k], "ctrl": rb["ctrl"][k]} for k in keep}
    return sc, tm, kept


# ───────────────────────────── analysis (CPU) ──────────────────────────────

def derive(scores):
    Z = {}

    def z(m):
        if m not in Z:
            Z[m] = H.zrows(scores[m]) if m in scores else H.zrows(derived[m])
        return Z[m]

    derived = {}
    for name, parts in MAXOF.items():
        derived[name] = np.max(np.stack([z(p) for p in parts]), 0)
    for name, parts in FUSIONS.items():
        derived[name] = np.mean([z(p) for p in parts], 0)
    return derived, z


def evaluate(S, qmeta, src_index, sources="test"):
    """sources: 'dev' (first half of the sources), 'test' (second half) or 'all'.
    Cut-off from calibration negatives; false links counted on test negatives."""
    arg, st = H.decision(S)
    who = np.array([m["who"] for m in qmeta])
    split = np.array([m.get("split") for m in qmeta])
    is_src = who == "src"
    if sources != "all":
        is_src &= split == sources
    cal = (who == "neg") & (split == "cal")
    test = (who == "neg") & (split == "test")
    tgt = np.array([src_index[m["j"]] if m["who"] == "src" else -1 for m in qmeta])
    correct = is_src & (arg == tgt)
    groups = sorted({qmeta[r]["group"] for r in np.where(is_src)[0]})
    gsel = {g: is_src & np.array([m.get("group") == g for m in qmeta]) for g in groups}
    ai = np.array([m.get("kind") == "ai" for m in qmeta])
    res = {}
    for k, v in st.items():
        thr = float(v[cal].max()) if cal.any() else float("inf")
        linked = correct & (v >= thr)
        fl = test & (v >= thr)
        res[k] = {"threshold": thr, "n_src": int(is_src.sum()), "top1_total": int(correct.sum()),
                  "linked_total": int(linked.sum()), "test_queries": int(test.sum()),
                  "test_false_links": int(fl.sum()), "test_false_links_ai": int((fl & ai).sum()),
                  "by_group": {g: {"n": int(s.sum()), "top1": int(correct[s].sum()), "linked": int(linked[s].sum())}
                               for g, s in gsel.items()},
                  "by_post": {p: int((linked & np.array([m.get("post") == p for m in qmeta])).sum())
                              for p in POSTS}}
    return res


def analyze(src, neg, search=True, max_k=4):
    qmeta = [dict(m, who="src") for m in src["meta"]] + [dict(m, who="neg") for m in neg["meta"]]
    scores = {m: np.concatenate([src["scores"][m], neg["scores"][m]]) for m in BASE}
    derived, z = derive(scores)
    allm = {**scores, **derived}
    idx = src["index"]
    out = {"order": BASE + list(derived), "methods": {}}
    for m, S in allm.items():
        out["methods"][m] = {part: evaluate(S, qmeta, idx, part) for part in ("dev", "test", "all")}
    if search:
        rows = [r for r, m in enumerate(qmeta) if not (m["who"] == "neg" and m["split"] == "test")]
        sub = [qmeta[r] for r in rows]
        Zs = {p: z(p)[rows] if p in scores else H.zrows(derived[p])[rows] for p in SEARCH_POOL}
        found = []
        for k in range(1, max_k + 1):
            for combo in itertools.combinations(SEARCH_POOL, k):
                S = Zs[combo[0]] if k == 1 else np.mean([Zs[p] for p in combo], 0)
                for stat, v in evaluate(S, sub, idx, "dev").items():
                    found.append({"combo": list(combo), "stat": stat, "dev_linked": v["linked_total"],
                                  "dev_top1": v["top1_total"]})
        found.sort(key=lambda x: (-x["dev_linked"], -x["dev_top1"], len(x["combo"])))
        best = found[0]
        S = np.mean([z(p) if p in scores else H.zrows(derived[p]) for p in best["combo"]], 0)
        out["chosen"] = {"combo": best["combo"], "stat": best["stat"],
                         "result": {part: evaluate(S, qmeta, idx, part)[best["stat"]] for part in ("dev", "test", "all")}}
        out["search_top"] = found[:15]
    return out


def chosen_scores(scores, combo):
    """z-averaged score matrix of a fusion over base/derived methods (used for figures)."""
    derived, z = derive(scores)
    return np.mean([z(p) if p in scores else H.zrows(derived[p]) for p in combo], 0)


# ───────────────────────────── report ──────────────────────────────────────

def _c(r, g):
    b = r["by_group"].get(g)
    return f"{b['linked']} ({b['top1']})" if b else "-"


def report_md(A, meta) -> str:
    M_ = A["methods"]
    groups = sorted(M_["phash"]["test"]["margin"]["by_group"])
    n_t = M_["phash"]["test"]["margin"]["by_group"][groups[0]]["n"]
    n_a = M_["phash"]["all"]["margin"]["by_group"][groups[0]]["n"]
    gh = " | ".join(f"{g}" for g in groups)
    ch = A.get("chosen")
    L = [f"# AI lineage when the editing model is closed: {meta['phase']}", "",
         f"{meta['date']} on {meta['gpu']}. {meta.get('note', '')}", "",
         "Nano Banana and ChatGPT do not publish their weights, so Mist's DDIM-inversion tracer cannot run "
         "on their edits. This test stands in for them with open models Mist never inverts (SDXL-Turbo, "
         "SD-Turbo) and tries to **rebuild a likely original** with open tools (InstructPix2Pix \"undo\", "
         "caption + depth ControlNet redraw), then looks the rebuilt guess up in a 500-photo registry "
         "(random guess: 1 in 500). " + meta["setup"], "",
         "Cells: **linked** (right photo on top *and* above the cut-off), top-1 correct in brackets. "
         "Cut-off = highest score any calibration negative reached; false links are counted on separate "
         "test negatives (unrelated photos, half AI-edited by the same stand-ins, all rebuilt the same way).", ""]
    if ch:
        r = ch["result"]["test"]
        b = {k: M_[k]["test"][s] for k, s in BASELINES.items()}
        L += ["## Headline (test half: sources 30-59, never used to choose anything)", "",
              f"Chosen on the development half: `{' + '.join(ch['combo'])}`, score `{ch['stat']}`.", "",
              f"| method | {gh} | linked of {r['n_src']} | false links / test queries |",
              "|---|" + "---|" * len(groups) + "---|---|"]
        for name, rr in [("phash (Mist default)", b["phash"]), ("adopt (current best, inversion)", b["adopt"]),
                         ("**chosen rebuild fusion**", r)]:
            L.append(f"| {name} | " + " | ".join(_c(rr, g) for g in groups) +
                     f" | {rr['linked_total']} | {rr['test_false_links']} / {rr['test_queries']} |")
        L += ["", f"{n_t} queries per column (30 sources x 2 prompts x 3 ways of sharing).", ""]
    L += ["## Every method, all 60 sources", "",
          "Named methods and fusions were fixed before the run; the score type shown is the best on the "
          "development half (pHash and `adopt` keep the heavy test's `margin`). Numbers on all 60 sources "
          f"({n_a} queries per column) are comparable with the heavy test's SDXL-Turbo columns.", "",
          f"| method | score | {gh} | linked | false links / test queries |",
          "|---|---|" + "---|" * len(groups) + "---|---|"]
    for m in A["order"]:
        if m in BASELINES:
            s = BASELINES[m]
        else:
            s = max(STATS, key=lambda k: (M_[m]["dev"][k]["linked_total"], M_[m]["dev"][k]["top1_total"]))
        r = M_[m]["all"][s]
        L.append(f"| {m} | {s} | " + " | ".join(_c(r, g) for g in groups) +
                 f" | {r['linked_total']} | {r['test_false_links']} / {r['test_queries']} |")
    if "search_top" in A:
        L += ["", "## Search on the development half (sources 0-29, calibration negatives only)", "",
              "| methods | score | dev linked | dev top-1 |", "|---|---|---|---|"]
        for f in A["search_top"][:10]:
            L.append(f"| {' + '.join(f['combo'])} | {f['stat']} | {f['dev_linked']} | {f['dev_top1']} |")
    L += ["", "## Setup", ""] + [f"- {x}" for x in meta["setup_lines"]] + [f"- {meta['cost']}", ""]
    return "\n".join(L)
