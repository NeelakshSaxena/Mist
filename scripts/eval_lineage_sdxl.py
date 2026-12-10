"""SDXL inversion test: can Mist trace heavy SDXL edits by running them backwards through SDXL,
the way it already does with Stable Diffusion 1.5?

Today's tracer (docs/results/2026-12-10-ai-lineage-heavy-full.md) inverts every query through
SD 1.5. That finds most SD 1.5 edits but few SDXL-Turbo ones (29 of 360 at strength 0.7,
none at 0.9), because SDXL has its own VAE and UNet. SDXL's weights are open, so this test adds
DDIM inversion through SDXL and asks whether it closes the gap without new false links.

Edits (same photos and seeds as the full heavy test, so the numbers are comparable):
    sd15        SD 1.5 img2img, 25 steps (control: the new features must not hurt it)
    sdxl-turbo  SDXL-Turbo img2img, 10 steps
at strength 0.7 / 0.9, prompts "photo" / "oil", shared as none / JPEG 75 / re-share.

New features of every query (the tracer does not know which model made it):
    xl_lat0     the query's SDXL latent (SDXL VAE, fp32), centred / high-passed
    xlt<t>      DDIM inversion through SDXL-Turbo's UNet to t = 499 / 699 / 899
    xlb<t>      the same through the SDXL 1.0 base UNet (the family's parent model)
each compared with the registry photos' clean SDXL latents over Mist's 8 registry views.

Honest split as in the closed-model test: fusions are chosen on sources 0-29 with calibration
negatives only and reported on sources 30-59 with separate test negatives.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from scripts import eval_lineage as B
from scripts import eval_lineage_closed as C
from scripts import eval_lineage_heavy as H

EDITORS = ("sd15", "sdxl-turbo")
STRENGTHS = H.STRENGTHS
PROMPTS = B.PROMPTS
POSTS = B.POSTS
SDXL_TURBO = B.SDXL_TURBO
SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
XL_LEVELS = (499, 699, 899)               # SDXL-Turbo img2img (10 trailing steps) starts at 699 / 899
XL_GRID = tuple(range(19, 900, 40))       # 19, 59, ..., 899: 22 DDIM steps, hits every level
XL_SIZE = 512
N_REG = 500
SRC_FIRST, N_SRC, SRC_SEED = C.SRC_FIRST, C.N_SRC, C.SRC_SEED
DEV_SOURCES = N_SRC // 2
N_CAL, N_TEST = 300, 900
SMOKE = {"sources": 4, "cal": 8, "test": 8}
STATS = H.STATS
INVERTERS = {"xlt": "turbo", "xlb": "base"}

# method -> (query feature key, registry feature key)
SPECS = dict(H.SPECS)
SPECS["edge32"] = ("edge32", "edge32")
SPECS["xl_lat0"] = ("xl_lat0", "xl_lat")
SPECS["xl_lat0_hp"] = ("xl_lat0_hp", "xl_lat_hp")
for _p in INVERTERS:
    for _t in XL_LEVELS:
        SPECS[f"{_p}{_t}"] = (f"{_p}{_t}", "xl_lat")
        SPECS[f"{_p}{_t}_hp"] = (f"{_p}{_t}_hp", "xl_lat_hp")
BASE = ["phash"] + list(SPECS)
MAXOF = dict(H.MAXOF)
for _p in INVERTERS:
    MAXOF[_p] = [f"{_p}{t}" for t in XL_LEVELS]
    MAXOF[f"{_p}_hp"] = [f"{_p}{t}_hp" for t in XL_LEVELS]
# Named before any result was seen.
FUSIONS = {
    "adopt": ["lab8", "lab16", "inv", "inv_hp"],             # Mist's current best (baseline)
    "xl_turbo": ["xlt", "xlt_hp"],
    "xl_base": ["xlb", "xlb_hp"],
    "adopt_xlt": ["lab8", "lab16", "xlt", "xlt_hp"],          # adopt's recipe, SDXL-Turbo inversion
    "adopt_xlb": ["lab8", "lab16", "xlb", "xlb_hp"],          # adopt's recipe, SDXL base inversion
    "both_xlt": ["lab8", "lab16", "inv", "inv_hp", "xlt", "xlt_hp"],
    "both_xlb": ["lab8", "lab16", "inv", "inv_hp", "xlb", "xlb_hp"],
}
# "Try each model family, keep the best": per-query standardised max over family fusions.
FAMILY_MAX = {"family_max_t": ["adopt", "adopt_xlt"], "family_max_b": ["adopt", "adopt_xlb"]}
BASELINES = {"phash": "margin", "adopt": "margin"}           # score types fixed by the heavy test
SEARCH_POOL = ["phash", "lab8", "lab16", "lat0", "edge32", "inv", "inv_hp",
               "xl_lat0", "xlt", "xlt_hp", "xlb", "xlb_hp"]


# ───────────────────────────── jobs (CPU) ───────────────────────────────────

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
    jobs = []
    for k in range(n_cal + n_test):
        split = "cal" if k < n_cal else "test"
        ed, s, p = EDITORS[k % 2], STRENGTHS[(k // 2) % 2], list(PROMPTS)[(k // 4) % 2]
        jobs.append({"photo": ("new", k), "edit": (ed, s, p), "seed": 90_000 + k, "post": POSTS[k % 3],
                     "split": split, "j": k, "kind": "ai"})
        jobs.append({"photo": ("new", k), "edit": None, "seed": None, "post": POSTS[(k + 1) % 3],
                     "split": split, "j": k, "kind": "plain"})
    return jobs


# ───────────────────────────── models (GPU) ────────────────────────────────

class Models(H.Models):
    """H.Models (SD 1.5 + SDXL-Turbo editors, CLIP, DINOv2) + SDXL inversion."""

    def __init__(self, device="cuda"):
        super().__init__(device)
        self.xl = None

    def load_xl(self, base=True):
        import torch
        from diffusers import AutoencoderKL, AutoPipelineForImage2Image, UNet2DConditionModel
        if self.turbo is None:
            self.turbo = AutoPipelineForImage2Image.from_pretrained(
                SDXL_TURBO, torch_dtype=torch.float16, variant="fp16").to(self.device)
            self.turbo.set_progress_bar_config(disable=True)
        vae = AutoencoderKL.from_pretrained(SDXL_TURBO, subfolder="vae", torch_dtype=torch.float32).to(self.device)
        with torch.inference_mode():
            pe, _, pooled, _ = self.turbo.encode_prompt("", device=self.device, num_images_per_prompt=1,
                                                         do_classifier_free_guidance=False)
        unets = {"turbo": self.turbo.unet}
        if base:
            unets["base"] = UNet2DConditionModel.from_pretrained(
                SDXL_BASE, subfolder="unet", torch_dtype=torch.float16, variant="fp16").to(self.device)
        ab = self.turbo.scheduler.alphas_cumprod.to(self.device, torch.float32)
        ids = torch.tensor([[XL_SIZE, XL_SIZE, 0, 0, XL_SIZE, XL_SIZE]], device=self.device, dtype=torch.float16)
        self.xl = {"vae": vae, "scale": vae.config.scaling_factor, "pe": pe, "pooled": pooled, "ids": ids,
                   "unets": unets, "ab": ab}
        # the editor pipeline's VAE / text encoders are no longer needed on the GPU
        self.turbo.vae.to("cpu")
        self.turbo.text_encoder.to("cpu")
        self.turbo.text_encoder_2.to("cpu")
        torch.cuda.empty_cache()


def xl_latents(M, imgs, batch=8):
    import torch
    X = M.xl
    out = []
    with torch.inference_mode():
        for i in range(0, len(imgs), batch):
            px = H._tensor([H.to512(x) for x in imgs[i:i + batch]], XL_SIZE, (0.5,) * 3, (0.5,) * 3, M.device)
            out.append(X["vae"].encode(px.float()).latent_dist.mean.float() * X["scale"])
    return torch.cat(out)


def xl_invert(M, z0, which, batch=8):
    """DDIM inversion through an SDXL UNet with an empty prompt, no guidance, along XL_GRID."""
    import torch
    X = M.xl
    unet, ab = X["unets"][which], X["ab"]
    outs = {t: [] for t in XL_LEVELS}
    with torch.inference_mode():
        for i in range(0, len(z0), batch):
            z = z0[i:i + batch].float()
            n = len(z)
            cond = {"text_embeds": X["pooled"].expand(n, -1), "time_ids": X["ids"].expand(n, -1)}
            pe = X["pe"].expand(n, -1, -1)
            for t, tn in zip(XL_GRID[:-1], XL_GRID[1:]):
                eps = unet(z.half(), t, encoder_hidden_states=pe, added_cond_kwargs=cond).sample.float()
                a, an = ab[t], ab[tn]
                x0 = (z - (1 - a).sqrt() * eps) / a.sqrt()
                z = an.sqrt() * x0 + (1 - an).sqrt() * eps
                if tn in outs:
                    outs[tn].append(z.clone())
    return {t: torch.cat(v) for t, v in outs.items()}


def xl_query_feats(M, imgs):
    q = [H.to512(i) for i in imgs]
    z = xl_latents(M, q)
    f = {}
    f["xl_lat0"], f["xl_lat0_hp"] = H.lat_feats(z)
    for p, which in INVERTERS.items():
        if which in M.xl["unets"]:
            for t, zt in xl_invert(M, z, which).items():
                f[f"{p}{t}"], f[f"{p}{t}_hp"] = H.lat_feats(zt)
    return f


def xl_registry_feats(M, imgs):
    n, V = len(imgs), len(H.VIEWS)
    views = [H.view(im, *v) for im in imgs for v in H.VIEWS]
    c, hp = H.lat_feats(xl_latents(M, views))
    return {"xl_lat": c.reshape(n, V, -1), "xl_lat_hp": hp.reshape(n, V, -1)}


def process(M, qimgs, reg_imgs, reg_feats):
    """Every method's scores for already-edited, already-shared query images."""
    tm = {}
    t = time.time()
    qf, _ = H.query_features(M, qimgs)
    qf["edge32"] = C.edge_feats(qimgs)
    tm["sd15_features_s"] = time.time() - t
    t = time.time()
    qf.update(xl_query_feats(M, qimgs))
    tm["xl_features_s"] = time.time() - t
    t = time.time()
    specs = {m: v for m, v in SPECS.items() if v[0] in qf}
    sc = C.score_specs(M, qf, reg_feats, specs)
    sc["phash"] = H.PHashFull(reg_imgs).scores(qimgs)
    tm["scoring_s"] = time.time() - t
    return sc, tm


# ───────────────────────────── analysis (CPU) ──────────────────────────────

def derive(scores):
    Z, derived = {}, {}

    def z(m):
        if m not in Z:
            Z[m] = H.zrows(scores[m] if m in scores else derived[m])
        return Z[m]

    for name, parts in MAXOF.items():
        if all(p in scores for p in parts):
            derived[name] = np.max(np.stack([z(p) for p in parts]), 0)
    for name, parts in FUSIONS.items():
        if all(p in scores or p in derived for p in parts):
            derived[name] = np.mean([z(p) for p in parts], 0)
    for name, parts in FAMILY_MAX.items():
        if all(p in derived for p in parts):
            derived[name] = np.max(np.stack([z(p) for p in parts]), 0)
    return derived, z


def analyze(src, neg, search=True, max_k=4):
    qmeta = [dict(m, who="src") for m in src["meta"]] + [dict(m, who="neg") for m in neg["meta"]]
    base = [m for m in BASE if m in src["scores"]]
    scores = {m: np.concatenate([src["scores"][m], neg["scores"][m]]) for m in base}
    derived, z = derive(scores)
    allm = {**scores, **derived}
    idx = src["index"]
    out = {"order": base + list(derived), "methods": {}}
    for m, S in allm.items():
        out["methods"][m] = {part: C.evaluate(S, qmeta, idx, part) for part in ("dev", "test", "all")}
    if search:
        pool = [p for p in SEARCH_POOL if p in allm]
        rows = [r for r, m in enumerate(qmeta) if not (m["who"] == "neg" and m["split"] == "test")]
        sub = [qmeta[r] for r in rows]
        Zs = {p: z(p)[rows] for p in pool}
        found = []
        for k in range(1, max_k + 1):
            for combo in itertools.combinations(pool, k):
                S = Zs[combo[0]] if k == 1 else np.mean([Zs[p] for p in combo], 0)
                for stat, v in C.evaluate(S, sub, idx, "dev").items():
                    found.append({"combo": list(combo), "stat": stat, "dev_linked": v["linked_total"],
                                  "dev_top1": v["top1_total"]})
        # named family-max fusions compete too (they are not plain means)
        for name in FAMILY_MAX:
            if name in derived:
                for stat, v in C.evaluate(derived[name][rows], sub, idx, "dev").items():
                    found.append({"combo": [name], "stat": stat, "dev_linked": v["linked_total"],
                                  "dev_top1": v["top1_total"]})
        found.sort(key=lambda x: (-x["dev_linked"], -x["dev_top1"], len(x["combo"])))
        best = found[0]
        S = allm[best["combo"][0]] if len(best["combo"]) == 1 else np.mean([z(p) for p in best["combo"]], 0)
        out["chosen"] = {"combo": best["combo"], "stat": best["stat"],
                         "result": {part: C.evaluate(S, qmeta, idx, part)[best["stat"]]
                                    for part in ("dev", "test", "all")}}
        out["search_top"] = found[:15]
    return out


# ───────────────────────────── report ──────────────────────────────────────

def _best_stat(M_, m):
    if m in BASELINES:
        return BASELINES[m]
    return max(STATS, key=lambda k: (M_[m]["dev"][k]["linked_total"], M_[m]["dev"][k]["top1_total"]))


def report_md(A, meta) -> str:
    M_ = A["methods"]
    groups = sorted(M_["phash"]["test"]["margin"]["by_group"])
    n_t = M_["phash"]["test"]["margin"]["by_group"][groups[0]]["n"]
    n_a = M_["phash"]["all"]["margin"]["by_group"][groups[0]]["n"]
    gh = " | ".join(groups)
    ch = A.get("chosen")
    L = [f"# AI lineage through SDXL inversion: {meta['phase']}", "",
         f"{meta['date']} on {meta['gpu']}. {meta.get('note', '')}", "",
         "Mist's tracer runs every query backwards through SD 1.5 (DDIM inversion). That finds most SD 1.5 "
         "edits but few SDXL ones, because SDXL has its own VAE and UNet. SDXL's weights are open, so this "
         "test adds inversion through SDXL-Turbo's UNet (`xlt`) and through the SDXL 1.0 base UNet (`xlb`), "
         "compared with the registry photos' SDXL latents, and asks whether that closes the gap "
         "(500-photo registry, random guess 1 in 500). " + meta["setup"], "",
         "Cells: **linked** (right photo on top *and* above the cut-off), top-1 correct in brackets. "
         "Cut-off = highest score any calibration negative reached; false links are counted on separate "
         "test negatives (unrelated photos, half AI-edited by the same two models).", ""]
    if ch:
        r = ch["result"]["test"]
        rows = [("phash (Mist default)", M_["phash"]["test"]["margin"]),
                ("adopt (current best, SD 1.5 inversion)", M_["adopt"]["test"]["margin"])]
        for m in FAMILY_MAX:
            if m in M_:
                rows.append((f"{m} (named before the run)", M_[m]["test"][_best_stat(M_, m)]))
        rows.append((f"**chosen**: `{' + '.join(ch['combo'])}`, {ch['stat']}", r))
        L += ["## Headline (test half: sources 30-59, never used to choose anything)", "",
              f"| method | {gh} | linked of {r['n_src']} | false links / test queries |",
              "|---|" + "---|" * len(groups) + "---|---|"]
        for name, rr in rows:
            L.append(f"| {name} | " + " | ".join(C._c(rr, g) for g in groups) +
                     f" | {rr['linked_total']} | {rr['test_false_links']} / {rr['test_queries']} |")
        L += ["", f"{n_t} queries per column (30 sources x 2 prompts x 3 ways of sharing). The score type of a "
              "named fusion is the best on the development half.", ""]
    L += ["## Every method, all sources", "",
          "Score type shown is the best on the development half (pHash and `adopt` keep the heavy test's "
          f"`margin`). {n_a} queries per column; same photos and seeds as the full heavy test.", "",
          f"| method | score | {gh} | linked | false links / test queries |",
          "|---|---|" + "---|" * len(groups) + "---|---|"]
    for m in A["order"]:
        s = _best_stat(M_, m)
        r = M_[m]["all"][s]
        L.append(f"| {m} | {s} | " + " | ".join(C._c(r, g) for g in groups) +
                 f" | {r['linked_total']} | {r['test_false_links']} / {r['test_queries']} |")
    if "search_top" in A:
        L += ["", "## Search on the development half (sources 0-29, calibration negatives only)", "",
              "| methods | score | dev linked | dev top-1 |", "|---|---|---|---|"]
        for f in A["search_top"][:10]:
            L.append(f"| {' + '.join(f['combo'])} | {f['stat']} | {f['dev_linked']} | {f['dev_top1']} |")
    L += ["", "## Setup", ""] + [f"- {x}" for x in meta["setup_lines"]] + [f"- {meta['cost']}", ""]
    return "\n".join(L)
