"""Re-measure the pHash margin cut-off that `lineage.trace()` uses (PHASH_MARGIN_DEFAULT).

trace()'s fingerprint route links an image to the registered photo whose pHash is closest,
when that photo leads the runner-up by at least the cut-off: margin = (d2 - d1) / 128 for
Hamming distances d1 <= d2 of 256-bit hashes, linked if margin >= cut-off. The 17-bit default
was picked after seeing 160 negatives; the heavy-edit test (2026-12-10) then needed 28 bits
on fresh photos.

Rule, fixed before the run: the new default is the smallest whole number of bits b such that
no *calibration* negative reaches a margin of b bits. Calibration and test negatives are
separate sets of fresh unrelated photos never used before; the test set only counts false
links. Sources are only used to show what each cut-off still traces.

Registry: the 500 photos of the heavy-edit test (registry photos 60-119 protected and used as
sources). Queries:
    sources    60 photos x AI edits (SD 1.5 at 0.3/0.5/0.7/0.9, SDXL-Turbo at 0.5/0.7) x
               2 prompts x 3 ways of sharing, plus the untouched photo shared 3 ways
    negatives  N_CAL + N_TEST fresh photos, each queried once AI-edited (cycling through the
               same edits, prompts and sharing) and once untouched

Run on Modal through scripts/modal_phash_cutoff.py. Every query's (best, d1, d2) is kept in the
JSON, so the table can be recomputed on a CPU for any cut-off.
"""
from __future__ import annotations

import math

import numpy as np

from scripts import eval_lineage as B
from scripts import eval_lineage_heavy as H

SOURCES = tuple(range(60, 120))       # registry indices of the sources (protected)
SEED_SRC, SEED_NEG = 90_000, 95_000
EDITS = (("sd15", 0.3), ("sd15", 0.5), ("sd15", 0.7), ("sd15", 0.9),
         ("sdxl-turbo", 0.5), ("sdxl-turbo", 0.7))
N_CAL, N_TEST = 2000, 2000
BITS = (17, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40)
OLD_BITS = 17


class Editors(H.Models):
    """Only the img2img pipelines (no CLIP / DINOv2 / inversion): H.Models.edit unchanged."""

    def __init__(self, device="cuda"):   # noqa: D107 - deliberately skips H.Models.__init__
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
        self.torch, self.device = torch, device
        self.sd = StableDiffusionImg2ImgPipeline.from_pretrained(
            H.SD15, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to(device)
        self.sd.set_progress_bar_config(disable=True)
        self.turbo = None


# ───────────────────────────── jobs ─────────────────────────────────────────

def group_of(edit):
    return "untouched" if edit is None else f"{edit[0]}@{edit[1]}"


def source_jobs():
    jobs = []
    for mdl, s in EDITS:
        for p in B.PROMPTS:
            for post in B.POSTS:
                for j, i in enumerate(SOURCES):
                    jobs.append({"photo": i, "edit": (mdl, s, p), "seed": SEED_SRC + j, "post": post,
                                 "j": j, "kind": "ai"})
    for post in B.POSTS:
        for j, i in enumerate(SOURCES):
            jobs.append({"photo": i, "edit": None, "seed": None, "post": post, "j": j, "kind": "plain"})
    return jobs


def negative_jobs(n=N_CAL + N_TEST):
    prompts = list(B.PROMPTS)
    jobs = []
    for k in range(n):
        split = "cal" if k < N_CAL else "test"
        mdl, s = EDITS[k % len(EDITS)]
        p = prompts[(k // len(EDITS)) % 2]
        jobs.append({"photo": k, "edit": (mdl, s, p), "seed": SEED_NEG + k, "post": B.POSTS[k % 3],
                     "split": split, "j": k, "kind": "ai"})
        jobs.append({"photo": k, "edit": None, "seed": None, "post": B.POSTS[(k + 1) % 3],
                     "split": split, "j": k, "kind": "plain"})
    return jobs


def make_queries(M, inputs, jobs):
    """AI edit (if any) + sharing for each job; identical (photo, edit, seed) generate once."""
    out = [None] * len(jobs)
    groups: dict = {}
    for k, jb in enumerate(jobs):
        if jb["edit"] is None:
            out[k] = inputs[k]
        else:
            groups.setdefault(jb["edit"], []).append(k)
    for (mdl, s, p), ks in groups.items():
        uniq: dict = {}
        for k in ks:
            uniq.setdefault((jobs[k]["photo"], jobs[k]["seed"]), []).append(k)
        keys = list(uniq)
        gen = M.edit(mdl, [inputs[uniq[u][0]] for u in keys], s, B.PROMPTS[p], [u[1] for u in keys])
        for u, g in zip(keys, gen):
            for k in uniq[u]:
                out[k] = g
    return [B.POST_FN[jb["post"]](o) for jb, o in zip(jobs, out)]


# ───────────────────────────── pHash scoring ────────────────────────────────

class PHashRegistry(B.PHashMultiView):
    """The registry's multi-view pHash as trace() searches it: per registered photo, the
    smallest Hamming distance between any of its views and any dihedral variant of the query."""

    def distances(self, img):
        d = np.full(self.n, 999, np.int32)
        for v in self.FP.dihedral_variants(img):
            x = self.FP._POP[self.mat ^ np.frombuffer(self.FP.phash256(v), np.uint8)[None]].sum(1)
            np.minimum.at(d, self.owner, x)
        return d

    def best_two(self, imgs):
        """(index of best, d1, d2) per query; margin in bits = d2 - d1."""
        best, d1, d2 = [], [], []
        for im in imgs:
            d = self.distances(im)
            o = np.argsort(d, kind="stable")[:2]
            best.append(int(o[0]))
            d1.append(int(d[o[0]]))
            d2.append(int(d[o[1]]))
        return best, d1, d2


def score_queries(ph, qimgs, jobs, chunk=200):
    best, d1, d2 = [], [], []
    for i in range(0, len(qimgs), chunk):
        b, a, c = ph.best_two(qimgs[i:i + chunk])
        best += b
        d1 += a
        d2 += c
    meta = [{"group": group_of(None if jb["edit"] is None else jb["edit"][:2]),
             "prompt": None if jb["edit"] is None else jb["edit"][2], "post": jb["post"], "j": jb["j"],
             "split": jb.get("split"), "kind": jb["kind"]} for jb in jobs]
    return {"meta": meta, "best": best, "d1": d1, "d2": d2}


# ───────────────────────────── analysis (CPU) ───────────────────────────────

def upper95(k, n):
    """One-sided 95% upper bound on a rate after k events in n trials (Clopper-Pearson)."""
    if n == 0:
        return float("nan")
    if k == 0:
        return 1 - 0.05 ** (1 / n)
    lo, hi = k / n, 1.0
    for _ in range(60):     # bisect P(X <= k | p) = 0.05
        mid = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k + 1))
        lo, hi = (mid, hi) if cdf > 0.05 else (lo, mid)
    return hi


def analyze(src, neg, bits=BITS):
    """src/neg as returned by score_queries (src with "index": registry index per source j)."""
    sm = np.array([b - a for a, b in zip(src["d1"], src["d2"])])
    nm = np.array([b - a for a, b in zip(neg["d1"], neg["d2"])])
    correct = np.array([b == src["index"][m["j"]] for b, m in zip(src["best"], src["meta"])])
    cal = np.array([m["split"] == "cal" for m in neg["meta"]])
    test = ~cal
    ai = np.array([m["kind"] == "ai" for m in neg["meta"]])
    jn = np.array([m["j"] for m in neg["meta"]])
    max_cal = int(nm[cal].max()) if cal.any() else 0
    chosen = max_cal + 1
    groups = sorted({m["group"] for m in src["meta"]}, key=lambda g: (g == "untouched", g))
    gsel = {g: np.array([m["group"] == g for m in src["meta"]]) for g in groups}
    rows = {}
    for b in sorted(set(bits) | {chosen, OLD_BITS}):
        lk = correct & (sm >= b)
        fl = nm >= b
        rows[b] = {"cal_false": int((fl & cal).sum()), "test_false": int((fl & test).sum()),
                   "test_false_ai": int((fl & test & ai).sum()),
                   "test_false_photos": len(set(jn[fl & test].tolist())),
                   "test_upper95": upper95(int((fl & test).sum()), int(test.sum())),
                   "linked": {g: int(lk[gsel[g]].sum()) for g in groups}}
    by_post = {}
    for g in groups:
        for post in B.POSTS:
            sel = gsel[g] & np.array([m["post"] == post for m in src["meta"]])
            by_post[f"{g}|{post}"] = {"n": int(sel.sum()), "top1": int(correct[sel].sum()),
                                      "old": int((correct & (sm >= OLD_BITS))[sel].sum()),
                                      "new": int((correct & (sm >= chosen))[sel].sum())}
    hist_cal = np.bincount(nm[cal], minlength=max_cal + 1).tolist() if cal.any() else []
    hist_test = np.bincount(nm[test], minlength=1).tolist() if test.any() else []
    return {"max_cal_bits": max_cal, "chosen_bits": chosen, "rows": rows, "groups": groups,
            "n": {g: int(gsel[g].sum()) for g in groups}, "top1": {g: int(correct[gsel[g]].sum()) for g in groups},
            "cal_queries": int(cal.sum()), "test_queries": int(test.sum()),
            "test_photos": len(set(jn[test].tolist())), "by_post": by_post,
            "neg_margin_hist": {"cal": hist_cal, "test": hist_test}}


def report_md(A, meta) -> str:
    g = A["groups"]
    c = A["chosen_bits"]
    r = A["rows"]
    L = ["# pHash cut-off for `trace()`, re-measured on fresh photos", "",
         f"{meta['date']} on {meta['gpu']}. {meta.get('note', '')}", "",
         "trace() links an image to the registered photo with the closest pHash when that photo leads the "
         "runner-up by at least the cut-off (in bits of the 256-bit hash). The registry holds 500 photos. "
         f"Rule fixed before the run: the new default is the smallest cut-off that no calibration negative "
         f"reaches. {A['cal_queries']} calibration queries ({A['cal_queries'] // 2} photos) set it; "
         f"{A['test_queries']} test queries ({A['test_photos']} other photos) only count false links.", "",
         f"**Result: {c} bits** (the highest calibration negative reached {A['max_cal_bits']}). On the test "
         f"negatives it gave {r[c]['test_false']} false links in {A['test_queries']} queries "
         f"({r[c]['test_false_photos']} photos; 95% upper bound {r[c]['test_upper95'] * 1e3:.2f} per 1,000 "
         f"queries). The old 17-bit default gave {r[OLD_BITS]['test_false']}.", "",
         "Linked = the right photo is first and leads by at least the cut-off. Sources: 60 photos x 2 prompts "
         "x 3 ways of sharing per AI edit; untouched: 60 photos x 3 ways of sharing.", "",
         "| cut-off (bits) | false links, calibration | false links, test | " +
         " | ".join(f"{x} (of {A['n'][x]})" for x in g) + " |",
         "|---|---|---|" + "---|" * len(g)]
    for b, v in r.items():
        tag = " **(new default)**" if b == c else (" (old default)" if b == OLD_BITS else "")
        L.append(f"| {b}{tag} | {v['cal_false']} / {A['cal_queries']} | {v['test_false']} / {A['test_queries']} | "
                 + " | ".join(str(v["linked"][x]) for x in g) + " |")
    L.append("| right photo first, any lead | | | " + " | ".join(str(A["top1"][x]) for x in g) + " |")
    L += ["", f"## By way of sharing (linked at 17 bits → {c} bits, of right-photo-first)", "",
          "| edit | none | jpeg75 | reshare |", "|---|---|---|---|"]
    for x in g:
        cells = [A["by_post"][f"{x}|{p}"] for p in B.POSTS]
        L.append(f"| {x} | " + " | ".join(f"{q['old']} → {q['new']} of {q['top1']}" for q in cells) + " |")
    L += ["", "## Setup", ""] + [f"- {x}" for x in meta["setup_lines"]] + [f"- {meta['cost']}", ""]
    return "\n".join(L)
