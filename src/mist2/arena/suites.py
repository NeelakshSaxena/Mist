"""ARENA v0 suites (CPU): the watermark and the finder.

watermark  embed a tag in every image, transform it, and ask: is the correct id
           verified? Unmarked images go through the same transforms to count
           false verifications.
finder     register one group-disjoint half through pipeline.protect (no cloak),
           query transformed copies of it and of the other half, and ask: is
           the registered image found, and do unregistered images get flagged?
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import results as R
from . import stats as S
from .data import Dataset, split
from .transforms import TRANSFORMS

KEY = b"mist-arena-key-v0-not-secret"


def _cell(succ, groups):
    succ = [int(bool(x)) for x in succ]
    return S.rate(sum(succ), len(succ), succ, groups)


def watermark(ds: Dataset, transforms: list[str], strength: float | None = None,
              seed: int = 0) -> dict:
    from .. import watermark as W
    strength = strength if strength is not None else W.DEFAULT_STRENGTH
    cfg = {"suite": "watermark", "transforms": transforms, "strength": strength,
           "detector": "watermark.detect(search_shift=False)", "key": "fixed public test key"}
    man = ds.manifest()
    res = R.new_result("watermark", cfg, man, {"split": seed, "noise": 1})
    t0 = time.time()
    items = sorted(ds.items, key=lambda i: i.id)
    groups = [i.group for i in items]
    marked, psnr = {}, []
    for n, it in enumerate(items):
        wm = W.embed(ds.images[it.id], KEY, 1000 + n, strength)
        marked[it.id] = (1000 + n, wm)
        psnr.append(W.psnr(ds.images[it.id], wm))
    rows = []
    for name in transforms:
        fn = TRANSFORMS[name][1]
        ok, wrong, present, fp = [], [], [], []
        for it in items:
            iid, wm = marked[it.id]
            d = W.detect(fn(wm), KEY)
            ok.append(d.verified and d.image_id == iid)
            wrong.append(d.verified and d.image_id != iid)
            present.append(d.presence_p < 1e-6)
            u = W.detect(fn(ds.images[it.id]), KEY)
            fp.append(u.verified)
        rows.append({"transform": name, "family": TRANSFORMS[name][0],
                     "correct_id": _cell(ok, groups), "wrong_id": _cell(wrong, groups),
                     "presence": _cell(present, groups), "false_verify_unmarked": _cell(fp, groups)})
    res["metrics"] = {"psnr_db": {"mean": float(np.mean(psnr)), "min": float(np.min(psnr))},
                      "rows": rows}
    return R.finish(res, time.time() - t0), man


def finder(ds: Dataset, transforms: list[str], seed: int = 0, max_hamming: int = 64) -> dict:
    from .. import finder as F
    from .. import pipeline
    from ..registry import Registry, generate_owner_keys
    sides = split(ds, {"registered": 0.5, "unregistered": 0.5}, seed)
    reg_ds, neg_ds = sides["registered"], sides["unregistered"]
    if not reg_ds.items or not neg_ds.items:
        raise ValueError("finder suite needs at least two groups")
    cfg = {"suite": "finder", "transforms": transforms, "max_hamming": max_hamming,
           "split": "group-disjoint 50/50", "protect": "pipeline.protect, watermark only (no cloak)"}
    man = ds.manifest()
    res = R.new_result("finder", cfg, man, {"split": seed})
    res["dataset"]["registered_groups"] = reg_ds.groups()
    res["dataset"]["unregistered_groups"] = neg_ds.groups()
    t0 = time.time()
    reg = Registry()
    owner, _ = generate_owner_keys()
    pub = {}
    for it in sorted(reg_ds.items, key=lambda i: i.id):
        r = pipeline.protect(ds.images[it.id], KEY, owner, reg, vae=None)
        pub[it.id] = (r.image_id, r.image)
    pos_items = sorted(reg_ds.items, key=lambda i: i.id)
    neg_items = sorted(neg_ds.items, key=lambda i: i.id)
    rows = []
    for name in transforms:
        fn = TRANSFORMS[name][1]
        found, verified, routes = [], [], {}
        for it in pos_items:
            iid, img = pub[it.id]
            f = F.check_image(it.id, fn(img), reg, KEY, max_hamming)
            found.append(f is not None and f.image_id == iid)
            verified.append(f is not None and f.image_id == iid and f.verified)
            routes[f.route if f else "missed"] = routes.get(f.route if f else "missed", 0) + 1
        flagged, false_ver = [], []
        for it in neg_items:
            f = F.check_image(it.id, fn(ds.images[it.id]), reg, KEY, max_hamming)
            flagged.append(f is not None)
            false_ver.append(f is not None and f.verified)
        rows.append({"transform": name, "family": TRANSFORMS[name][0],
                     "found": _cell(found, [i.group for i in pos_items]),
                     "found_and_verified": _cell(verified, [i.group for i in pos_items]),
                     "routes": routes,
                     "unregistered_flagged": _cell(flagged, [i.group for i in neg_items]),
                     "unregistered_false_verify": _cell(false_ver, [i.group for i in neg_items])})
    res["metrics"] = {"registered": len(pos_items), "unregistered": len(neg_items), "rows": rows}
    return R.finish(res, time.time() - t0), man


SUITES = {"watermark": watermark, "finder": finder}
