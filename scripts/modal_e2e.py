"""Run the end-to-end test (scripts/eval_e2e.py) on Modal.

    modal run scripts/modal_e2e.py

Steps (volume `mist-hf-cache`):
  prepare  CPU  download N_SOURCES + N_NEG fresh Unsplash Lite photos no earlier test used
  protect  CPU  `pipeline.protect` the 100 sources and 4,900 filler photos (earlier tests' photos)
  build    CPU  register them into a 500- and a 5,000-photo registry file (as a user would)
  ai       GPU  AI-edit the protected sources and the unrelated photos, shared as JPEG 75
  trace    CPU  `lineage.trace()` every query against both registries
Only numbers come back. Writes docs/results/<date>-e2e.md / .json.
"""
import datetime as dt
import json
import os
import pathlib
import time

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
GPU = os.environ.get("MIST_MODAL_GPU", "L4")
L4_USD_PER_HOUR = 0.80           # Modal list price for an L4, December 2026
CPU_USD_PER_CORE_HOUR = 0.047    # Modal list price per physical core, approximately
MEM_USD_PER_GIB_HOUR = 0.008

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libgl1")
    .pip_install(
        "torch>=2.6", "torchvision",
        "diffusers>=0.30", "transformers>=4.44", "accelerate",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "pillow", "pyarrow", "huggingface_hub",
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-e2e", image=image)
EARLIER = ("/cache/lineage_photos", "/cache/lineage_heavy_negatives", "/cache/phash_cutoff_negatives")
FRESH = "/cache/e2e_photos"      # new: never used before
WORK = "/cache/e2e"
N_PROTECT_SHARDS, N_AI_SHARDS, N_TRACE_SHARDS = 8, 3, 12
OWNER_SEED = b"mist-e2e-owner-key-not-secret-01"   # 32 bytes: one test owner for every photo


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


def _fresh_files():
    from scripts import eval_e2e as E
    files = sorted(str(p) for p in pathlib.Path(FRESH).glob("*.png"))
    n = E.N_SOURCES + E.N_NEG
    assert len(files) >= n, f"only {len(files)} fresh photos"
    return files[:E.N_SOURCES], files[E.N_SOURCES:n]


def _pool():
    """The 5,000 photos to register: the 100 sources first, then earlier tests' photos."""
    from scripts import eval_e2e as E
    src, _ = _fresh_files()
    old = [str(p) for d in EARLIER for p in sorted(pathlib.Path(d).glob("*.png"))]
    need = E.N_LARGE - E.N_SOURCES
    assert len(old) >= need, f"only {len(old)} earlier photos"
    return src + old[:need]


@app.function(timeout=3600, volumes={"/cache": cache}, cpu=4)
def prepare(n: int) -> dict:
    """CPU only: fetch n unrelated photos whose ids no earlier test used."""
    _env()
    import random
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from scripts import eval_lineage as B
    used = {p.stem for d in EARLIER for p in pathlib.Path(d).glob("*.png")}
    os.makedirs(FRESH, exist_ok=True)
    have = sorted(pathlib.Path(FRESH).glob("*.png"))
    if len(have) < n:
        rows = []
        for shard in range(3):
            p = hf_hub_download("1aurent/unsplash-lite", f"data/train-0000{shard}-of-00003.parquet",
                                repo_type="dataset")
            rows += pq.read_table(p, columns=["photo"]).column("photo").to_pylist()
        rows = [r for r in rows if r.get("width") and r.get("height") and r["id"] not in used
                and max(r["width"], r["height"]) / min(r["width"], r["height"]) < 1.8]
        random.Random(23).shuffle(rows)

        def get(r):
            dst = os.path.join(FRESH, f"{r['id']}.png")
            if os.path.exists(dst):
                return dst
            try:
                data = urllib.request.urlopen(r["image_url"] + "?w=640&fm=jpg&q=92", timeout=30).read()
                im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
                if im is None:
                    return None
                cv2.imwrite(dst, B.square512(im))
                return dst
            except Exception:  # noqa: BLE001
                return None

        got = len(have)
        with ThreadPoolExecutor(32) as ex:
            for i in range(0, len(rows), 64):
                got += sum(1 for g in ex.map(get, rows[i:i + 64]) if g)
                if got >= n + 20:
                    break
    files = sorted(pathlib.Path(FRESH).glob("*.png"))
    cache.commit()
    return {"fresh": len(files), "overlap_with_earlier_tests": len({p.stem for p in files} & used),
            "earlier_photos": len(used)}


@app.function(timeout=3600, volumes={"/cache": cache}, cpu=2, memory=4096)
def protect(shard: int) -> dict:
    """`pipeline.protect` each pool photo (watermark + self-test, no VAE cloak). A throwaway
    registry per photo keeps this fast; build() registers the results properly."""
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np

    from scripts import eval_e2e as E
    from src.mist2 import pipeline, registry as R
    owner = R.priv_from_bytes(OWNER_SEED)
    pool = _pool()
    idx = [i for i in range(len(pool)) if i % N_PROTECT_SHARDS == shard]
    ids, raws, warn = [], [], 0
    for i in idx:
        res = pipeline.protect(cv2.imread(pool[i]), E.KEY, owner, R.Registry(":memory:"))
        ids.append(res.image_id)
        raws.append(np.frombuffer(res.published_bytes, np.uint8))
        warn += any("self-test" in w for w in res.warnings)
    os.makedirs(f"{WORK}/protected", exist_ok=True)
    np.savez(f"{WORK}/protected/{shard}.npz", idx=np.array(idx), ids=np.array(ids, np.int64),
             raw=np.array(raws, dtype=object))
    cache.commit()
    return {"n": len(idx), "failed_self_test": warn, "seconds": time.time() - t0}


def _load_protected():
    import numpy as np
    from scripts import eval_e2e as E
    ids, raws = [None] * E.N_LARGE, [None] * E.N_LARGE
    for s in range(N_PROTECT_SHARDS):
        z = np.load(f"{WORK}/protected/{s}.npz", allow_pickle=True)
        for i, iid, raw in zip(z["idx"], z["ids"], z["raw"]):
            ids[int(i)], raws[int(i)] = int(iid), bytes(raw)
    assert all(r is not None for r in raws) and len(set(ids)) == len(ids)
    return ids, raws


@app.function(timeout=7200, volumes={"/cache": cache}, cpu=2, memory=8192)
def build() -> dict:
    """Register the protected photos into the two registry files, as protect() would have."""
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np

    from scripts import eval_e2e as E
    from src.mist2 import registry as R
    owner = R.priv_from_bytes(OWNER_SEED)
    ids, raws = _load_protected()
    out = {}
    for size, n in (("small", E.N_SMALL), ("large", E.N_LARGE)):
        path = f"/tmp/{size}.db"
        if os.path.exists(path):
            os.remove(path)
        tb = time.time()
        reg = R.Registry(path)
        marks = {}
        for k in range(n):
            reg.register(cv2.imdecode(np.frombuffer(raws[k], np.uint8), 1), raws[k], owner, ids[k])
            if k + 1 in (100, 500, 1000, 2000, 3000, 4000, 5000):
                marks[k + 1] = round(time.time() - tb, 1)
        reg.db.close()
        os.system(f"cp {path} {WORK}/{size}.db")
        out[size] = {"photos": n, "build_s": time.time() - tb, "build_marks_s": marks}
    json.dump({"source_ids": ids[:E.N_SOURCES]}, open(f"{WORK}/sources.json", "w"))
    cache.commit()
    out["seconds"] = time.time() - t0
    out["source_ids"] = ids[:E.N_SOURCES]
    return out


@app.function(gpu=GPU, timeout=5400, volumes={"/cache": cache}, memory=32768)
def ai(shard: int) -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np
    import torch

    from scripts import eval_e2e as E
    from scripts import eval_lineage as B
    from scripts import eval_phash_cutoff as C
    _, raws = _load_protected()
    _, negs = _fresh_files()
    jobs = [jb for k, jb in enumerate(E.ai_jobs()) if k % N_AI_SHARDS == shard]
    M = C.Editors()
    os.makedirs(f"{WORK}/ai", exist_ok=True)
    groups = {}
    for jb in jobs:
        groups.setdefault(jb[2], []).append(jb)
    n = 0
    for (mdl, s), js in groups.items():
        imgs = [cv2.imdecode(np.frombuffer(raws[j], np.uint8), 1) if who == "src" else cv2.imread(negs[j])
                for who, j, _, _ in js]
        outs = M.edit(mdl, imgs, s, B.PROMPTS[E.AI_PROMPT], [seed for *_, seed in js])
        for (who, j, c, _), im in zip(js, outs):
            cv2.imwrite(f"{WORK}/ai/{who}_{j}_{E.ai_name(c)}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 75])
            n += 1
    cache.commit()
    return {"n": n, "seconds": time.time() - t0, "gpu": torch.cuda.get_device_name(0)}


@app.function(timeout=7200, volumes={"/cache": cache}, cpu=2, memory=8192)
def trace(shard: int) -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np

    from scripts import eval_e2e as E
    from src.mist2 import registry as R
    _, raws = _load_protected()
    _, negs = _fresh_files()
    regs, open_s = {}, {}
    for size in ("small", "large"):
        os.system(f"cp {WORK}/{size}.db /tmp/{size}.db")
        to = time.time()
        regs[size] = R.Registry(f"/tmp/{size}.db")
        open_s[size] = time.time() - to
    qs = E.queries()
    mine = [k for k in range(len(qs)) if k % N_TRACE_SHARDS == shard]
    recs = {"small": [], "large": []}
    for k in mine:
        who, j, c = qs[k]
        if c.startswith("ai_"):
            img = cv2.imread(f"{WORK}/ai/{who}_{j}_{c}.jpg")
        else:
            base = cv2.imdecode(np.frombuffer(raws[j], np.uint8), 1) if who == "src" else cv2.imread(negs[j])
            img = E.EDITS[c](base)
        for size, reg in regs.items():
            recs[size].append(E.trace_one(img, reg))
    return {"k": mine, "recs": recs, "open_s": open_s, "seconds": time.time() - t0}


@app.local_entrypoint()
def main(out: str = "docs/results", note: str = ""):
    import sys
    sys.path.insert(0, str(REPO))
    from scripts import eval_e2e as E
    from scripts import eval_lineage as B
    from scripts import eval_lineage_heavy as H

    t0 = time.time()
    prep = prepare.remote(E.N_SOURCES + E.N_NEG)
    print("prepare:", prep, flush=True)
    assert prep["overlap_with_earlier_tests"] == 0
    prot = list(protect.map(range(N_PROTECT_SHARDS)))
    print("protect:", [(p["n"], p["failed_self_test"], round(p["seconds"])) for p in prot], flush=True)
    ai_calls = [ai.spawn(s) for s in range(N_AI_SHARDS)]
    bld = build.remote()
    print("build:", {k: v for k, v in bld.items() if k != "source_ids"}, flush=True)
    ais = [c.get() for c in ai_calls]
    print("ai:", [(a["n"], round(a["seconds"])) for a in ais], flush=True)
    trs = list(trace.map(range(N_TRACE_SHARDS)))
    qs = E.queries()
    results = {s: [None] * len(qs) for s in ("small", "large")}
    for t in trs:
        for size in results:
            for k, r in zip(t["k"], t["recs"][size]):
                results[size][k] = r
    assert all(r is not None for rs in results.values() for r in rs)
    A = E.analyze(qs, results, bld["source_ids"])

    gpu_s = sum(a["seconds"] for a in ais)
    cpu_runs = [(p["seconds"], 2, 4) for p in prot] + [(bld["seconds"], 2, 8)] + \
               [(t["seconds"], 2, 8) for t in trs]
    cpu_usd = sum(s / 3600 * (c * CPU_USD_PER_CORE_HOUR + m * MEM_USD_PER_GIB_HOUR) for s, c, m in cpu_runs)
    gpu_usd = gpu_s / 3600 * L4_USD_PER_HOUR
    open_s = {size: float(sum(t["open_s"][size] for t in trs) / len(trs)) for size in ("small", "large")}
    cost = (f"GPU {gpu_s / 60:.0f} min on {ais[0]['gpu']} (about ${gpu_usd:.2f}) plus "
            f"{sum(s for s, _, _ in cpu_runs) / 3600:.1f} CPU container-hours (about ${cpu_usd:.2f}), "
            f"about ${gpu_usd + cpu_usd:.2f} in all at Modal list prices, from free monthly credit "
            "(the download step is extra and small)")
    meta = {"date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "note": note, "cost": cost,
            "open_s": open_s,
            "setup_lines": [
                f"photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; the "
                f"{E.N_SOURCES} sources and {E.N_NEG:,} unrelated photos are fresh (no earlier test used them); "
                "the other registered photos come from earlier tests",
                "protection: `pipeline.protect` with its defaults and no VAE (watermark only, no anti-AI cloak); "
                "every photo of both registries was protected and registered under one test owner key",
                f"AI edits: SD 1.5 img2img ({B.SD_STEPS} steps, CFG {B.SD_CFG}) and SDXL-Turbo "
                f"({H.TURBO_STEPS} steps, CFG 0), prompt \"{B.PROMPTS[E.AI_PROMPT]}\", then saved as JPEG 75",
                "trace: `lineage.trace(image, key, registry)` on main with its defaults, the same key the "
                "photos were protected with",
                f"registry build time (5,000 photos): {bld['large']['build_s'] / 60:.1f} min; at "
                + ", ".join(f"{k:,} photos {v:.0f} s" for k, v in bld["large"]["build_marks_s"].items()),
                "every query's result is in the JSON"]}
    md = E.report_md(A, meta)
    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    os.makedirs(out, exist_ok=True)
    pathlib.Path(out, f"{date}-e2e.md").write_text(md, encoding="utf-8")
    pathlib.Path(out, f"{date}-e2e.json").write_text(json.dumps(
        {"meta": meta, "prepare": prep, "build": bld, "analysis": A,
         "timing": {"protect_s": [p["seconds"] for p in prot], "ai_s": [a["seconds"] for a in ais],
                    "trace_s": [t["seconds"] for t in trs], "wall_s": time.time() - t0,
                    "gpu_usd": gpu_usd, "cpu_usd": cpu_usd},
         "queries": [list(q) for q in qs], "results": results}, default=float), encoding="utf-8")
    print(md)
