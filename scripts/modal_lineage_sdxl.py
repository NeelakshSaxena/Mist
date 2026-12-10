"""Run the SDXL inversion test (scripts/eval_lineage_sdxl.py) on Modal GPUs.

    modal run scripts/modal_lineage_sdxl.py --phase smoke   # 4 sources, 16 negatives
    modal run scripts/modal_lineage_sdxl.py --phase full    # 60 sources, 1,200 negatives, sharded

Reuses the photo sets and the 500-photo registry (with edge features) that the closed-model
test left in the shared HF cache volume (`mist-hf-cache`). Only numbers come back: Unsplash
photos and their edits stay inside Modal.

Writes docs/results/<date>-ai-lineage-sdxl.{md,json} (full) or modal_out/sdxl-smoke.md (smoke).
"""
import datetime as dt
import json
import os
import pathlib
import time

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
GPU = os.environ.get("MIST_MODAL_GPU", "L4")
L4_USD_PER_HOUR = 0.80          # Modal list price for an L4, December 2026

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libgl1")
    .pip_install(
        "torch>=2.6", "torchvision",
        "diffusers>=0.30", "transformers>=4.45", "accelerate",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "pillow", "pyarrow", "huggingface_hub", "pooch",
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-lineage-sdxl", image=image)
PHOTOS = "/cache/lineage_photos"
FRESH = "/cache/lineage_heavy_negatives"
CLOSED = "/cache/lineage_closed"          # registry images + features (heavy + depth / edge)
WORK = "/cache/lineage_sdxl"


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


@app.function(timeout=3600, volumes={"/cache": cache}, cpu=4)
def prepare(n_fresh: int) -> dict:
    """CPU only: check the cached photo sets and registry; fetch the SDXL base UNet once."""
    _env()
    from huggingface_hub import snapshot_download

    from scripts import eval_lineage_sdxl as X
    fresh = sorted(pathlib.Path(FRESH).glob("*.png"))
    if len(fresh) < n_fresh:
        raise RuntimeError(f"need {n_fresh} unrelated photos in {FRESH}, found {len(fresh)}")
    for f in ("images.npy", "features.npz"):
        if not (pathlib.Path(CLOSED) / f).exists():
            raise RuntimeError(f"{CLOSED}/{f} missing: run scripts/modal_lineage_closed.py once first")
    t = time.time()
    snapshot_download(X.SDXL_BASE, allow_patterns=["unet/config.json", "unet/*.fp16.safetensors",
                                                   "model_index.json"])
    cache.commit()
    return {"fresh_photos": len(fresh), "download_s": time.time() - t}


def _fresh(n):
    return sorted(str(p) for p in pathlib.Path(FRESH).glob("*.png"))[:n]


@app.function(gpu=GPU, timeout=3600, volumes={"/cache": cache}, memory=32768)
def registry() -> dict:
    """SDXL latents of the 500 registry photos over Mist's 8 views."""
    t0 = time.time()
    _env()
    cache.reload()
    import numpy as np

    from scripts import eval_lineage_sdxl as X
    w = pathlib.Path(WORK)
    if not (w / "xl_features.npz").exists():
        imgs = list(np.load(pathlib.Path(CLOSED) / "images.npy"))
        M = X.Models()
        M.load_xl(base=False)
        f = X.xl_registry_feats(M, imgs)
        w.mkdir(parents=True, exist_ok=True)
        np.savez(w / "xl_features.npz", **f)
        cache.commit()
        built = True
    else:
        built = False
    return {"seconds": time.time() - t0, "built": built}


def _load():
    import numpy as np
    imgs = list(np.load(pathlib.Path(CLOSED) / "images.npy"))
    f = np.load(pathlib.Path(CLOSED) / "features.npz")
    feats = {k: f[k] for k in f.files}
    x = np.load(pathlib.Path(WORK) / "xl_features.npz")
    feats.update({k: x[k] for k in x.files})
    return imgs, feats


@app.function(gpu=GPU, timeout=7200, volumes={"/cache": cache}, memory=32768)
def queries(which: str, shard: int = 0, n_shards: int = 1, smoke: bool = False) -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np
    import torch

    from scripts import eval_lineage_heavy as H
    from scripts import eval_lineage_sdxl as X
    M = X.Models()
    reg_imgs, reg_feats = _load()
    jobs = X.source_jobs(smoke) if which == "sources" else X.negative_jobs(smoke)
    photos = sorted({jb["photo"] for jb in jobs})
    mine = set(photos[shard::n_shards])
    jobs = [jb for jb in jobs if jb["photo"] in mine]
    n_fresh = max([jb["photo"][1] for jb in jobs if jb["photo"][0] == "new"], default=-1) + 1
    fresh = _fresh(n_fresh)
    loaded, inputs = {}, []
    for jb in jobs:
        src, i = jb["photo"]
        if jb["photo"] not in loaded:
            loaded[jb["photo"]] = reg_imgs[i] if src == "old" else cv2.imread(fresh[i])
        inputs.append(loaded[jb["photo"]])
    tg = time.time()
    qimgs = H.edit_jobs(M, inputs, jobs)
    timing = {"generation_s": time.time() - tg}
    M.load_xl(base=True)
    parts = []
    for i in range(0, len(qimgs), 240):
        sc, tm = X.process(M, qimgs[i:i + 240], reg_imgs, reg_feats)
        parts.append(sc)
        for k, v in tm.items():
            timing[k] = timing.get(k, 0.0) + v
        print(f"  {which} shard {shard}: {i + len(qimgs[i:i + 240])}/{len(qimgs)} ({time.time() - t0:.0f}s)",
              flush=True)
    scores = {m: np.concatenate([p[m] for p in parts]) for m in parts[0]}
    meta = []
    for jb in jobs:
        ed, s, p = jb["edit"] if jb["edit"] else (None, None, None)
        meta.append({"cond": f"{ed}@{s}/{p}" if s else "untouched", "model": ed, "strength": s,
                     "group": f"{ed}@{s}" if s else None, "post": jb["post"], "j": jb["j"],
                     "split": jb["split"], "kind": jb["kind"]})
    out = {"meta": meta, "scores": scores, "timing": timing, "seconds": time.time() - t0,
           "gpu": torch.cuda.get_device_name(0), "n": len(qimgs)}
    if which == "sources":
        out["index"] = [X.SRC_FIRST + j for j in range(X.N_SRC)]
    return out


@app.local_entrypoint()
def main(phase: str = "smoke", out: str = "docs/results", note: str = "", src_shards: int = 3,
         neg_shards: int = 6):
    import sys

    import numpy as np
    sys.path.insert(0, str(REPO))
    from scripts import eval_lineage_sdxl as X

    assert phase in ("smoke", "full")
    smoke = phase == "smoke"
    if smoke:
        src_shards = neg_shards = 1
    t0 = time.time()
    print("prepare:", prepare.remote(X.SMOKE["cal"] + X.SMOKE["test"] if smoke else X.N_CAL + X.N_TEST), flush=True)
    rg = registry.remote()
    print("registry:", rg, flush=True)
    src_calls = [queries.spawn("sources", s, src_shards, smoke) for s in range(src_shards)]
    negs = list(queries.starmap([("negatives", s, neg_shards, smoke) for s in range(neg_shards)]))
    srcs = [c.get() for c in src_calls]

    def merge(parts):
        return {"meta": sum((p["meta"] for p in parts), []),
                "scores": {m: np.concatenate([p["scores"][m] for p in parts]) for m in parts[0]["scores"]}}

    src, neg = merge(srcs), merge(negs)
    src["index"] = srcs[0]["index"]
    A = X.analyze(src, neg, search=True, max_k=2 if smoke else 4)

    gpu_s = rg["seconds"] + sum(p["seconds"] for p in srcs + negs)
    nq = sum(p["n"] for p in srcs + negs)
    timing = {"registry_s": rg["seconds"], "sources": [p["timing"] for p in srcs],
              "negatives": [p["timing"] for p in negs], "gpu_s_total": gpu_s, "queries": nq,
              "gpu_s_per_query": sum(p["seconds"] for p in srcs + negs) / max(nq, 1), "wall_s": time.time() - t0}
    n_cont = 1 + src_shards + neg_shards
    cost = (f"GPU time {gpu_s / 60:.0f} min on {srcs[0]['gpu']} across {n_cont} containers (model loading "
            f"included), about ${gpu_s / 3600 * L4_USD_PER_HOUR:.2f} at Modal's L4 list price of "
            f"${L4_USD_PER_HOUR:.2f}/h, paid from free monthly credit")
    nsrc = X.SMOKE["sources"] if smoke else X.N_SRC
    ncal, ntest = (X.SMOKE["cal"], X.SMOKE["test"]) if smoke else (X.N_CAL, X.N_TEST)
    meta = {"phase": "smoke test (tiny, not a result)" if smoke else "full test",
            "date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "gpu": srcs[0]["gpu"], "note": note,
            "cost": cost,
            "setup": (f"{nsrc} sources (registry photos {X.SRC_FIRST}-{X.SRC_FIRST + nsrc - 1}, the heavy test's "
                      f"full-phase sources and seeds) and {ncal + ntest} unrelated photos, each shared once "
                      f"AI-edited and once untouched: {ncal} set the cut-off only, {ntest} count false links only."),
            "setup_lines": [
                "photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources "
                "protected with `pipeline.protect` before the AI saw them",
                "edits: SD 1.5 img2img (25 steps, as in the heavy test) and SDXL-Turbo img2img (10 steps, CFG 0), "
                "strengths 0.7, 0.9; prompts: " + "; ".join(f"{k} = \"{v}\"" for k, v in X.PROMPTS.items()),
                "shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)",
                f"SDXL inversion: SDXL VAE in fp32 at 512 x 512, empty prompt, no guidance, DDIM along t = "
                f"{X.XL_GRID[0]}, {X.XL_GRID[1]}, ..., {X.XL_GRID[-1]}, kept at t = "
                f"{', '.join(map(str, X.XL_LEVELS))}; UNets: SDXL-Turbo (`{X.SDXL_TURBO}`) and SDXL 1.0 base "
                f"(`{X.SDXL_BASE}`)",
                "baseline `adopt` = lab8 + lab16 + DDIM inversion through SD 1.5 (margin), fixed by the heavy test",
                "development half = sources 0-29 with calibration negatives; test half = the rest with test "
                "negatives; the search tried every combination of 1-4 methods from a fixed pool plus the two "
                "named family-max fusions"]}
    md = X.report_md(A, meta)
    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    if smoke:
        os.makedirs("modal_out", exist_ok=True)
        pathlib.Path("modal_out", "sdxl-smoke.md").write_text(md, encoding="utf-8")
    else:
        os.makedirs(out, exist_ok=True)
        pathlib.Path(out, f"{date}-ai-lineage-sdxl.md").write_text(md, encoding="utf-8")
        pathlib.Path(out, f"{date}-ai-lineage-sdxl.json").write_text(
            json.dumps({"meta": meta, "timing": timing, "analysis": A}, indent=1, default=float), encoding="utf-8")
    print(md)
    print(json.dumps(timing, indent=1, default=float))
