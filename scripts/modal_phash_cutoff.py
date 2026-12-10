"""Run the pHash cut-off test (scripts/eval_phash_cutoff.py) on Modal.

    modal run scripts/modal_phash_cutoff.py

Reuses the heavy-edit test's registry (/cache/lineage_heavy/full/images.npy on the
`mist-hf-cache` volume) and downloads N_CAL + N_TEST unrelated photos that none of the earlier
tests used. Only numbers come back. Writes docs/results/<date>-phash-cutoff.md / .json.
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
        "diffusers>=0.30", "transformers>=4.44", "accelerate",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "pillow", "pyarrow", "huggingface_hub",
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-phash-cutoff", image=image)
PHOTOS = "/cache/lineage_photos"            # 700 photos of the first lineage test (used)
HEAVY = "/cache/lineage_heavy_negatives"    # 2,500 negatives of the heavy-edit test (used)
NEG = "/cache/phash_cutoff_negatives"       # new: never used before
REG = "/cache/lineage_heavy/full/images.npy"


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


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

    from scripts import eval_lineage as E
    assert os.path.exists(REG), "run the heavy-edit test first: its registry is reused"
    used = {p.stem for d in (PHOTOS, HEAVY) for p in pathlib.Path(d).glob("*.png")}
    os.makedirs(NEG, exist_ok=True)
    have = sorted(pathlib.Path(NEG).glob("*.png"))
    if len(have) < n:
        rows = []
        for shard in range(3):
            p = hf_hub_download("1aurent/unsplash-lite", f"data/train-0000{shard}-of-00003.parquet",
                                repo_type="dataset")
            rows += pq.read_table(p, columns=["photo"]).column("photo").to_pylist()
        rows = [r for r in rows if r.get("width") and r.get("height") and r["id"] not in used
                and max(r["width"], r["height"]) / min(r["width"], r["height"]) < 1.8]
        random.Random(11).shuffle(rows)

        def get(r):
            dst = os.path.join(NEG, f"{r['id']}.png")
            if os.path.exists(dst):
                return dst
            try:
                data = urllib.request.urlopen(r["image_url"] + "?w=640&fm=jpg&q=92", timeout=30).read()
                im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
                if im is None:
                    return None
                cv2.imwrite(dst, E.square512(im))
                return dst
            except Exception:  # noqa: BLE001
                return None

        got = len(have)
        with ThreadPoolExecutor(32) as ex:
            for i in range(0, len(rows), 64):
                got += sum(1 for g in ex.map(get, rows[i:i + 64]) if g)
                if got >= n + 20:
                    break
    files = sorted(pathlib.Path(NEG).glob("*.png"))
    cache.commit()
    return {"negatives": len(files), "overlap_with_earlier_tests": len({p.stem for p in files} & used)}


@app.function(gpu=GPU, timeout=5400, volumes={"/cache": cache}, memory=32768)
def queries(which: str, shard: int = 0, n_shards: int = 1, n: int = 0) -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np
    import torch

    from scripts import eval_phash_cutoff as C
    reg_imgs = list(np.load(REG))
    ph = C.PHashRegistry(reg_imgs)
    M = C.Editors()
    if which == "sources":
        jobs = C.source_jobs()
        inputs = [reg_imgs[jb["photo"]] for jb in jobs]
    else:
        files = sorted(str(p) for p in pathlib.Path(NEG).glob("*.png"))[:n]
        assert len(files) == n, f"only {len(files)} negatives"
        jobs = [jb for jb in C.negative_jobs(n) if jb["photo"] % n_shards == shard]
        loaded = {}
        inputs = []
        for jb in jobs:
            if jb["photo"] not in loaded:
                loaded[jb["photo"]] = cv2.imread(files[jb["photo"]])
            inputs.append(loaded[jb["photo"]])
    tg = time.time()
    q = C.make_queries(M, inputs, jobs)
    t_gen = time.time() - tg
    tp = time.time()
    R = C.score_queries(ph, q, jobs)
    R["timing"] = {"generation_s": t_gen, "phash_s": time.time() - tp}
    if which == "sources":
        R["index"] = list(C.SOURCES)
    R["seconds"] = time.time() - t0
    R["gpu"] = torch.cuda.get_device_name(0)
    return R


@app.local_entrypoint()
def main(out: str = "docs/results", note: str = "", n_shards: int = 4):
    import sys
    sys.path.insert(0, str(REPO))
    from scripts import eval_lineage as B
    from scripts import eval_phash_cutoff as C

    n = C.N_CAL + C.N_TEST
    t0 = time.time()
    prep = prepare.remote(n)
    print("prepare:", prep, flush=True)
    assert prep["overlap_with_earlier_tests"] == 0
    src_call = queries.spawn("sources", 0, 1, n)
    negs = list(queries.starmap([("negatives", s, n_shards, n) for s in range(n_shards)]))
    src = src_call.get()
    neg ={k: sum((x[k] for x in negs), []) for k in ("meta", "best", "d1", "d2")}
    A = C.analyze(src, neg)
    gpu_s = src["seconds"] + sum(x["seconds"] for x in negs)
    timing = {"sources": src["timing"], "sources_s": src["seconds"],
              "negatives": [x["timing"] for x in negs], "negatives_s": [x["seconds"] for x in negs],
              "gpu_s_total": gpu_s, "wall_s": time.time() - t0}
    cost = (f"GPU time {gpu_s / 60:.0f} min on {src['gpu']} across {1 + n_shards} containers (model loading "
            f"included), about ${gpu_s / 3600 * L4_USD_PER_HOUR:.2f} at Modal's L4 list price of "
            f"${L4_USD_PER_HOUR:.2f}/h, paid from free monthly credit (the CPU download step is extra and small)")
    meta = {"date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "gpu": src["gpu"], "note": note,
            "cost": cost, "negative_photos": prep["negatives"],
            "setup_lines": [
                "photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; "
                f"{n} negatives that neither earlier lineage test used, first {C.N_CAL} calibration, "
                f"last {C.N_TEST} test",
                "registry: the heavy-edit test's 500 photos; sources are registry photos 60-119, protected with "
                "`pipeline.protect` before the AI saw them; new seeds",
                f"AI edits: SD 1.5 img2img ({B.SD_STEPS} steps, CFG {B.SD_CFG}) and SDXL-Turbo ({C.H.TURBO_STEPS} "
                "steps, CFG 0) at " + ", ".join(f"{m}@{s}" for m, s in C.EDITS) + "; prompts: " +
                "; ".join(f"{k} = \"{v}\"" for k, v in B.PROMPTS.items()),
                "shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)",
                "pHash: Mist's registry search (multi-view registered hashes, 8 dihedral variants of the "
                "query), the same lookup trace() uses",
                "every query's best match and two smallest distances are in the JSON"]}
    md = C.report_md(A, meta)
    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    os.makedirs(out, exist_ok=True)
    pathlib.Path(out, f"{date}-phash-cutoff.md").write_text(md, encoding="utf-8")
    pathlib.Path(out, f"{date}-phash-cutoff.json").write_text(json.dumps(
        {"meta": meta, "timing": timing, "analysis": A,
         "queries": {"sources": {k: src[k] for k in ("meta", "best", "d1", "d2", "index")}, "negatives": neg}},
        default=float), encoding="utf-8")
    print(md)
    print(json.dumps(timing, indent=1, default=float))
