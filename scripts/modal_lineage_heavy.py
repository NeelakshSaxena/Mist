"""Run the heavy-edit lineage test (scripts/eval_lineage_heavy.py) on Modal GPUs.

    modal run scripts/modal_lineage_heavy.py --phase pilot     # development set (~$0.5)
    modal run scripts/modal_lineage_heavy.py --phase full      # fresh test set, sharded

Same image recipe and HF cache volume (`mist-hf-cache`) as scripts/modal_lineage_eval.py.
CPU steps download photos first, so GPUs are not billed for downloads. Only numbers come
back: photos and generated images stay inside Modal.

Writes docs/results/<date>-ai-lineage-heavy-<phase>.md / .json.
"""
import datetime as dt
import glob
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
    .run_commands(
        "python -c 'import diffusers.utils as u; assert u.is_torch_available(); "
        "from diffusers import StableDiffusionImg2ImgPipeline; "
        "from transformers import CLIPVisionModelWithProjection, AutoModel; print(\"deps ok\")'"
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-lineage-heavy", image=image)
PHOTOS = "/cache/lineage_photos"          # the 700 photos of the 2026-12-10 lineage test
FRESH = "/cache/lineage_heavy_negatives"  # unrelated photos never used before
WORK = "/cache/lineage_heavy"


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


def _photos():
    return sorted(str(p) for p in pathlib.Path(PHOTOS).glob("*.png"))


@app.function(timeout=3600, volumes={"/cache": cache}, cpu=4)
def prepare(n_fresh: int) -> dict:
    """CPU only: make sure the old photo set exists and fetch n_fresh new, unrelated photos."""
    _env()
    import random
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from scripts import eval_lineage as E
    old = E.fetch_unsplash(PHOTOS, 700)
    out = {"old_photos": len(old)}
    if n_fresh:
        os.makedirs(FRESH, exist_ok=True)
        used = {pathlib.Path(p).stem for p in pathlib.Path(PHOTOS).glob("*.png")}
        have = sorted(pathlib.Path(FRESH).glob("*.png"))
        if len(have) < n_fresh:
            rows = []
            for shard in ("data/train-00000-of-00003.parquet", "data/train-00001-of-00003.parquet"):
                p = hf_hub_download("1aurent/unsplash-lite", shard, repo_type="dataset")
                rows += pq.read_table(p, columns=["photo"]).column("photo").to_pylist()
            rows = [r for r in rows if r.get("width") and r.get("height") and r["id"] not in used
                    and max(r["width"], r["height"]) / min(r["width"], r["height"]) < 1.8]
            random.Random(7).shuffle(rows)

            def get(r):
                dst = os.path.join(FRESH, f"{r['id']}.png")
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
                    if got >= n_fresh + 20:
                        break
        out["fresh_photos"] = len(list(pathlib.Path(FRESH).glob("*.png")))
    cache.commit()
    return out


def _fresh(n):
    return sorted(str(p) for p in pathlib.Path(FRESH).glob("*.png"))[:n]


@app.function(gpu=GPU, timeout=3600, volumes={"/cache": cache}, memory=32768)
def registry(phase: str) -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import numpy as np

    from scripts import eval_lineage_heavy as H
    M = H.Models()
    imgs, feats, secs = H.build_registry(M, _photos(), phase)
    d = pathlib.Path(WORK, phase)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "images.npy", np.stack(imgs))
    np.savez(d / "features.npz", **feats)
    cache.commit()
    return {"seconds": time.time() - t0, "build_s": secs}


def _load_registry(phase):
    import numpy as np
    d = pathlib.Path(WORK, phase)
    imgs = list(np.load(d / "images.npy"))
    f = np.load(d / "features.npz")
    return imgs, {k: f[k] for k in f.files}


@app.function(gpu=GPU, timeout=5400, volumes={"/cache": cache}, memory=32768)
def queries(phase: str, which: str, shard: int = 0, n_shards: int = 1, n_fresh: int = 0) -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import torch

    from scripts import eval_lineage_heavy as H
    M = H.Models()
    reg_imgs, reg_feats = _load_registry(phase)
    old, fresh = _photos(), _fresh(n_fresh)
    if which == "sources":
        jobs = H.source_jobs(phase)
    else:
        jobs = H.negative_jobs(phase, n_fresh=n_fresh)
        photos = sorted({jb["photo"] for jb in jobs})
        mine = set(photos[shard::n_shards])
        jobs = [jb for jb in jobs if jb["photo"] in mine]
    loaded = {}
    inputs = []
    for jb in jobs:
        src, i = jb["photo"]
        if jb["photo"] not in loaded:
            if which == "sources":
                loaded[jb["photo"]] = reg_imgs[i]          # the protected, published version
            else:
                loaded[jb["photo"]] = cv2.imread(old[i] if src == "old" else fresh[i])
        inputs.append(loaded[jb["photo"]])
    R = H.run_queries(M, inputs, jobs, reg_imgs, reg_feats)
    if which == "sources":
        R["index"] = H.phase_plan(phase)["sources"]
    R["seconds"] = time.time() - t0
    R["gpu"] = torch.cuda.get_device_name(0)
    return R


@app.local_entrypoint()
def main(phase: str = "pilot", out: str = "docs/results", note: str = "", n_shards: int = 5):
    import sys

    import numpy as np
    sys.path.insert(0, str(REPO))
    from scripts import eval_lineage_heavy as H

    assert phase in ("pilot", "full")
    n_fresh = H.N_CAL + H.N_TEST if phase == "full" else 0
    if phase == "pilot":
        n_shards = 1
    t0 = time.time()
    print("prepare:", prepare.remote(n_fresh), flush=True)
    rg = registry.remote(phase)
    print("registry:", rg, flush=True)
    src_call = queries.spawn(phase, "sources", 0, 1, n_fresh)
    negs = list(queries.starmap([(phase, "negatives", s, n_shards, n_fresh) for s in range(n_shards)]))
    src = src_call.get()
    neg = {"meta": sum((n["meta"] for n in negs), []),
           "scores": {m: np.concatenate([n["scores"][m] for n in negs]) for m in negs[0]["scores"]}}

    stat_choice = None
    if phase == "full":     # per-method score type comes from the pilot, never from this run
        pilots = sorted(glob.glob(str(REPO / out / "*-ai-lineage-heavy-pilot.json")))
        if pilots:
            P = json.load(open(pilots[-1]))
            stat_choice = {m: max(H.STATS, key=lambda s: (P["analysis"]["methods"][m][s]["linked_total"],
                                                         -P["analysis"]["methods"][m][s]["test_false_links"]))
                           for m in P["analysis"]["methods"]}
    if stat_choice is not None:
        stat_choice[H.ADOPT["method"]] = H.ADOPT["stat"]
    A = H.analyze(src, neg, phase)
    gpu_s = rg["seconds"] + src["seconds"] + sum(n["seconds"] for n in negs)
    timing = {"registry_s": rg["seconds"], "sources": src["timing"], "sources_s": src["seconds"],
              "negatives": [n["timing"] for n in negs], "negatives_s": [n["seconds"] for n in negs],
              "gpu_s_total": gpu_s, "wall_s": time.time() - t0}
    cost = (f"GPU time {gpu_s / 60:.0f} min on {src['gpu']} across {2 + n_shards} containers (model "
            f"loading included), about ${gpu_s / 3600 * L4_USD_PER_HOUR:.2f} at Modal's L4 list price of "
            f"${L4_USD_PER_HOUR:.2f}/h, paid from free monthly credit (CPU download steps are extra and small)")
    n_neg_photos = len({(m["kind"] == "ai", m["j"]) for m in neg["meta"]}) if phase == "pilot" else n_fresh
    if phase == "pilot":
        setup = ("Development set: the 60 sources, seeds and settings of the 2026-12-10 lineage test; negatives "
                 "are that test's 60 AI-edited and 100 untouched photos (even index sets the cut-off, odd index "
                 "counts false links).")
    else:
        setup = (f"Fresh test set: 60 different sources (registry photos 60-119, new seeds) and {n_fresh} "
                 f"unrelated photos never used before, each shared once AI-edited and once untouched: "
                 f"{H.N_CAL} set the cut-off only, {H.N_TEST} count false links only. Method and score types "
                 "were fixed from the pilot before this run.")
    meta = {"date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "gpu": src["gpu"], "note": note,
            "cost": cost, "setup": setup,
            "negative_photos": n_neg_photos,
            "setup_lines": [
                "photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources "
                "protected with `pipeline.protect` before the AI saw them",
                f"AI edit: SD 1.5 (`{H.SD15}`) img2img, {H.B.SD_STEPS} steps, CFG {H.B.SD_CFG}, strengths "
                f"{', '.join(map(str, H.STRENGTHS))}; prompts: " + "; ".join(
                    f"{k} = \"{v}\"" for k, v in H.PROMPTS.items()),
                f"cross-model check (full phase): SDXL-Turbo (`{H.SDXL_TURBO}`) img2img, {H.TURBO_STEPS} steps, "
                "CFG 0, same strengths and prompts; the inversion still uses SD 1.5, which did not make these",
                "shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)",
                f"DDIM inversion: empty prompt, no guidance, {len(H.INV_GRID) - 1} steps along img2img's own "
                f"25-step grid, read out at t = {', '.join(map(str, H.INV_LEVELS))}",
                "registry views for spatial methods: full, centre 90/80/70%, four 80% corners",
                "z-scores: each method's 500 scores standardised per query; fusions average those"]}
    A["stat_choice"] = stat_choice
    md = H.report_md(A, meta, phase, stat_choice=stat_choice)
    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    os.makedirs(out, exist_ok=True)
    pathlib.Path(out, f"{date}-ai-lineage-heavy-{phase}.md").write_text(md, encoding="utf-8")
    pathlib.Path(out, f"{date}-ai-lineage-heavy-{phase}.json").write_text(
        json.dumps({"meta": meta, "timing": timing, "analysis": A}, indent=1, default=float), encoding="utf-8")
    print(md)
    print(json.dumps(timing, indent=1, default=float))
