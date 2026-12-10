"""Run the closed-model lineage test (scripts/eval_lineage_closed.py) on Modal GPUs.

    modal run scripts/modal_lineage_closed.py --phase smoke   # 4 sources, 16 negatives (~$0.15)
    modal run scripts/modal_lineage_closed.py --phase full    # 60 sources, 1,200 negatives, sharded

Reuses the photo sets and the 500-photo registry of the heavy-edit test from the shared HF
cache volume (`mist-hf-cache`); builds them first if they are missing. Only numbers and the
README example figure come back: Unsplash photos and their edits stay inside Modal. The
figure uses scikit-image's CC0 / public-domain photos (docs/assets/CREDITS.md).

Writes docs/results/<date>-ai-lineage-closed.{md,json} and docs/assets/closed-model/.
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
    .run_commands(
        "python -c 'from diffusers import StableDiffusionInstructPix2PixPipeline, "
        "StableDiffusionControlNetImg2ImgPipeline; from transformers import AutoModelForDepthEstimation, "
        "BlipForConditionalGeneration; print(\"deps ok\")'"
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-lineage-closed", image=image)
PHOTOS = "/cache/lineage_photos"          # the 700 photos of the 2026-12-10 lineage test
FRESH = "/cache/lineage_heavy_negatives"  # unrelated photos (heavy test's fresh set)
HEAVY = "/cache/lineage_heavy/full"       # the heavy test's protected 500-photo registry
WORK = "/cache/lineage_closed"
EXAMPLE_PHOTOS = ("coffee", "chelsea", "rocket", "astronaut")
EXAMPLE_EDITS = (("sdxl-turbo", 0.7, "oil"), ("sd-turbo", 0.9, "oil"))
EXAMPLE_SLOTS = (496, 497, 498, 499)      # distractor slots the example photos take (figure only)


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


@app.function(timeout=3600, volumes={"/cache": cache}, cpu=4)
def prepare(n_fresh: int) -> dict:
    """CPU only: make sure both photo sets exist (normally cached by the heavy test)."""
    _env()
    from scripts import eval_lineage as E
    old = E.fetch_unsplash(PHOTOS, 700)
    fresh = sorted(pathlib.Path(FRESH).glob("*.png"))
    out = {"old_photos": len(old), "fresh_photos": len(fresh)}
    if len(fresh) < n_fresh:
        raise RuntimeError(f"need {n_fresh} unrelated photos in {FRESH}, found {len(fresh)}: run the heavy "
                           "test's full phase (scripts/modal_lineage_heavy.py) once to fetch them")
    return out


def _photos():
    return sorted(str(p) for p in pathlib.Path(PHOTOS).glob("*.png"))


def _fresh(n):
    return sorted(str(p) for p in pathlib.Path(FRESH).glob("*.png"))[:n]


def _example_photos():
    from skimage import data

    from scripts import eval_lineage as E
    return [E.square512(getattr(data, n)()[:, :, ::-1].copy()) for n in EXAMPLE_PHOTOS]


@app.function(gpu=GPU, timeout=3600, volumes={"/cache": cache}, memory=32768)
def registry() -> dict:
    """Heavy test's registry + depth / edge features; also the figure's 4 extra entries."""
    t0 = time.time()
    _env()
    cache.reload()
    import numpy as np

    from scripts import eval_lineage_closed as C
    from scripts import eval_lineage_heavy as H
    from src.mist2 import pipeline, registry as R
    M = C.Models()
    d = pathlib.Path(HEAVY)
    if (d / "images.npy").exists() and (d / "features.npz").exists():
        imgs = list(np.load(d / "images.npy"))
        f = np.load(d / "features.npz")
        feats = {k: f[k] for k in f.files}
        built = False
    else:
        imgs, feats, _ = H.build_registry(M, _photos(), "full")
        built = True
    M.load_rebuild()
    feats.update(C.registry_extra(M, imgs))
    # figure entries: protect the example photos, give them registry slots
    owner, _ = R.generate_owner_keys()
    reg = R.Registry(":memory:")
    ex = [pipeline.protect(im, C.B.KEY, owner, reg).image for im in _example_photos()]
    exf = H.registry_features(M, ex)
    exf.update(C.registry_extra(M, ex))
    w = pathlib.Path(WORK)
    w.mkdir(parents=True, exist_ok=True)
    np.save(w / "images.npy", np.stack(imgs))
    np.savez(w / "features.npz", **feats)
    np.save(w / "example_images.npy", np.stack(ex))
    np.savez(w / "example_features.npz", **exf)
    cache.commit()
    return {"seconds": time.time() - t0, "registry_rebuilt": built}


def _load():
    import numpy as np
    w = pathlib.Path(WORK)
    imgs = list(np.load(w / "images.npy"))
    f = np.load(w / "features.npz")
    return imgs, {k: f[k] for k in f.files}


@app.function(gpu=GPU, timeout=7200, volumes={"/cache": cache}, memory=32768)
def queries(which: str, shard: int = 0, n_shards: int = 1, smoke: bool = False) -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np
    import torch

    from scripts import eval_lineage_closed as C
    from scripts import eval_lineage_heavy as H
    M = C.Models()
    reg_imgs, reg_feats = _load()
    jobs = C.source_jobs(smoke) if which == "sources" else C.negative_jobs(smoke)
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
    M.drop_editors()
    M.load_rebuild()
    parts = []
    for i in range(0, len(qimgs), 240):
        sc, tm, _ = C.process(M, qimgs[i:i + 240], reg_imgs, reg_feats)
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
           "gpu": torch.cuda.get_device_name(0)}
    if which == "sources":
        out["index"] = [C.SRC_FIRST + j for j in range(C.N_SRC)]
    return out


@app.function(gpu=GPU, timeout=3600, volumes={"/cache": cache}, memory=32768)
def examples() -> dict:
    """Edit + rebuild the scikit-image photos for the README figure and score them against
    the registry with those photos in slots EXAMPLE_SLOTS."""
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np

    from scripts import eval_lineage_closed as C
    from scripts import eval_lineage_heavy as H
    M = C.Models()
    reg_imgs, reg_feats = _load()
    w = pathlib.Path(WORK)
    ex = list(np.load(w / "example_images.npy"))
    exf = np.load(w / "example_features.npz")
    for slot, im in zip(EXAMPLE_SLOTS, ex):
        reg_imgs[slot] = im
    for k in reg_feats:
        reg_feats[k] = reg_feats[k].copy()
        reg_feats[k][list(EXAMPLE_SLOTS)] = exf[k]
    jobs, inputs = [], []
    for e, (ed, s, p) in enumerate(EXAMPLE_EDITS):
        for n, im in enumerate(ex):
            jobs.append({"edit": (ed, s, p), "seed": 777 + 10 * e + n, "post": "none"})
            inputs.append(im)
    q = H.edit_jobs(M, inputs, jobs)
    M.drop_editors()
    M.load_rebuild()
    sc, _, kept = C.process(M, q, reg_imgs, reg_feats, keep=range(len(q)))

    def jpg(a):
        return cv2.imencode(".jpg", cv2.resize(a, (300, 300), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()

    items = []
    for k, jb in enumerate(jobs):
        n = k % len(ex)
        items.append({"photo": EXAMPLE_PHOTOS[n], "slot": EXAMPLE_SLOTS[n], "edit": list(jb["edit"]),
                      "caption": kept[k]["caption"], "original": jpg(ex[n]), "edited": jpg(q[k]),
                      "ip2p": jpg(kept[k]["ip2p"]), "ctrl": jpg(kept[k]["ctrl"])})
    return {"items": items, "scores": sc, "seconds": time.time() - t0}


def _figure(items, ranks, out_dir):
    """One row per example: original | AI-edited | undo rebuild | redraw rebuild."""
    import io

    from PIL import Image, ImageDraw, ImageFont
    T, pad, head, foot = 300, 8, 34, 46
    cols = ["Registered original", "AI-edited (closed stand-in)", "Rebuilt: \"undo\" edit", "Rebuilt: caption + depth"]
    try:
        font = ImageFont.load_default(size=17)
        small = ImageFont.load_default(size=15)
    except TypeError:   # Pillow < 10.1
        font = small = ImageFont.load_default()
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for e in sorted({tuple(it["edit"]) for it in items}):
        rows = [(it, r) for it, r in zip(items, ranks) if tuple(it["edit"]) == e]
        W = 4 * T + 5 * pad
        Hh = head + len(rows) * (T + foot) + pad
        im = Image.new("RGB", (W, Hh), "white")
        d = ImageDraw.Draw(im)
        for c, name in enumerate(cols):
            d.text((pad + c * (T + pad), 8), name, fill="black", font=font)
        for r, (it, rk) in enumerate(rows):
            y = head + r * (T + foot)
            for c, key in enumerate(("original", "edited", "ip2p", "ctrl")):
                im.paste(Image.open(io.BytesIO(it[key])).convert("RGB"), (pad + c * (T + pad), y))
            d.text((pad, y + T + 4), f"{it['photo']}: true photo ranked #{rk['chosen']} of 500 with the rebuild "
                   f"fusion, #{rk['adopt']} with Mist's current best, #{rk['phash']} with pHash", fill="black",
                   font=small)
            d.text((pad, y + T + 22), f"caption used for the redraw: \"{it['caption']}\"", fill=(90, 90, 90),
                   font=small)
        name = f"rebuild_{e[0]}_{str(e[1]).replace('.', '')}_{e[2]}.jpg"
        im.save(os.path.join(out_dir, name), quality=88)
        files.append(name)
    return files


@app.local_entrypoint()
def main(phase: str = "smoke", out: str = "docs/results", note: str = "", src_shards: int = 3,
         neg_shards: int = 6):
    import sys

    import numpy as np
    sys.path.insert(0, str(REPO))
    from scripts import eval_lineage_closed as C

    assert phase in ("smoke", "full")
    smoke = phase == "smoke"
    if smoke:
        src_shards = neg_shards = 1
    t0 = time.time()
    print("prepare:", prepare.remote(0 if smoke else C.N_CAL + C.N_TEST), flush=True)
    rg = registry.remote()
    print("registry:", rg, flush=True)
    ex_call = examples.spawn()
    src_calls = [queries.spawn("sources", s, src_shards, smoke) for s in range(src_shards)]
    negs = list(queries.starmap([("negatives", s, neg_shards, smoke) for s in range(neg_shards)]))
    srcs = [c.get() for c in src_calls]
    exr = ex_call.get()

    def merge(parts):
        return {"meta": sum((p["meta"] for p in parts), []),
                "scores": {m: np.concatenate([p["scores"][m] for p in parts]) for m in parts[0]["scores"]}}

    src, neg = merge(srcs), merge(negs)
    src["index"] = srcs[0]["index"]
    A = C.analyze(src, neg, search=True, max_k=2 if smoke else 4)

    # figure ranks with the chosen fusion, the adopted baseline and pHash
    ranks = []
    combos = {"chosen": A["chosen"]["combo"], "adopt": C.FUSIONS["adopt"], "phash": ["phash"]}
    mats = {k: C.chosen_scores(exr["scores"], v) for k, v in combos.items()}
    for r, it in enumerate(exr["items"]):
        ranks.append({k: int((m[r] > m[r, it["slot"]]).sum()) + 1 for k, m in mats.items()})
    fig_dir = str(REPO / "docs" / "assets" / "closed-model") if not smoke else "modal_out/closed-model"
    files = _figure(exr["items"], ranks, fig_dir)
    pathlib.Path(fig_dir, "examples.json").write_text(json.dumps(
        [{"photo": it["photo"], "edit": it["edit"], "caption": it["caption"], "rank": rk}
         for it, rk in zip(exr["items"], ranks)], indent=1), encoding="utf-8")

    gpu_s = rg["seconds"] + exr["seconds"] + sum(p["seconds"] for p in srcs + negs)
    timing = {"registry_s": rg["seconds"], "examples_s": exr["seconds"],
              "sources": [p["timing"] for p in srcs], "negatives": [p["timing"] for p in negs],
              "gpu_s_total": gpu_s, "wall_s": time.time() - t0}
    n_cont = 2 + src_shards + neg_shards
    cost = (f"GPU time {gpu_s / 60:.0f} min on {srcs[0]['gpu']} across {n_cont} containers (model loading "
            f"included), about ${gpu_s / 3600 * L4_USD_PER_HOUR:.2f} at Modal's L4 list price of "
            f"${L4_USD_PER_HOUR:.2f}/h, paid from free monthly credit")
    nsrc = C.SMOKE["sources"] if smoke else C.N_SRC
    ncal, ntest = (C.SMOKE["cal"], C.SMOKE["test"]) if smoke else (C.N_CAL, C.N_TEST)
    meta = {"phase": "smoke test (tiny, not a result)" if smoke else "full test",
            "date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "gpu": srcs[0]["gpu"], "note": note,
            "cost": cost,
            "setup": (f"{nsrc} sources (registry photos {C.SRC_FIRST}-{C.SRC_FIRST + nsrc - 1}, the heavy test's "
                      f"full-phase sources and seeds) and {ncal + ntest} unrelated photos, each shared once "
                      f"AI-edited and once untouched: {ncal} set the cut-off only, {ntest} count false links only."),
            "setup_lines": [
                "photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources "
                "protected with `pipeline.protect` before the AI saw them",
                f"stand-in closed editors: " + ", ".join(f"{k} (`{v}`)" for k, v in C.EDITORS.items()) +
                f", img2img {C.TURBO_STEPS} steps, CFG 0, strengths {', '.join(map(str, C.STRENGTHS))}; prompts: " +
                "; ".join(f"{k} = \"{v}\"" for k, v in C.PROMPTS.items()),
                "shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)",
                f"undo rebuild: InstructPix2Pix (`{C.IP2P}`), \"{C.UNDO_INSTRUCTION}\", {C.IP2P_STEPS} steps, "
                f"image guidance {C.IP2P_IMG_CFG}, text guidance {C.IP2P_CFG}",
                f"redraw rebuild: BLIP caption (`{C.CAPTIONER}`, style words removed) + depth "
                f"(`{C.DEPTH_MODEL}`) -> SD 1.5 + depth ControlNet (`{C.CN_DEPTH}`) img2img from the edited "
                f"image, strength {C.CTRL_STRENGTH}, {C.CTRL_STEPS} steps, CFG {C.CTRL_CFG}",
                "baseline `adopt` = lab8 + lab16 + DDIM inversion through SD 1.5 (margin), fixed by the heavy test",
                f"development half = sources 0-{C.DEV_SOURCES - 1} with calibration negatives; test half = the rest "
                "with test negatives; the search tried every combination of 1-4 methods from a fixed pool"]}
    A["figures"] = files
    md = C.report_md(A, meta)
    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    if smoke:
        os.makedirs("modal_out", exist_ok=True)
        pathlib.Path("modal_out", "closed-smoke.md").write_text(md, encoding="utf-8")
    else:
        os.makedirs(out, exist_ok=True)
        pathlib.Path(out, f"{date}-ai-lineage-closed.md").write_text(md, encoding="utf-8")
        pathlib.Path(out, f"{date}-ai-lineage-closed.json").write_text(
            json.dumps({"meta": meta, "timing": timing, "analysis": A,
                        "examples": [{k: v for k, v in it.items() if isinstance(v, (str, int, list))}
                                     | {"rank": rk} for it, rk in zip(exr["items"], ranks)]},
                       indent=1, default=float), encoding="utf-8")
    print(md)
    print(json.dumps(timing, indent=1, default=float))
