"""Check `mist2.inversion` (route C of lineage.trace) end to end on Modal.

    modal run scripts/modal_inversion_check.py

GPU part (one L4): index the 500-photo test registry with the new code, make fresh heavy edits
of 12 registered photos the tests never used (SD 1.5 at 0.7 and 0.9, SDXL-Turbo at 0.7) plus 12
unrelated photos, and trace each one through `lineage.trace(..., inversion=...)`, once with
SD 1.5 only and once with SDXL on.  Expected from the tests (500 photos, same cut-offs):
SD 1.5 at 0.7 almost all linked, SDXL-Turbo at 0.7 about 1 in 10 with SD 1.5 only and about
half with SDXL, no unrelated photo linked.  12 sources is a smoke check of the code, not a result.

CPU part (8 vCPUs, no GPU): seconds to index one photo and to trace one image, SD 1.5 only and
with SDXL, to answer "will it run on my laptop without a GPU".

Reuses the photos cached by the earlier lineage tests in the `mist-hf-cache` volume.
Writes docs/results/<date>-inversion-check.md.
"""
import datetime as dt
import os
import pathlib
import time

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
L4_USD_PER_HOUR = 0.80
CPU_USD_PER_HOUR = 8 * 0.0473 + 32 * 0.008   # 8 physical cores + 32 GB, Modal list price Dec 2026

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
app = modal.App("mist-inversion-check", image=image)
CLOSED = "/cache/lineage_closed"
FRESH = "/cache/lineage_heavy_negatives"
SOURCES = range(200, 212)        # registry photos 200..211: no earlier test edited them
NEGATIVES = range(2000, 2012)    # unrelated photos 2000..2011: no earlier test used them
EDITS = (("sd15", 0.7), ("sd15", 0.9), ("sdxl-turbo", 0.7))


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


def _check_one(I, L, reg, idx, img, k=5):
    """Trace with SDXL on and, from the same cosines, the SD 1.5-only decision."""
    import numpy as np
    t = time.time()
    cos = idx.cosines([img])
    s_sd = I.fuse(cos, sdxl=False)[0]
    s_xl = I.fuse(cos, sdxl=True)[0] if idx._use_xl() else None
    sec = time.time() - t

    def decide(s, thr):
        o = np.argsort(-s)
        return {"top": idx.ids[o[0]], "margin": float(s[o[0]] - s[o[1]]), "linked": bool(s[o[0]] - s[o[1]] >= thr)}

    out = {"sd15": decide(s_sd, I.THRESHOLD_SD15), "seconds": sec}
    if s_xl is not None:
        out["sdxl"] = decide(s_xl, I.THRESHOLD_SDXL)
    return out


@app.function(gpu="L4", timeout=3600, volumes={"/cache": cache}, memory=32768)
def gpu_check() -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import cv2
    import numpy as np
    import torch

    from scripts import eval_lineage_heavy as H
    from src.mist2 import inversion as I
    from src.mist2 import lineage as L
    from src.mist2.registry import Registry

    reg_imgs = list(np.load(pathlib.Path(CLOSED) / "images.npy"))
    fresh = sorted(str(p) for p in pathlib.Path(FRESH).glob("*.png"))
    # 1. heavy edits with the test's own img2img settings, then free that memory
    M = H.Models()
    prompt = list(H.PROMPTS)[0]
    queries = []
    for model, s in EDITS:
        srcs = [reg_imgs[i] for i in SOURCES]
        outs = M.edit(model, srcs, s, H.PROMPTS[prompt], [90000 + i for i in SOURCES])
        queries += [{"kind": f"{model}@{s}", "truth": i, "img": o} for i, o in zip(SOURCES, outs)]
    queries += [{"kind": "unrelated", "truth": None, "img": cv2.imread(fresh[i])} for i in NEGATIVES]
    del M
    torch.cuda.empty_cache()
    t_edit = time.time() - t0
    # 2. index the registry with the new module (ids 1..500)
    reg = Registry()
    idx = I.InversionIndex(reg, sdxl=None)        # auto: on with a >= 10 GB GPU
    ta = time.time()
    idx.add(list(range(1, len(reg_imgs) + 1)), reg_imgs)
    t_index = time.time() - ta
    # 3. trace every query: once through lineage.trace (the real entry point), and the margins
    rows = []
    for q in queries:
        tr = L.trace(q["img"], b"k" * 32, reg, phash_threshold=None, inversion=idx)
        r = _check_one(I, L, reg, idx, q["img"])
        truth = q["truth"] + 1 if q["truth"] is not None else None
        rows.append({"kind": q["kind"], "truth": truth, "trace_found": tr.found, "trace_source": tr.source_id,
                     "trace_method": tr.method, "trace_score": tr.score, **r})
    return {"rows": rows, "edit_s": t_edit, "index_s": t_index, "n_registry": len(reg_imgs),
            "sdxl_on": idx.sdxl, "gpu": torch.cuda.get_device_name(0),
            "gpu_gb": torch.cuda.get_device_properties(0).total_memory / 2 ** 30,
            "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "seconds": time.time() - t0}


@app.function(cpu=8, memory=32768, timeout=3600, volumes={"/cache": cache})
def cpu_timing() -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import numpy as np
    import torch

    from src.mist2 import inversion as I
    from src.mist2.registry import Registry
    torch.set_num_threads(8)
    reg_imgs = list(np.load(pathlib.Path(CLOSED) / "images.npy"))[:6]
    out = {"threads": torch.get_num_threads()}
    for use_xl in (False, True):
        reg = Registry()
        idx = I.InversionIndex(reg, sdxl=use_xl, device="cpu")
        tl = time.time()
        idx.models.load_sd()
        if use_xl:
            _ = idx.sdxl
        load = time.time() - tl
        ta = time.time()
        idx.add([1, 2, 3, 4, 5], reg_imgs[:5])
        add = (time.time() - ta) / 5
        tq = time.time()
        idx.search(reg_imgs[5])
        q = time.time() - tq
        out["sdxl" if use_xl else "sd15"] = {"load_s": load, "index_s_per_photo": add, "trace_s": q}
    out["seconds"] = time.time() - t0
    return out


def _report(g, c, note):
    import numpy as np
    kinds = [f"{m}@{s}" for m, s in EDITS] + ["unrelated"]
    lines = [f"# Inversion route check ({dt.date.today().isoformat()})", "",
             "Checks the new `mist2.inversion` code (route C of `lineage.trace`) end to end. "
             f"Registry: the {g['n_registry']} photos of the earlier lineage tests, indexed by the new code. "
             f"Queries: fresh heavy edits of 12 registered photos no earlier test edited, and 12 unrelated "
             "photos. 12 per row is a check that the code works, not a measurement; the measured rates "
             "are in 2026-12-10-ai-lineage-heavy-full.md and 2026-12-10-ai-lineage-sdxl.md.", ""]
    if note:
        lines += [note, ""]
    lines += [f"GPU: {g['gpu']} ({g['gpu_gb']:.0f} GB), SDXL on: {g['sdxl_on']}, peak GPU memory "
              f"{g['peak_gb']:.1f} GB.", "",
              "| query | n | linked, SD 1.5 only | linked, with SDXL | wrong photo linked | trace() agrees |",
              "|---|---|---|---|---|---|"]
    for kd in kinds:
        rs = [r for r in g["rows"] if r["kind"] == kd]
        right = lambda d: sum(r[d]["linked"] and r[d]["top"] == r["truth"] for r in rs if d in r)
        wrong = sum((r["sdxl" if "sdxl" in r else "sd15"]["linked"]) and r["truth"] != r["sdxl" if "sdxl" in r else "sd15"]["top"]
                    for r in rs)
        agree = sum(r["trace_found"] == r["sdxl" if "sdxl" in r else "sd15"]["linked"] for r in rs)
        xl = right("sdxl") if any("sdxl" in r for r in rs) else "off"
        lines.append(f"| {kd} | {len(rs)} | {right('sd15')} | {xl} | {wrong} | {agree}/{len(rs)} |")
    qs = np.median([r["seconds"] for r in g["rows"]])
    lines += ["", "Speed and memory:", "",
              f"- GPU ({g['gpu']}): indexing {g['n_registry']} photos took {g['index_s'] / 60:.1f} min "
              f"({g['index_s'] / g['n_registry']:.2f} s per photo); tracing one image {qs:.1f} s (median).",
              f"- CPU ({c['threads']} threads, no GPU): SD 1.5 only: load {c['sd15']['load_s']:.0f} s, "
              f"{c['sd15']['index_s_per_photo']:.1f} s to index a photo, {c['sd15']['trace_s']:.0f} s to trace "
              f"an image. With SDXL: load {c['sdxl']['load_s']:.0f} s, {c['sdxl']['index_s_per_photo']:.1f} s "
              f"per photo, {c['sdxl']['trace_s']:.0f} s per image.", ""]
    gpu_usd = g["seconds"] / 3600 * L4_USD_PER_HOUR
    cpu_usd = c["seconds"] / 3600 * CPU_USD_PER_HOUR
    lines += [f"Cost: {g['seconds'] / 60:.0f} min on the L4 and {c['seconds'] / 60:.0f} min on CPU, about "
              f"${gpu_usd + cpu_usd:.2f} at Modal list prices, paid from free monthly credit.", ""]
    return "\n".join(lines)


@app.local_entrypoint()
def main(out: str = "docs/results", note: str = ""):
    import json
    gc = gpu_check.spawn()
    c = cpu_timing.remote()
    g = gc.get()
    md = _report(g, c, note)
    print(md)
    p = pathlib.Path(out)
    p.mkdir(parents=True, exist_ok=True)
    stem = p / f"{dt.date.today().isoformat()}-inversion-check"
    stem.with_suffix(".md").write_text(md)
    stem.with_suffix(".json").write_text(json.dumps({"gpu": g, "cpu": c}, indent=1, default=float))
