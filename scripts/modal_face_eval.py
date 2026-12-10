"""Run the face-recreation test (scripts/eval_face_recreation.py) on Modal GPUs.

    modal run scripts/modal_face_eval.py                       # img2img (30 people) + LoRA (3 people)
    modal run scripts/modal_face_eval.py --lora-ids 0          # img2img only
    modal run scripts/modal_face_eval.py --i2i-ids 8 --lora-ids 1 --lora-steps 200   # quick check
    # new pipeline cloak vs current cloak, with JPEG and resize, 5 img2img containers + 1 per LoRA identity
    modal run scripts/modal_face_eval.py --conditions all --shards 5 \
        --lora-conditions "clean mist mist_jpeg75 mistx mistx_jpeg75" --tag pipeline-cloak

Same image recipe and HF cache volume as scripts/modal_eval.py, plus InsightFace (ArcFace)
and peft. The two tests run in parallel on two L4s. Only numbers come back: the face photos
and every generated image stay inside the containers.

Writes docs/results/<date>-face-recreation.md / .json (or --out).
"""
import datetime as dt
import json
import os
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
GPU = os.environ.get("MIST_MODAL_GPU", "L4")
L4_USD_PER_HOUR = 0.80          # Modal list price for an L4, December 2026

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libgl1", "build-essential")
    .pip_install(
        "torch>=2.6", "torchvision",
        "diffusers>=0.30", "transformers>=4.44", "accelerate", "peft>=0.12",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "scikit-learn", "pillow", "huggingface_hub",
        "insightface==0.7.3", "onnxruntime",
    )
    .run_commands(
        "python -c 'import diffusers.utils as u; assert u.is_torch_available(); import peft, insightface, "
        "onnxruntime; from insightface.app import FaceAnalysis; print(\"deps ok\")'"
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-face-eval", image=image)


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.environ["TORCH_HOME"] = "/cache/torch"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


@app.function(timeout=1800, volumes={"/cache": cache})
def prepare() -> dict:
    """CPU only: download LFW and the InsightFace weights into the volume once."""
    _env()
    from scripts import eval_face_recreation as E
    people = E.load_lfw("/cache/lfw")
    fid = E.FaceID("/cache/insightface")
    cache.commit()
    # CPU sanity check before any GPU time: the detector must find the face in our crops
    names = E.pick_identities(people, 40, 2, 0)
    found = sum(fid(E.face_crop(people[p][0])) is not None for p in names)
    print(f"face detection on {len(names)} clean crops: {found}/{len(names)}", flush=True)
    if found < 0.9 * len(names):
        raise RuntimeError(f"face detector found only {found}/{len(names)} faces; fix before using the GPU")
    return {"detect_check": f"{found}/{len(names)}","identities": len(people), "photos": sum(len(v) for v in people.values()),
            "with_2+": sum(len(v) >= 2 for v in people.values()),
            "with_12+": sum(len(v) >= 12 for v in people.values())}


@app.function(gpu=GPU, timeout=7200, volumes={"/cache": cache})
def run_img2img(n_ids: int, strengths: list, cloak_steps: int, conditions: list, shard: list,
                new_cloak_steps: int) -> dict:
    _env()
    cache.reload()
    from scripts import eval_face_recreation as E
    return E.img2img_test(E.load_lfw("/cache/lfw"), n_ids, tuple(strengths), cloak_steps,
                          conditions=tuple(conditions), shard=tuple(shard), new_cloak_steps=new_cloak_steps)


@app.function(gpu=GPU, timeout=7200, volumes={"/cache": cache})
def run_lora(n_ids: int, steps: int, cloak_steps: int, exclude: list, conditions: list, only: list,
             new_cloak_steps: int) -> dict:
    _env()
    cache.reload()
    from scripts import eval_face_recreation as E
    return E.lora_test(E.load_lfw("/cache/lfw"), n_ids, steps=steps, cloak_steps=cloak_steps,
                       exclude=tuple(exclude), conditions=tuple(conditions), only=list(only),
                       new_cloak_steps=new_cloak_steps)


@app.local_entrypoint()
def main(i2i_ids: int = 30, strengths: str = "0.3 0.5 0.7", lora_ids: int = 3, lora_steps: int = 400,
         cloak_steps: int = 100, out: str = "docs/results", note: str = "",
         conditions: str = "base", lora_conditions: str = "clean mist mist_jpeg75",
         shards: int = 1, new_cloak_steps: int = 100, tag: str = ""):
    """conditions: "base" (the four of the 2026-12-10 run), "all", or a space-separated list from
    eval_face_recreation.COND_ORDER. shards: img2img containers in parallel (LoRA uses one per
    identity when shards > 1). tag: suffix for the report file name."""
    import sys
    sys.path.insert(0, str(REPO))
    from scripts import eval_face_recreation as E

    conds = (E.BASE_CONDS if conditions == "base" else E.COND_ORDER if conditions == "all"
             else conditions.split())
    lconds = lora_conditions.split()
    print("prepare:", prepare.remote(), flush=True)
    i2i_jobs, lora_jobs = [], []
    if i2i_ids:
        n = max(1, min(shards, i2i_ids))
        i2i_jobs = [run_img2img.spawn(i2i_ids, [float(s) for s in strengths.split()], cloak_steps, conds,
                                      [i, n], new_cloak_steps) for i in range(n)]
    if lora_ids:
        # LoRA identities are drawn independently; overlap with the img2img set doesn't matter
        groups = [[i] for i in range(lora_ids)] if shards > 1 else [list(range(lora_ids))]
        lora_jobs = [run_lora.spawn(lora_ids, lora_steps, cloak_steps, [], lconds, g, new_cloak_steps)
                     for g in groups]
    i2i = E.merge_img2img([j.get() for j in i2i_jobs]) if i2i_jobs else None
    lora = E.merge_lora([j.get() for j in lora_jobs]) if lora_jobs else None
    res = {k: v for k, v in (("i2i", i2i), ("lora", lora)) if v}

    S = E.summarise(i2i, lora)
    secs = {k: round(v["seconds"]) for k, v in res.items()}
    gpu_s = sum(secs.values())
    newc = sum(v.get("new_cloak_seconds", 0) for v in res.values())
    newn = sum(v.get("new_cloak_images", 0) for v in res.values())
    cost = (f"GPU time: {', '.join(f'{k} {v / 60:.1f} min' for k, v in secs.items())} across "
            f"{len(i2i_jobs) + len(lora_jobs)} L4 containers, including model loading inside them "
            f"(container start-up and image build excluded), about ${gpu_s / 3600 * L4_USD_PER_HOUR:.2f} "
            f"at Modal's L4 list price of ${L4_USD_PER_HOUR:.2f}/h, paid from free monthly credit.")
    if newn:
        cost += (f" The new cloak took {newc / newn:.0f} s per photo ({newn} photos, {newc / 60:.1f} min of "
                 f"that total).")
    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    meta = {"gpu": (i2i or lora or {}).get("gpu", "?"), "date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            "cost": cost, "note": note, "new_cloak_steps": new_cloak_steps, "gpu_seconds": gpu_s,
            "usd_estimate": round(gpu_s / 3600 * L4_USD_PER_HOUR, 2)}
    md = E.report_md(S, i2i, lora, meta)

    # identities are anonymised in what we keep: LFW names are public, but nothing needs them
    def anon(rows, ids):
        m = {p: i + 1 for i, p in enumerate(ids)}
        return [{**r, "id": m[r["id"]]} for r in rows]
    keep = {"meta": meta, "summary": S,
            "img2img_rows": anon(i2i["rows"], i2i["ids"]) if i2i else None,
            "img2img_inputs": anon(i2i["inputs"], i2i["ids"]) if i2i else None,
            "lora_rows": anon(lora["rows"], lora["ids"]) if lora else None}
    if lora:
        m = {p: i + 1 for i, p in enumerate(lora["ids"])}
        for r in S["lora"]["per_identity"] + S["lora"]["train_info"]:
            r["id"] = m[r["id"]]
    os.makedirs(out, exist_ok=True)
    stem = f"{date}-face-recreation" + (f"-{tag}" if tag else "")
    pathlib.Path(out, f"{stem}.md").write_text(md, encoding="utf-8")
    pathlib.Path(out, f"{stem}.json").write_text(json.dumps(keep, indent=1, default=float), encoding="utf-8")
    print(md)
