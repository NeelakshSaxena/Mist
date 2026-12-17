"""MIST-ARENA on Modal: CPU suites on real photos, then the GPU transfer test.

    modal run scripts/modal_arena.py                    # CPU suites + GPU transfer (60 people)
    modal run scripts/modal_arena.py --gpu-ids 0        # CPU suites only (no GPU billed)
    modal run scripts/modal_arena.py --gpu-ids 8 --models sdxl-turbo   # quick GPU check

Cost control (credit left when this was written: about $4):
  * every download and check that needs no GPU runs in CPU containers first, and the
    GPU job does not start if they fail;
  * the GPU function has a hard Modal timeout (GPU_TIMEOUT_MIN) and an in-script time
    budget that stops between models and still returns what it has;
  * models run held-out first, so a budget stop loses the SD 1.5 repeat, not the new result.
At Modal's L4 list price ($0.80/h) the GPU part cannot exceed about $1.10 before the
timeout kills it; CPU and memory add a little on top.

Writes docs/results/<date>-arena-cpu.{md,json} and <date>-arena-transfer.{md,json}.
"""
import datetime as dt
import json
import os
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
GPU = os.environ.get("MIST_MODAL_GPU", "L4")
L4_USD_PER_HOUR = 0.80
GPU_TIMEOUT_MIN = int(os.environ.get("ARENA_GPU_TIMEOUT_MIN", "80"))
BUDGET_MIN = float(os.environ.get("ARENA_BUDGET_MIN", "62"))   # stop starting new models after this many minutes

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libgl1", "build-essential")
    .pip_install(
        "torch>=2.6", "torchvision",
        "diffusers>=0.30", "transformers>=4.44", "accelerate",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "scikit-learn", "pillow", "pyarrow", "huggingface_hub", "pytest",
        "insightface==0.7.3", "onnxruntime",
    )
    .run_commands(
        "python -c 'import diffusers.utils as u; assert u.is_torch_available(); import insightface, "
        "onnxruntime; from diffusers import AutoPipelineForImage2Image; print(\"deps ok\")'"
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-arena", image=image)


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.environ["TORCH_HOME"] = "/cache/torch"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


def _fetch_photos(dst: str, n_unsplash: int) -> dict:
    """Kodak 24 plus up to n Unsplash Lite photos (research use; never redistributed)."""
    import random
    import urllib.request

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    os.makedirs(dst, exist_ok=True)
    kf = [f for f in list_repo_files("danjacobellis/kodak", repo_type="dataset") if f.endswith(".parquet")][0]
    p = hf_hub_download("danjacobellis/kodak", kf, repo_type="dataset")
    k = 0
    for i, r in enumerate(pq.read_table(p).column("image").to_pylist()):
        open(os.path.join(dst, f"kodak_{i:02d}.png"), "wb").write(r["bytes"])
        k += 1
    u = 0
    try:
        p = hf_hub_download("1aurent/unsplash-lite", "data/train-00000-of-00003.parquet", repo_type="dataset")
        rows = pq.read_table(p, columns=["photo"]).column("photo").to_pylist()
        rows = [r for r in rows if r.get("width") and r.get("height")
                and max(r["width"], r["height"]) / min(r["width"], r["height"]) < 1.8]
        random.Random(1).shuffle(rows)
        for r in rows:
            if u >= n_unsplash:
                break
            try:
                data = urllib.request.urlopen(r["image_url"] + "?w=768&fm=jpg&q=95", timeout=30).read()
                open(os.path.join(dst, f"unsplash_{r['id']}.jpg"), "wb").write(data)
                u += 1
            except Exception as e:  # noqa: BLE001
                print("skip", r.get("id"), type(e).__name__)
    except Exception as e:  # noqa: BLE001
        print("Unsplash Lite unavailable:", type(e).__name__, e)
    return {"kodak": k, "unsplash": u}


@app.function(cpu=4, memory=8192, timeout=3600, volumes={"/cache": cache})
def arena_cpu(n_unsplash: int, transforms: list, commit: str = "") -> dict:
    """Watermark and finder suites on Kodak 24 + Unsplash Lite photos (CPU only)."""
    _env()
    if commit:
        os.environ["GITHUB_SHA"] = commit
    import subprocess
    subprocess.run(["python", "-m", "pytest", "-q", "tests/test_arena.py"], check=True)
    got = _fetch_photos("/tmp/photos", n_unsplash)
    from src.mist2.arena import data, report, suites
    ds = data.from_folder("/tmp/photos", licence="Kodak: no licence stated by the source dataset (danjacobellis/kodak); "
                          "Unsplash Lite: Unsplash Lite dataset terms, not redistributed",
                          group_by="file", size=512)
    out = {"photos": got}
    for name in ("watermark", "finder"):
        res, man = suites.SUITES[name](ds, transforms, seed=0)
        res["notes"].append(f"photos: {got['kodak']} Kodak + {got['unsplash']} Unsplash Lite, resized to 512x512")
        out[name] = {"result": res, "manifest": man, "md": report.RENDER[name](res)}
        print(out[name]["md"], flush=True)
    return out


@app.function(cpu=4, memory=16384, timeout=2400, volumes={"/cache": cache})
def prepare(models: list) -> dict:
    """CPU only: LFW, InsightFace and model weights into the volume; face-detector check."""
    _env()
    from diffusers import DiffusionPipeline

    from scripts import arena_transfer as T
    from scripts import eval_face_recreation as E
    people = E.load_lfw("/cache/lfw")
    fid = E.FaceID("/cache/insightface")
    names = E.pick_identities(people, 40, 2, 0)
    found = sum(fid(E.face_crop(people[p][0])) is not None for p in names)
    print(f"face detection on {len(names)} clean crops: {found}/{len(names)}", flush=True)
    if found < 0.9 * len(names):
        raise RuntimeError(f"face detector found only {found}/{len(names)} faces; not starting the GPU")
    got = {}
    for m in models + ["_cloak_vae"]:
        repo = "stabilityai/sd-vae-ft-mse" if m == "_cloak_vae" else T.MODELS[m]["repo"]
        if m == "_cloak_vae":
            from huggingface_hub import snapshot_download
            snapshot_download(repo)
            got[m] = "ok"
            continue
        try:
            DiffusionPipeline.download(repo, variant="fp16")
            got[m] = "fp16"
        except Exception as e:  # noqa: BLE001
            print(m, "no fp16 variant:", type(e).__name__, e, flush=True)
            DiffusionPipeline.download(repo)
            got[m] = "full"
    cache.commit()
    return {"detect_check": f"{found}/{len(names)}", "weights": got}


@app.function(gpu=GPU, cpu=4, memory=24576, timeout=GPU_TIMEOUT_MIN * 60, volumes={"/cache": cache})
def run_transfer(n_ids: int, models: list, cloak_steps: int, strengths, cloak_eps=(4,),
                 budget_min: float = 62.0) -> dict:
    _env()
    cache.reload()
    os.environ["HF_HUB_OFFLINE"] = "1"      # weights were fetched on CPU; never download on the GPU
    from scripts import arena_transfer as T
    from scripts import eval_face_recreation as E
    # Protected photos are kept in this private volume so later runs skip the cloak (about 45 s each).
    res = T.run(E.load_lfw("/cache/lfw"), n_ids, tuple(models), cloak_steps, budget_min=budget_min,
                strengths=strengths, cloak_cache="/cache/arena_cloaks", cloak_eps=tuple(cloak_eps))
    cache.commit()
    return res


@app.local_entrypoint()
def main(gpu_ids: int = 60, models: str = "sdxl-turbo sd-turbo sd15", cloak_steps: int = 100,
         strengths: str = "0.5", n_unsplash: int = 100, cpu_suites: bool = True, tag: str = "",
         out: str = "docs/results", note: str = "", cloak_eps: str = "4"):
    """strengths: "0.5" for every model, or per model: "sdxl-turbo=0.2,0.3 sd-turbo=0.3".
    cloak_eps: cloak strengths in 1/255, e.g. "4 8" (4 is read from the cloak cache when present)."""
    import sys
    sys.path.insert(0, str(REPO))
    from src.mist2.arena.transforms import TRANSFORMS

    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    os.makedirs(out, exist_ok=True)
    mlist = models.split()
    if "=" in strengths:
        st = {k: [float(x) for x in v.split(",")] for k, v in (w.split("=") for w in strengths.split())}
        mlist = [m for m in mlist if m in st]
    else:
        st = [float(x) for x in strengths.replace(",", " ").split()]
    suffix = f"-{tag}" if tag else ""
    commit = os.environ.get("GITHUB_SHA", "")
    cpu_job = arena_cpu.spawn(n_unsplash, list(TRANSFORMS), commit) if cpu_suites else None
    if gpu_ids:
        from scripts import arena_transfer as T0
        print("prepare:", prepare.remote(mlist), flush=True)
        res = run_transfer.remote(gpu_ids, mlist, cloak_steps, st, [T0.norm_variant(e) for e in cloak_eps.split()],
                                  BUDGET_MIN)   # read here, where the workflow's env is set
        from scripts import arena_transfer as T
        S = T.summarise(res)
        mins = res["seconds"] / 60
        meta = {"gpu": res["gpu"], "date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "note": note,
                "cost": f"GPU function {mins:.1f} min, about ${mins / 60 * L4_USD_PER_HOUR:.2f} at the L4 "
                        f"list price of ${L4_USD_PER_HOUR:.2f}/h (container start and Modal's CPU/memory "
                        "charges not included)"}
        md = T.report_md(S, res, meta)
        idmap = {p: i + 1 for i, p in enumerate(res["ids"])}
        keep = {"meta": meta, "summary": S, "timing": res["timing"], "skipped": res["skipped"], "errors": res.get("errors"), "strengths": st, "cloak_eps": res.get("cloak_eps"),
                "rows": {m: [{**r, "id": idmap[r["id"]]} for r in v["rows"]] for m, v in res["per_model"].items()},
                "inputs": [{**r, "id": idmap[r["id"]]} for r in res["inputs"]]}
        pathlib.Path(out, f"{date}-arena-transfer{suffix}.md").write_text(md, encoding="utf-8")
        pathlib.Path(out, f"{date}-arena-transfer{suffix}.json").write_text(json.dumps(keep, indent=1, default=float),
                                                                    encoding="utf-8")
        print(md)
    if cpu_job is not None:
        c = cpu_job.get()
        md = (f"# ARENA CPU baseline on real photos\n\n> {note}\n\n"
              f"Photos: {c['photos']['kodak']} Kodak + {c['photos']['unsplash']} Unsplash Lite, each its own "
              "group, resized to 512x512. **Status: experimental.**\n\n"
              + "\n".join(c[s]["md"] for s in ("watermark", "finder")))
        pathlib.Path(out, f"{date}-arena-cpu{suffix}.md").write_text(md, encoding="utf-8")
        pathlib.Path(out, f"{date}-arena-cpu{suffix}.json").write_text(
            json.dumps({s: c[s]["result"] for s in ("watermark", "finder")}, indent=1, default=float),
            encoding="utf-8")
        pathlib.Path(out, f"{date}-arena-cpu{suffix}.manifest.json").write_text(
            json.dumps(c["watermark"]["manifest"], indent=1), encoding="utf-8")
        print(md)
