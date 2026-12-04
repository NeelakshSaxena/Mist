"""Run the AI-protection eval (scripts/eval_ai_protection.py) on a Modal GPU.

    modal run scripts/modal_eval.py                      # 8 Unsplash photos, strength 0.5, all purifications
    modal run scripts/modal_eval.py --n-images 30 --strengths "0.3 0.5 0.7"

Needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET (or `modal token new`). Cheapest GPU that
fits SD-1.5 + the fp32 VAE comfortably is an L4 (24 GB). Model weights are cached in
the Modal volume `mist-hf-cache`, so re-runs skip the download.

Photos: Unsplash Lite (research use allowed, photos must not be redistributed), with
the Kodak 24 set as a fallback. Only report.md / summary.json / results.csv come back;
the grids (which contain the photos) stay inside the Modal container.
"""
import os
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
GPU = os.environ.get("MIST_MODAL_GPU", "L4")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libgl1")
    .pip_install(
        "torch>=2.6", "torchvision",
        "diffusers>=0.30", "transformers>=4.44", "accelerate", "lpips",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "scikit-learn", "pillow", "pyarrow", "huggingface_hub", "pytest",
    )
    # fail at build time (no GPU billed) if diffusers can't see torch
    .run_commands(
        "python -c 'import diffusers.utils as u; assert u.is_torch_available(); "
        "from diffusers import AutoencoderKL, StableDiffusionImg2ImgPipeline; print(\"deps ok\")'"
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-ai-eval", image=image)


def _fetch_images(dst: str, n: int) -> int:
    import random
    import urllib.request

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    os.makedirs(dst, exist_ok=True)
    got = 0
    try:
        p = hf_hub_download("1aurent/unsplash-lite", "data/train-00000-of-00003.parquet", repo_type="dataset")
        rows = pq.read_table(p, columns=["photo"]).column("photo").to_pylist()
        rows = [r for r in rows if r.get("width") and r.get("height")
                and max(r["width"], r["height"]) / min(r["width"], r["height"]) < 1.8]
        random.Random(0).shuffle(rows)
        for r in rows:
            if got >= n:
                break
            try:
                data = urllib.request.urlopen(r["image_url"] + "?w=768&fm=jpg&q=95", timeout=30).read()
                open(os.path.join(dst, f"unsplash_{r['id']}.jpg"), "wb").write(data)
                got += 1
            except Exception as e:  # noqa: BLE001
                print("skip", r.get("id"), type(e).__name__)
    except Exception as e:  # noqa: BLE001
        print("Unsplash Lite unavailable:", type(e).__name__, e)
    if got < n:
        print(f"only {got} Unsplash photos; topping up from Kodak 24")
        kf = [f for f in list_repo_files("danjacobellis/kodak", repo_type="dataset") if f.endswith(".parquet")][0]
        p = hf_hub_download("danjacobellis/kodak", kf, repo_type="dataset")
        for i, r in enumerate(pq.read_table(p).column("image").to_pylist()):
            if got >= n:
                break
            open(os.path.join(dst, f"kodak_{i:02d}.png"), "wb").write(r["bytes"])
            got += 1
    print("images ready:", got)
    return got


@app.function(gpu=GPU, timeout=3600, volumes={"/cache": cache})
def run_eval(n_images: int, strengths: str, purify: str, cloak_steps: int) -> dict:
    import subprocess

    os.environ["HF_HOME"] = "/cache/hf"
    os.environ["TORCH_HOME"] = "/cache/torch"
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    # cheap CPU-side checks of the cloak's differentiable purifications before spending GPU time
    subprocess.run(["python", "-m", "pytest", "-q", "tests/test_cloak_eot.py"], cwd="/root/Mist", check=True)
    _fetch_images("/tmp/imgs", n_images)
    out = "/tmp/runs/eval"
    cmd = ["python", "-m", "scripts.eval_ai_protection", "--images", "/tmp/imgs", "--max", str(n_images),
           "--model", "stable-diffusion-v1-5/stable-diffusion-v1-5", "--out", out,
           "--cloak-steps", str(cloak_steps), "--strengths", *strengths.split(), "--purify", *purify.split()]
    print("+", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd="/root/Mist", check=True, env={**os.environ, "PYTHONUTF8": "1"})
    finally:
        cache.commit()
    return {name: open(os.path.join(out, name), encoding="utf-8").read()
            for name in ("report.md", "summary.json", "results.csv") if os.path.exists(os.path.join(out, name))}


@app.local_entrypoint()
def main(n_images: int = 8, strengths: str = "0.5", purify: str = "none jpeg75 resize0.5 blur1.0",
         cloak_steps: int = 100, out: str = "modal_out"):
    files = run_eval.remote(n_images, strengths, purify, cloak_steps)
    os.makedirs(out, exist_ok=True)
    for name, text in files.items():
        pathlib.Path(out, name).write_text(text, encoding="utf-8")
    print(files.get("report.md", "(no report produced)"))
