"""Run the AI lineage test (scripts/eval_lineage.py) on a Modal GPU.

    modal run scripts/modal_lineage_eval.py

Same image recipe and HF cache volume (`mist-hf-cache`) as the other Modal scripts.
A CPU step downloads the photos and the new model weights into the volume first, so
the GPU is not billed for downloads. Only numbers come back: the photos and every
generated image stay inside the containers.

Writes docs/results/<date>-ai-lineage.md / .json (or --out).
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
    .apt_install("libglib2.0-0", "libgl1")
    .pip_install(
        "torch>=2.6", "torchvision",
        "diffusers>=0.30", "transformers>=4.44", "accelerate",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "pillow", "pyarrow", "huggingface_hub",
    )
    .run_commands(
        "python -c 'import diffusers.utils as u; assert u.is_torch_available(); "
        "from diffusers import AutoPipelineForImage2Image, StableDiffusionImg2ImgPipeline; "
        "from transformers import CLIPVisionModelWithProjection, AutoModel; print(\"deps ok\")'"
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-lineage-eval", image=image)
PHOTOS = "/cache/lineage_photos"


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


@app.function(timeout=2400, volumes={"/cache": cache}, cpu=4)
def prepare(n_photos: int) -> dict:
    """CPU only: photos + model weights into the volume."""
    _env()
    from diffusers import DiffusionPipeline
    from huggingface_hub import snapshot_download

    from scripts import eval_lineage as E
    paths = E.fetch_unsplash(PHOTOS, n_photos)
    DiffusionPipeline.download(E.SD15)
    DiffusionPipeline.download(E.SDXL_TURBO, variant="fp16")
    for m in ("openai/clip-vit-large-patch14", "facebook/dinov2-base"):
        snapshot_download(m, allow_patterns=["*.json", "*.txt", "*.safetensors"])
    cache.commit()
    return {"photos": len(paths)}


@app.function(gpu=GPU, timeout=3600, volumes={"/cache": cache}, memory=24576)
def run_eval() -> dict:
    _env()
    cache.reload()
    from scripts import eval_lineage as E
    paths = sorted(str(p) for p in pathlib.Path(PHOTOS).glob("*.png"))
    return E.run(paths)


@app.local_entrypoint()
def main(out: str = "docs/results", note: str = ""):
    import sys
    sys.path.insert(0, str(REPO))
    from scripts import eval_lineage as E

    need = sum(E.SPLITS.values())
    print("prepare:", prepare.remote(need + 40), flush=True)
    R = run_eval.remote()
    gpu_s = R["seconds"]
    cost = (f"GPU time {gpu_s / 60:.1f} min on one {R['gpu']} (model loading excluded), about "
            f"${gpu_s / 3600 * L4_USD_PER_HOUR:.2f} at Modal's L4 list price of ${L4_USD_PER_HOUR:.2f}/h, "
            "paid from free monthly credit (the CPU download step is extra and small)")
    meta = {"date": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "cost": cost, "note": note}
    md = E.report_md(R, meta)
    date = dt.datetime.utcnow().strftime("%Y-%m-%d")
    os.makedirs(out, exist_ok=True)
    pathlib.Path(out, f"{date}-ai-lineage.md").write_text(md, encoding="utf-8")
    pathlib.Path(out, f"{date}-ai-lineage.json").write_text(
        json.dumps({"meta": meta, **R}, indent=1, default=float), encoding="utf-8")
    print(md)
