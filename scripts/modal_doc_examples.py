"""Render the README's "what AI does to it" figure on a Modal GPU.

    modal run scripts/modal_doc_examples.py            # writes docs/assets/examples/ai_*.jpg + ai_examples.json

Same image and weights as scripts/modal_eval.py (SD 1.5 img2img, VAE sd-vae-ft-mse, L4).
Photos are the freely licensed scikit-image samples listed in docs/assets/CREDITS.md, so the
figures can live in the repo. Three photos is an illustration, not a measurement: the numbers
to quote are in docs/MIST2.md (*Measured results*).
"""
import json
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
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-doc-examples", image=image)


@app.function(gpu=GPU, timeout=1800, volumes={"/cache": cache})
def render(strengths: list, cloak_steps: int) -> dict:
    import io
    import sys

    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")
    import cv2
    import numpy as np
    import torch

    from scripts import make_doc_examples as M
    from scripts.eval_ai_protection import PURIFY, SDBackend
    from src.mist2 import cloak as C, finder, pipeline, registry as R, watermark as W

    sd = SDBackend("stable-diffusion-v1-5/stable-diffusion-v1-5", "cuda", "a high quality photo", 30, 7.5)
    vae = C.load_vae("stabilityai/sd-vae-ft-mse", "cuda")
    owner, _ = R.generate_owner_keys()

    def square(img, side=512):
        h, w = img.shape[:2]; s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        return cv2.resize(img[y:y + s, x:x + s], (side, side), interpolation=cv2.INTER_AREA)

    files, facts = {}, {}
    for name, img in M.photos().items():
        img = square(img)
        reg_wm, reg_ck = R.Registry(), R.Registry()      # one registry per condition
        wm = pipeline.protect(img, M.DEMO_KEY, owner, reg_wm)
        ck = pipeline.protect(img, M.DEMO_KEY, owner, reg_ck, vae=vae, cloak_eps=4 / 255.0,
                              cloak_steps=cloak_steps)
        inputs = {
            "unprotected": (img, None, None),
            "watermark only": (wm.image, wm.image_id, reg_wm),
            "watermark + cloak": (ck.image, ck.image_id, reg_ck),
            "cloak, then JPEG-75": (PURIFY["jpeg75"](ck.image), ck.image_id, reg_ck),
        }
        facts[name] = {"cloak_psnr_db": round(ck.psnr_total, 1),
                       "cloak_ssim": round(M.ssim(img, ck.image), 3),
                       "watermark_psnr_db": round(wm.psnr_total, 1)}
        top = [M.tile(v, k, w=256) for k, (v, _, _) in inputs.items()]
        rows = [top]
        for s in strengths:
            row = []
            for k, (v, iid, reg) in inputs.items():
                torch.manual_seed(0)
                out = sd.img2img(v, s, seed=1234)
                sim = M.ssim(img, out)
                rec = {"ssim_to_original": round(sim, 3)}
                if iid is not None:
                    d = W.detect(out, M.DEMO_KEY)
                    f = finder.check_image("ai", out, reg, M.DEMO_KEY)
                    rec["watermark_verified"] = bool(d.verified and d.image_id == iid)
                    rec["linked"] = bool(f is not None and f.image_id == iid)
                    rec["route"] = f.route if f is not None and f.image_id == iid else ""
                facts[name][f"{k} @ {s}"] = rec
                tag, col = "", (30, 30, 30)
                if iid is not None:
                    if rec["watermark_verified"]:
                        tag, col = "traced + proven by watermark", (20, 120, 40)
                    elif rec["linked"]:
                        tag, col = "traced by fingerprint, not proven", (180, 110, 0)
                    else:
                        tag, col = "not traced", (170, 30, 30)
                row.append(M.tile(out, f"AI img2img {s}: SSIM {sim:.2f}", tag, col, w=256))
            rows.append(row)
        buf = io.BytesIO()
        M.grid(rows).save(buf, "JPEG", quality=88)
        files[f"ai_{name}.jpg"] = buf.getvalue()
    cache.commit()
    return {"files": files, "facts": facts,
            "gpu": torch.cuda.get_device_name(0)}


@app.local_entrypoint()
def main(strengths: str = "0.3 0.5", cloak_steps: int = 100,
         out: str = "docs/assets/examples"):
    r = render.remote([float(s) for s in strengths.split()], cloak_steps)
    os.makedirs(out, exist_ok=True)
    for name, data in r["files"].items():
        pathlib.Path(out, name).write_bytes(data)
    pathlib.Path(out, "ai_examples.json").write_text(
        json.dumps({"gpu": r["gpu"], "strengths": strengths, **r["facts"]}, indent=2))
    print(json.dumps(r["facts"], indent=2))
