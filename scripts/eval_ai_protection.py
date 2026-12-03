"""
scripts/eval_ai_protection.py - does Mist actually protect against AI, and does
the ownership mark survive AI editing?  Run this on a GPU with real weights.

For every image it builds four *conditions*
    original      the untouched image                         (control)
    wm_only       watermark + registry, no cloak              (control)
    cloak_eps<N>  cloak (eps=N/255) + watermark + registry    (Mist)
runs each through a real Stable Diffusion img2img pass at several strengths,
optionally after a "purification" step an attacker might apply (JPEG, resize,
blur), and measures

  INVISIBILITY   PSNR / SSIM of the published image vs the original
  DISRUPTION     how much worse the AI's output is at reproducing the original
                 when it was fed the cloaked image instead of the clean one
                 (SSIM, and LPIPS if available)
  SURVIVAL       does the watermark still verify on the AI output?
  FINDABILITY    can the finder still link the AI output back to the registry
                 (watermark route or fingerprint+alignment route)?

and prints PASS/FAIL against explicit thresholds (see THRESHOLDS / --help).

Examples
--------
  # real run (GPU, downloads ~4 GB of weights on first use)
  python -m scripts.eval_ai_protection --images data/coco100 --max 40 --out runs/eval1

  # quick smoke test on a GPU
  python -m scripts.eval_ai_protection --images data/coco100 --max 8 --quick --out runs/smoke

  # plumbing test without weights (SIMULATED diffusion + random VAE: NOT evidence)
  python -m scripts.eval_ai_protection --dry-run --out runs/dry

Outputs (in --out): results.csv, summary.json, report.md, grids/*.png
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import finder, fingerprint as FP, pipeline, registry as R  # noqa: E402
from src.mist2 import watermark as W  # noqa: E402

# ───────────────────────────── pass / fail thresholds ───────────────────────
THRESHOLDS = {
    "invisibility_psnr_min": 36.0,       # published vs original, median
    "invisibility_ssim_min": 0.96,
    "disruption_ssim_min": 0.10,         # median drop in SSIM-to-original @ strength 0.5, no purification
    "disruption_lpips_min": 0.10,        # same for LPIPS (only if lpips is installed)
    "purification_keep_min": 0.50,       # fraction of that drop kept after JPEG-75 purification
    "wm_survive_s03_min": 0.90,          # watermark verified after img2img @ 0.3
    "find_s05_min": 0.90,                # finder LINKS AI output @ 0.5 back to registry (fingerprint or watermark)
    "cloak_wm_penalty_max": 0.05,        # cloak must not cost watermark survival (JPEG-75 purified)
}

PURIFY = {
    "none": lambda i: i,
    "jpeg75": lambda i: cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], 1),
    "resize0.5": lambda i: cv2.resize(cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                                      (i.shape[1], i.shape[0]), interpolation=cv2.INTER_CUBIC),
    "blur1.0": lambda i: cv2.GaussianBlur(i, (0, 0), 1.0),
}


# ───────────────────────────── diffusion backends ───────────────────────────
class SDBackend:
    """Real Stable Diffusion img2img (diffusers)."""
    name = "stable-diffusion-img2img"

    def __init__(self, model: str, device: str, prompt: str, steps: int, guidance: float):
        import torch
        import diffusers
        self.torch, self.device = torch, device
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        if "xl" in model.lower():       # SDXL: use --size 1024 --vae stabilityai/sdxl-vae
            self.pipe = diffusers.StableDiffusionXLImg2ImgPipeline.from_pretrained(
                model, torch_dtype=dtype).to(device)
        else:                            # SD 1.x / 2.x
            self.pipe = diffusers.StableDiffusionImg2ImgPipeline.from_pretrained(
                model, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.prompt, self.steps, self.guidance = prompt, steps, guidance

    def img2img(self, img_bgr: np.ndarray, strength: float, seed: int) -> np.ndarray:
        from PIL import Image
        g = self.torch.Generator(self.device).manual_seed(seed)
        out = self.pipe(prompt=self.prompt, image=Image.fromarray(img_bgr[..., ::-1]),
                        strength=strength, guidance_scale=self.guidance,
                        num_inference_steps=self.steps, generator=g).images[0]
        return np.asarray(out)[..., ::-1].copy()


class SimBackend:
    """Blur+noise 'diffusion' simulator.  PLUMBING TEST ONLY - not evidence."""
    name = "SIMULATED (not real diffusion)"

    def img2img(self, img_bgr, strength, seed):
        from src.attacks.diffusion import attack_diffusion_sim
        return attack_diffusion_sim(img_bgr, strength=strength, seed=seed)


def tiny_random_vae(device="cpu"):
    import torch
    from diffusers import AutoencoderKL
    torch.manual_seed(0)
    vae = AutoencoderKL(in_channels=3, out_channels=3,
                        down_block_types=("DownEncoderBlock2D",) * 3,
                        up_block_types=("UpDecoderBlock2D",) * 3,
                        block_out_channels=(32, 64, 64), latent_channels=4,
                        layers_per_block=1, norm_num_groups=8, sample_size=128).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


# ───────────────────────────── metrics ──────────────────────────────────────
def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


class Lpips:
    def __init__(self, device):
        self.fn = None
        try:
            import lpips
            import torch
            self.torch = torch
            self.device = device
            self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        except Exception as e:  # not installed / weights unreachable
            print(f"[info] LPIPS unavailable ({type(e).__name__}); using SSIM only")

    def __call__(self, a_bgr, b_bgr):
        if self.fn is None:
            return float("nan")
        t = lambda x: self.torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(self.device)
        with self.torch.no_grad():
            return float(self.fn(t(a_bgr), t(b_bgr)))


def load_images(path: str | None, max_n: int, size: int) -> list[tuple[str, np.ndarray]]:
    out = []
    if path:
        files = sorted(sum((glob.glob(os.path.join(path, e)) for e in
                            ("*.jpg", "*.jpeg", "*.png", "*.webp")), []))[:max_n]
        for f in files:
            im = cv2.imread(f)
            if im is None:
                continue
            h, w = im.shape[:2]
            s = min(h, w)                                  # centre square crop, then resize
            im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
            out.append((os.path.basename(f), cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)))
    else:
        from scripts.bench_v2 import sample_images
        out = [(f"sample{i}", cv2.resize(im, (size, size))) for i, im in enumerate(sample_images(2, size))][:max_n]
    return out


# ───────────────────────────── core evaluation ──────────────────────────────
def build_conditions(img, embed_key, owner, reg, vae, eps_list, steps, cloak_steps_note=""):
    conds = {"original": (img, None)}
    r = pipeline.protect(img, embed_key, owner, reg, vae=None)
    conds["wm_only"] = (r.image, r)
    for eps in eps_list:
        r = pipeline.protect(img, embed_key, owner, reg, vae=vae, cloak_eps=eps / 255.0, cloak_steps=steps)
        conds[f"cloak_eps{eps:g}"] = (r.image, r)
    return conds


def wm_metrics(out_img, embed_key, reg, image_id):
    d = W.detect(out_img, embed_key)
    f = finder.check_image("ai_output", out_img, reg, embed_key)
    hits = reg.search(out_img, max_dist=256, dihedral=False)
    mine = [dist for rec, dist in hits if rec.image_id == image_id]
    return {
        "wm_verified": int(d.verified and d.image_id == image_id),
        "wm_score": d.score,
        "linked": int(f is not None and f.image_id == image_id),            # finder connects it to us
        "found": int(f is not None and f.image_id == image_id and f.verified),  # ...and the mark proves it
        "found_route": f.route if f is not None and f.image_id == image_id else "",
        "fp_hamming": min(mine) if mine else -1,
    }


def run(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(args.out, "grids"), exist_ok=True)

    if args.dry_run:
        backend, vae, size = SimBackend(), tiny_random_vae(device), 128
        print("!! DRY RUN: simulated diffusion + random VAE. Numbers are NOT evidence.\n")
    else:
        if device == "cpu":
            print("[warn] no GPU found; this will be very slow")
        from src.mist2 import cloak
        vae = cloak.load_vae(args.vae, device)
        backend = SDBackend(args.model, device, args.prompt, args.sd_steps, args.guidance)
        size = args.size
    lp = Lpips(device)

    strengths = [0.5] if args.quick else args.strengths
    purifs = ["none"] if args.quick else args.purify
    images = load_images(args.images, args.max, size)
    if not images:
        sys.exit("no images found")
    print(f"{len(images)} images @ {size}px | backend: {backend.name} | strengths {strengths} | purify {purifs}")

    embed_key = os.urandom(32)
    owner, _ = R.generate_owner_keys()
    reg = R.Registry()
    rows, t0 = [], time.time()

    for n, (name, img) in enumerate(images):
        conds = build_conditions(img, embed_key, owner, reg, vae, args.eps, args.cloak_steps)
        grid_cols = {}
        for cname, (cimg, res) in conds.items():
            inv_psnr = W.psnr(img, cimg)
            inv_ssim = ssim(img, cimg)
            iid = res.image_id if res is not None else None
            for pname in purifs:
                pimg = PURIFY[pname](cimg)
                for s in strengths:
                    out = backend.img2img(pimg, s, seed=1234 + n)
                    row = {"image": name, "condition": cname, "purify": pname, "strength": s,
                           "inv_psnr": inv_psnr, "inv_ssim": inv_ssim,
                           "ssim_to_orig": ssim(img, out), "lpips_to_orig": lp(img, out)}
                    if iid is not None:
                        row.update(wm_metrics(out, embed_key, reg, iid))
                    rows.append(row)
                    if pname == "none" and s == strengths[len(strengths) // 2] and n < args.grids:
                        grid_cols[cname] = (cimg, out)
        if grid_cols:
            cols = []
            for cname, (cimg, out) in grid_cols.items():
                cols.append(np.vstack([cv2.putText(cimg.copy(), f"{cname} (in)", (6, 18),
                                                   cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1),
                                       cv2.putText(out.copy(), f"{cname} -> AI", (6, 18),
                                                   cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)]))
            cv2.imwrite(os.path.join(args.out, "grids", f"{n:03d}_{os.path.splitext(name)[0]}.png"),
                        np.hstack(cols))
        el = time.time() - t0
        print(f"  [{n + 1}/{len(images)}] {name}  ({el / (n + 1):.1f}s/img, eta {el / (n + 1) * (len(images) - n - 1) / 60:.1f} min)")

    return rows, backend, lp.fn is not None


# ───────────────────────────── aggregation & verdict ────────────────────────
def med(xs):
    xs = [x for x in xs if x == x]
    return float(np.median(xs)) if xs else float("nan")


def summarise(rows, strengths, cloak_conds):
    by = defaultdict(list)
    for r in rows:
        by[(r["condition"], r["purify"], r["strength"])].append(r)

    def paired_drop(cond, pur, s, key):
        a = {r["image"]: r[key] for r in by[("original", pur, s)]}
        b = {r["image"]: r[key] for r in by[(cond, pur, s)]}
        d = [a[k] - b[k] if key == "ssim_to_orig" else b[k] - a[k] for k in a if k in b]
        return med(d)

    S = {"cells": [], "verdict": {}}
    for (cond, pur, s), rs in sorted(by.items()):
        cell = {"condition": cond, "purify": pur, "strength": s, "n": len(rs),
                "ssim_to_orig": med([r["ssim_to_orig"] for r in rs]),
                "lpips_to_orig": med([r["lpips_to_orig"] for r in rs])}
        if cond != "original":
            cell["disruption_ssim"] = paired_drop(cond, pur, s, "ssim_to_orig")
            cell["disruption_lpips"] = paired_drop(cond, pur, s, "lpips_to_orig")
        if "wm_verified" in rs[0]:
            cell["wm_verified"] = float(np.mean([r["wm_verified"] for r in rs]))
            cell["found"] = float(np.mean([r["found"] for r in rs]))
            cell["linked"] = float(np.mean([r["linked"] for r in rs]))
        S["cells"].append(cell)

    T = THRESHOLDS
    mid = 0.5 if 0.5 in strengths else strengths[len(strengths) // 2]
    low = 0.3 if 0.3 in strengths else strengths[0]

    def cell(c, p, s):
        return next((x for x in S["cells"] if (x["condition"], x["purify"], x["strength"]) == (c, p, s)), None)

    for c in cloak_conds:
        v = {}
        inv = [r for r in rows if r["condition"] == c]
        v["invisibility"] = (med([r["inv_psnr"] for r in inv]) >= T["invisibility_psnr_min"] and
                             med([r["inv_ssim"] for r in inv]) >= T["invisibility_ssim_min"],
                             f"median PSNR {med([r['inv_psnr'] for r in inv]):.1f} dB, SSIM {med([r['inv_ssim'] for r in inv]):.3f}")
        k = cell(c, "none", mid)
        if k:
            dl = k.get("disruption_lpips", float("nan"))
            ok = k["disruption_ssim"] >= T["disruption_ssim_min"] and (dl != dl or dl >= T["disruption_lpips_min"])
            lp_txt = "n/a" if dl != dl else f"{dl:+.3f}"
            v["disruption"] = (ok, f"SSIM drop {k['disruption_ssim']:+.3f}, LPIPS rise {lp_txt} @ strength {mid}")
        kp = cell(c, "jpeg75", mid)
        if k and kp:
            keep = kp["disruption_ssim"] / k["disruption_ssim"] if k["disruption_ssim"] > 1e-6 else float("nan")
            v["survives_purification"] = (keep == keep and keep >= T["purification_keep_min"],
                                          f"keeps {keep:.0%} of the SSIM drop after JPEG-75")
        k3 = cell(c, "none", low)
        if k3 and "wm_verified" in k3:
            v["watermark_survives_AI_edit"] = (k3["wm_verified"] >= T["wm_survive_s03_min"],
                                               f"{k3['wm_verified']:.0%} verified @ strength {low}")
        km = cell(c, "none", mid)
        if km and "linked" in km:
            v["findable_after_AI_edit"] = (km["linked"] >= T["find_s05_min"],
                                           f"{km['linked']:.0%} linked to registry @ strength {mid} "
                                           f"(of which proven by watermark: {km['found']:.0%})")
        cw, ww = cell(c, "jpeg75", mid), cell("wm_only", "jpeg75", mid)
        if cw and ww and "wm_verified" in cw and "wm_verified" in ww:
            pen = ww["wm_verified"] - cw["wm_verified"]
            if ww["wm_verified"] < 0.2:      # nothing to lose -> comparison is vacuous
                v["cloak_does_not_hurt_watermark"] = (
                    False, f"INCONCLUSIVE: baseline watermark survival only {ww['wm_verified']:.0%} "
                           f"under JPEG-75 + img2img @ {mid}")
            else:
                v["cloak_does_not_hurt_watermark"] = (
                    pen <= T["cloak_wm_penalty_max"],
                    f"watermark survival {cw['wm_verified']:.0%} vs {ww['wm_verified']:.0%} without cloak")
        S["verdict"][c] = {k: {"pass": bool(ok), "detail": d} for k, (ok, d) in v.items()}
    return S


def write_report(args, S, backend, has_lpips, n_images):
    L = ["# Mist AI-protection evaluation", "",
         f"- backend: **{backend.name}**" + (" ← NOT EVIDENCE" if "SIMULATED" in backend.name else ""),
         f"- images: {n_images} | model: `{args.model}` | VAE: `{args.vae}` | eps: {args.eps} | LPIPS: {has_lpips}",
         f"- generated: {time.strftime('%Y-%m-%d %H:%M')}", "", "## Verdict", ""]
    for c, vs in S["verdict"].items():
        L += [f"### {c}", "", "| criterion | result | detail |", "|---|---|---|"]
        for k, x in vs.items():
            L.append(f"| {k} | {'PASS' if x['pass'] else '**FAIL**'} | {x['detail']} |")
        L.append("")
    L += ["## All cells (medians; wm/found are rates)", "",
          "| condition | purify | strength | SSIM→orig | LPIPS→orig | disruption SSIM | wm verified | linked | proven |",
          "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "" if x is None or x != x else f"{x:.3f}"
    for x in S["cells"]:
        L.append(f"| {x['condition']} | {x['purify']} | {x['strength']} | {f(x['ssim_to_orig'])} | "
                 f"{f(x['lpips_to_orig'])} | {f(x.get('disruption_ssim'))} | {f(x.get('wm_verified'))} | "
                 f"{f(x.get('linked'))} | {f(x.get('found'))} |")
    L += ["", "Side-by-side grids (input | AI output per condition) are in `grids/`. Look at them: "
          "metrics can miss what a human sees.", ""]
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", help="folder of photos (centre-cropped to --size); default: bundled samples")
    ap.add_argument("--max", type=int, default=30)
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--model", default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--prompt", default="a high quality photo")
    ap.add_argument("--sd-steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--eps", type=float, nargs="+", default=[4.0, 6.0], help="cloak budgets in /255 units")
    ap.add_argument("--cloak-steps", type=int, default=100)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--purify", nargs="+", default=["none", "jpeg75", "resize0.5", "blur1.0"], choices=list(PURIFY))
    ap.add_argument("--quick", action="store_true", help="strength 0.5, no purification")
    ap.add_argument("--grids", type=int, default=6, help="save side-by-side grids for the first N images")
    ap.add_argument("--device")
    ap.add_argument("--dry-run", action="store_true", help="simulated diffusion + random VAE (plumbing test)")
    for k, v in THRESHOLDS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    args = ap.parse_args()
    for k in THRESHOLDS:
        THRESHOLDS[k] = getattr(args, k)
    if args.dry_run:
        args.cloak_steps = min(args.cloak_steps, 10)

    rows, backend, has_lpips = run(args)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    strengths = sorted({r["strength"] for r in rows})
    cloak_conds = sorted({r["condition"] for r in rows if r["condition"].startswith("cloak")})
    S = summarise(rows, strengths, cloak_conds)
    json.dump({"thresholds": THRESHOLDS, **S}, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    write_report(args, S, backend, has_lpips, len({r["image"] for r in rows}))
    print("\n" + open(os.path.join(args.out, "report.md")).read())


if __name__ == "__main__":
    main()
