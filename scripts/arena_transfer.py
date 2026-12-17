"""ARENA GPU suite: does Mist's cloak transfer to AI models it was not built against?

The cloak is optimised against one VAE encoder (stabilityai/sd-vae-ft-mse). The
face-recreation test (docs/results/2026-12-10-face-recreation.md, branch
eval/face-recreation) measured it only on Stable Diffusion 1.5, whose VAE is a
close relative. This suite asks the same question on three img2img models:

  stable-diffusion-v1-5   SD 1.5 VAE + UNet          (near white-box: repeat of the earlier test)
  sd-turbo                SD 2.1 distilled, 1-4 steps (same VAE family, different UNet)
  sdxl-turbo              SDXL distilled, 1-4 steps   (different VAE and UNet: held out)

Per person: one LFW photo is protected (cloak eps 4/255, 100 steps, then watermark),
and each condition (unprotected, unprotected+JPEG-75, Mist, Mist+JPEG-75) is edited
at img2img strength 0.5 with the same seed. ArcFace scores each output against a
different, untouched photo of that person. "Same person" uses a threshold set at a
1% false-match rate on clean impostor pairs from this run. Paired differences vs the
unprotected photo come with 95% bootstrap intervals over people.

A wall-clock budget stops the run between models, so it can never run past the
Modal timeout without writing what it has; models run held-out first.
Photos and generated images never leave the container; only numbers come back.
"""
from __future__ import annotations

import gc
import time

import numpy as np

MODELS = {
    "sdxl-turbo": {"repo": "stabilityai/sdxl-turbo", "xl": True, "steps": 4, "cfg": 0.0, "turbo": True,
                   "role": "held out: different VAE and UNet"},
    "sd-turbo": {"repo": "stabilityai/sd-turbo", "xl": False, "steps": 4, "cfg": 0.0, "turbo": True,
                 "role": "partly held out: SD-family VAE, different UNet"},
    "sd15": {"repo": "stable-diffusion-v1-5/stable-diffusion-v1-5", "xl": False, "steps": 30, "cfg": 7.5,
             "role": "near white-box (repeat of the earlier face test)"},
}
PROMPT = "a portrait photo of a person"
STRENGTH = 0.5          # default; run() takes a list


def n_steps(spec: dict, strength: float) -> int:
    """Turbo models: always 2 denoising steps (diffusers runs int(steps * strength))."""
    import math
    if spec.get("turbo"):
        return max(spec["steps"], math.ceil(2 / strength - 1e-9))
    return spec["steps"]


def _torch():
    try:
        import torch
        return torch
    except ImportError:          # CPU plumbing tests run without torch
        return None


def _free():
    gc.collect()
    t = _torch()
    if t is not None and t.cuda.is_available():
        t.cuda.empty_cache()


class Img2Img:
    def __init__(self, spec: dict, device: str = "cuda"):
        import diffusers
        import torch
        self.torch, self.device, self.spec = torch, device, spec
        cls = diffusers.AutoPipelineForImage2Image
        kw = {"torch_dtype": torch.float16}
        if not spec["xl"]:
            kw.update(safety_checker=None, requires_safety_checker=False)
        try:
            self.pipe = cls.from_pretrained(spec["repo"], variant="fp16", **kw)
        except Exception:  # noqa: BLE001  (no fp16 files in the repo)
            self.pipe = cls.from_pretrained(spec["repo"], **kw)
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, img_bgr, seed: int, strength: float = STRENGTH):
        from PIL import Image
        g = self.torch.Generator(self.device).manual_seed(seed)
        out = self.pipe(prompt=PROMPT, image=Image.fromarray(img_bgr[..., ::-1].copy()),
                        strength=strength, guidance_scale=self.spec["cfg"],
                        num_inference_steps=n_steps(self.spec, strength), generator=g).images[0]
        return np.asarray(out)[..., ::-1].copy()

    def close(self):
        del self.pipe
        _free()


def run(people, n_ids: int = 60, models=("sdxl-turbo", "sd-turbo", "sd15"), cloak_steps: int = 100,
        budget_min: float = 60.0, insightface_root: str = "/cache/insightface", seed: int = 0,
        strengths=(STRENGTH,), cloak_cache: str | None = None, cloak_eps=(4,)) -> dict:
    """strengths: one list for all models, or {model: [strengths]}.
    cloak_cache: folder where protected photos are kept between runs (private volume),
    so repeat runs skip the 45 s/photo cloak.
    cloak_eps: cloak strengths in 1/255 units; each adds a Mist and a Mist+JPEG input.
               "8j" means 8/255 trained through a differentiable JPEG (eot="jpeg")."""
    from scripts import eval_face_recreation as E
    t0 = time.time()
    timing = {}
    ids = E.pick_identities(people, n_ids, 2, seed)
    fid = E.FaceID(insightface_root)
    src = {p: E.face_crop(people[p][0]) for p in ids}
    ref = {p: E.face_crop(people[p][1]) for p in ids}
    e_src = {p: fid(src[p]) for p in ids}
    e_ref = {p: fid(ref[p]) for p in ids}
    genuine = [E.cos(e_src[p], e_ref[p]) for p in ids]
    impostor = [E.cos(e_src[p], e_ref[q]) for p in ids for q in ids if p != q]
    impostor += [E.cos(e_ref[p], e_ref[q]) for p in ids for q in ids if p < q]
    impostor += [E.cos(e_src[p], e_src[q]) for p in ids for q in ids if p < q]

    t = time.time()
    eps_list = [norm_variant(e) for e in cloak_eps]
    register_conditions(eps_list)
    prots = {}
    conds, inputs, cached = {}, [], 0
    for n, p in enumerate(ids):
        conds[p] = {"clean": src[p], "clean_jpeg75": E.jpeg(src[p])}
        psnrs = {}
        for var in eps_list:
            eps, eot = parse_variant(var)
            mist = psnr = None
            cpath = None
            if cloak_cache:
                import hashlib
                import os

                import cv2
                h = hashlib.sha256(src[p].tobytes() + (f"|steps={cloak_steps}|eps={eps}/255|v1"
                                                     + ("" if eot == "mixed" else f"|eot={eot}")).encode()).hexdigest()[:24]
                cpath = os.path.join(cloak_cache, h + ".png")
                if os.path.exists(cpath):
                    mist = cv2.imread(cpath)
                    psnr = float(open(cpath + ".psnr").read())
                    cached += 1
            if mist is None:
                if var not in prots:
                    prots[var] = (E.Protector(cloak_steps, eps=eps / 255.0) if eot == "mixed"
                                  else E.Protector(cloak_steps, eps=eps / 255.0, eot=eot))
                mist, psnr = prots[var](src[p])
                if cpath:
                    os.makedirs(cloak_cache, exist_ok=True)
                    cv2.imwrite(cpath, mist)
                    open(cpath + ".psnr", "w").write(repr(psnr))
            c = cond_name(var)
            conds[p][c], conds[p][c + "_jpeg75"] = mist, E.jpeg(mist)
            psnrs[c] = psnrs[c + "_jpeg75"] = psnr
        for c, img in conds[p].items():
            e = fid(img)
            inputs.append({"id": p, "condition": c, "psnr": psnrs.get(c, float("nan")),
                           "ssim_in": E.ssim(src[p], img), "in_detected": int(e is not None),
                           "in_sim_ref": E.cos(e, e_ref[p])})
        if n % 10 == 9:
            print(f"  protected {n + 1}/{len(ids)} ({(time.time() - t) / (n + 1):.1f} s each)", flush=True)
    del prots
    _free()
    timing["protect"] = time.time() - t
    timing["cloaks_from_cache"] = cached

    out, errors = {}, {}
    skipped = []
    for m in models:
        if (time.time() - t0) / 60 > budget_min:
            skipped.append(m)
            continue
        t = time.time()
        try:
            gen = Img2Img(MODELS[m])
            timing[f"load_{m}"] = time.time() - t
            t = time.time()
            rows = []
            m_str = list(strengths[m] if isinstance(strengths, dict) else strengths)
            for n, p in enumerate(ids):
                for c, img in conds[p].items():
                    for st in m_str:
                        o = gen(img, seed=1000 + n, strength=st)   # same seed for every condition
                        e = fid(o)
                        rows.append({"id": p, "condition": c, "strength": st, "detected": int(e is not None),
                                     "sim_ref": E.cos(e, e_ref[p]), "sim_src": E.cos(e, e_src[p]),
                                     "ssim_src": E.ssim(src[p], o)})
            gen.close()
        except Exception as ex:  # noqa: BLE001  (one model failing must not lose the others)
            errors[m] = f"{type(ex).__name__}: {ex}"[:300]
            print(f"  {m} failed: {errors[m]}", flush=True)
            _free()
            continue
        timing[m] = time.time() - t
        print(f"  {m}: {len(rows)} edits in {timing[m] / 60:.1f} min", flush=True)
        out[m] = {"rows": rows, "inputs": inputs, "genuine": genuine, "impostor": impostor,
                  "ids": ids, "strengths": m_str}
    return {"per_model": out, "ids": ids, "inputs": inputs, "timing": timing, "skipped": skipped, "errors": errors,
            "seconds": time.time() - t0, "n_ids": len(ids), "cloak_steps": cloak_steps, "cloak_eps": eps_list,
            "gpu": (_torch().cuda.get_device_name(0) if _torch() is not None and _torch().cuda.is_available()
                    else "cpu")}


def parse_variant(v) -> tuple[int, str]:
    """Cloak variant: 8 -> (8, "mixed"); "8j" -> (8, "jpeg"), the JPEG-trained cloak."""
    s = str(v).strip().lower()
    if s.endswith("j"):
        return int(s[:-1]), "jpeg"
    return int(s), "mixed"


def norm_variant(v):
    """Plain strengths stay ints (as in earlier results); JPEG-trained ones are "8j"."""
    eps, eot = parse_variant(v)
    return eps if eot == "mixed" else f"{eps}j"


def variant_label(v) -> str:
    eps, eot = parse_variant(v)
    return f"{eps}/255" + (" JPEG-trained" if eot == "jpeg" else "")


def cond_name(v) -> str:
    """eps 4/255 keeps the old name "mist", so earlier results stay comparable."""
    eps, eot = parse_variant(v)
    if eot == "jpeg":
        return f"mist_e{eps}j"
    return "mist" if eps == 4 else f"mist_e{eps}"


def register_conditions(eps_list) -> None:
    """Teach the shared summary/report code about extra cloak strengths."""
    from scripts import eval_face_recreation as E
    for v in eps_list:
        c = cond_name(v)
        if c not in E.COND_ORDER:
            E.COND_ORDER += [c, c + "_jpeg75"]
            E.COND_LABEL[c] = f"Mist, cloak {variant_label(v)}"
            E.COND_LABEL[c + "_jpeg75"] = f"Mist, cloak {variant_label(v)}, then JPEG-75"


def summarise(res: dict) -> dict:
    from scripts import eval_face_recreation as E
    register_conditions(res.get("cloak_eps", [4]))
    S = {"models": {}}
    for m, r in res["per_model"].items():
        s = E.summarise(r, None)
        S["models"][m] = {"cells": s["img2img"], "calibration": s["calibration"]}
        S["inputs"] = s["inputs"]
        S["calibration"] = s["calibration"]
    return S


def report_md(S: dict, res: dict, meta: dict) -> str:
    from scripts import eval_face_recreation as E
    L = ["# ARENA: does the cloak transfer to other AI models? (face test)", "",
         f"> {meta.get('note', '')}", "",
         "**Status: experimental.** One run, one prompt, one face recogniser, LFW photos upscaled to 512 px.", ""]
    cal = S.get("calibration")
    if cal:
        L += [f"Same person = ArcFace cosine ≥ **{cal['threshold']:.3f}** (1% false-match rate on "
              f"{cal['n_impostor']} clean impostor pairs). Clean genuine pairs pass: "
              f"{100 * cal['clean_true_match_rate']:.0f}% of {cal['n_genuine']}.", ""]
    L += [f"- people: {res['n_ids']} (LFW, seed 0; the first 30 of the earlier face test are among them)",
          f"- Mist: cloak eps {' and '.join(variant_label(e) for e in res.get('cloak_eps', [4]))}, {res['cloak_steps']} steps, "
          f"optimised on `stabilityai/sd-vae-ft-mse`, then watermark",
          f"- edit: img2img, prompt \"{PROMPT}\", same seed for every condition; turbo models always "
          f"take 2 denoising steps, SD 1.5 takes 30 steps x strength (CFG 7.5)",
          f"- GPU: {meta.get('gpu')} | {meta.get('date')} | {meta.get('cost')}", ""]
    if res.get("errors"):
        L += ["**Failed:** " + "; ".join(f"{k}: {v}" for k, v in res["errors"].items()), ""]
    if res.get("skipped"):
        L += [f"**Not run (time budget reached):** {', '.join(res['skipped'])}.", ""]
    L += ["Δ = paired difference against the unprotected photo, 95% bootstrap interval over people. "
          "Negative Δ means the cloak made the person less recognisable.", "",
          "| model | role | strength | input | face found | same person | Δ same person [95% CI] | Δ cosine [95% CI] |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        if m not in S["models"]:
            continue
        for c in S["models"][m]["cells"]:
            d = "-" if c["condition"] == "clean" else \
                f"{100 * c['d_match']:+.0f} pts [{100 * c['d_match_ci'][0]:+.0f}, {100 * c['d_match_ci'][1]:+.0f}]"
            dc = "-" if c["condition"] == "clean" else \
                f"{c['d_sim_ref']:+.3f} [{c['d_sim_ref_ci'][0]:+.3f}, {c['d_sim_ref_ci'][1]:+.3f}]"
            L.append(f"| {m} | {MODELS[m]['role']} | {c['strength']} | {E.COND_LABEL[c['condition']]} | "
                     f"{100 * c['detected']:.0f}% | {100 * c['match']:.0f}% ({round(c['match'] * c['n'])}/{c['n']}) | {d} | {dc} |")
    inp = S.get("inputs", {})
    if inp:
        L += ["", "Published photo before any AI: "
              + "; ".join(f"{E.COND_LABEL[c]} same person {100 * v['match']:.0f}%"
                          + (f", PSNR {v['psnr']:.1f} dB" if v.get('psnr') else "")
                          for c, v in inp.items()) + "."]
    L += ["", "Timing (s): " + ", ".join(f"{k} {v:.0f}" for k, v in res["timing"].items()), "",
          "Model licences: SD 1.5 CreativeML OpenRAIL-M; SD-Turbo and SDXL-Turbo Stability AI "
          "community licence (research use). LFW: public research set; InsightFace buffalo_l: "
          "non-commercial research. No photos or generated images are kept."]
    return "\n".join(L) + "\n"
