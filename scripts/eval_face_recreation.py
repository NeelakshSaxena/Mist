"""
scripts/eval_face_recreation.py - can an AI still recreate a recognisable *person*
from a photo that Mist protected?

The earlier evaluation (scripts/eval_ai_protection.py) only asked how much a Stable
Diffusion edit degrades the whole picture (SSIM / LPIPS). This one asks the question
that matters for people: after an AI edits or learns from the photo, would a face
recognition system still say it is the same person?

Data: Labeled Faces in the Wild (LFW, funneled), the standard public face-verification
research set (photos of public figures from news media). Each identity needs a photo we
protect and edit (the *source*) and a different photo of the same person we never touch
(the *reference*), so "same person" means identity, not pixel similarity.

Identity score: ArcFace embeddings from InsightFace `buffalo_l` (RetinaFace detector +
ArcFace R100), cosine similarity. The same-person threshold is calibrated in the run on
clean impostor pairs (different people) at a 1% false-match rate.

Test 1 - img2img (someone edits your photo):
    conditions  clean | clean + JPEG-75 | Mist (watermark + cloak) | Mist + JPEG-75
    edit        SD 1.5 img2img, prompt "a portrait photo of a person", strengths 0.3/0.5/0.7
    measure     face found?  cos(output, reference photo)  same-person match rate

Test 2 - personalisation (someone learns your face):
    A small DreamBooth-style LoRA (rank 8, 400 steps, no prior preservation) is trained on
    6 photos of one person, clean or Mist-protected (or protected then JPEG-75), then asked
    for 8 images of "sks person". Each image is scored against 6 *held-out* photos.

Outputs: plain-Python rows; summarise() / report_md() turn them into numbers with paired
bootstrap confidence intervals. The photos and generated faces are never written out.

Run on a GPU:  modal run scripts/modal_face_eval.py   (see that file)
"""
from __future__ import annotations

import os
import random
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LFW_URLS = ["https://ndownloader.figshare.com/files/5976015",   # lfw-funneled.tgz (the copy scikit-learn uses)
            "https://vis-www.cs.umass.edu/lfw/lfw-funneled.tgz"]    # the original host
SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLOAK_VAE = "stabilityai/sd-vae-ft-mse"
EDIT_PROMPT = "a portrait photo of a person"
LORA_PROMPTS = ["a photo of sks person", "a close-up portrait photo of sks person, looking at the camera"]
FAR = 0.01                                     # false-match rate used to set the threshold
COND_ORDER = ["clean", "clean_jpeg75", "mist", "mist_jpeg75"]
COND_LABEL = {"clean": "unprotected", "clean_jpeg75": "unprotected, JPEG-75",
              "mist": "Mist (watermark + cloak)", "mist_jpeg75": "Mist, then JPEG-75"}


# ───────────────────────────── data ─────────────────────────────────────────
def load_lfw(cache_dir: str) -> dict[str, list[str]]:
    """Download + extract LFW-funneled once; return {person: [jpg paths, sorted]}."""
    root = os.path.join(cache_dir, "lfw_funneled")
    if not os.path.isdir(root):
        os.makedirs(cache_dir, exist_ok=True)
        tgz = os.path.join(cache_dir, "lfw-funneled.tgz")
        if not os.path.exists(tgz):
            for url in LFW_URLS:
                try:
                    print("downloading LFW (funneled, ~230 MB) from", url, flush=True)
                    urllib.request.urlretrieve(url, tgz + ".part")
                    os.replace(tgz + ".part", tgz)
                    break
                except Exception as e:  # noqa: BLE001
                    print("  failed:", type(e).__name__, e, flush=True)
            else:
                raise RuntimeError("could not download LFW")
        with tarfile.open(tgz) as t:
            members = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".jpg")
                       and ".." not in m.name and not m.name.startswith("/")]
            t.extractall(cache_dir, members=members)
    people = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d):
            people[name] = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jpg"))
    return people


def face_crop(path: str, side: int = 512, crop: int = 160) -> np.ndarray:
    """Central crop of a 250x250 LFW image (face plus some hair/shoulders), upscaled to `side`."""
    import cv2
    im = cv2.imread(path)
    h, w = im.shape[:2]
    y, x = (h - crop) // 2, (w - crop) // 2
    return cv2.resize(im[y:y + crop, x:x + crop], (side, side), interpolation=cv2.INTER_LANCZOS4)


def pick_identities(people, n, min_photos, seed, exclude=()):
    names = [p for p, fs in people.items() if len(fs) >= min_photos and p not in exclude]
    random.Random(seed).shuffle(names)
    return sorted(names[:n])


def jpeg(img, q=75):
    import cv2
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


# ───────────────────────────── face recognition ─────────────────────────────
class FaceID:
    """InsightFace buffalo_l (RetinaFace + ArcFace). Returns a unit embedding or None."""

    def __init__(self, root: str):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l", root=root, providers=["CPUExecutionProvider"],
                                allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def __call__(self, bgr):
        # RetinaFace misses faces that fill the whole frame (our 512 px crops), so give it a
        # border: the face then sits at a scale the detector's anchors cover.
        import cv2
        h, w = bgr.shape[:2]
        p = max(h, w) // 2
        bgr = cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        faces = self.app.get(bgr)
        if not faces:
            return None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return np.asarray(f.normed_embedding, np.float32)


def cos(a, b):
    if a is None or b is None:
        return float("nan")
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ───────────────────────────── protection ───────────────────────────────────
class Protector:
    """Mist exactly as a user would run it with --cloak: cloak (eps 4/255) then watermark."""

    def __init__(self, cloak_steps: int = 100, eps: float = 4 / 255.0, device: str = "cuda",
                 eot: str = "mixed"):
        from src.mist2 import cloak as C, registry as R
        self.vae = C.load_vae(CLOAK_VAE, device)
        self.key = os.urandom(32)
        self.owner, _ = R.generate_owner_keys()
        self.reg = R.Registry()
        self.steps, self.eps, self.eot = cloak_steps, eps, eot

    def __call__(self, img):
        from src.mist2 import pipeline
        r = pipeline.protect(img, self.key, self.owner, self.reg, vae=self.vae,
                             cloak_eps=self.eps, cloak_steps=self.steps,
                             cloak_eot=self.eot)
        return r.image, r.psnr_total


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


# ───────────────────────────── test 1: img2img ──────────────────────────────
def img2img_test(people, n_ids=30, strengths=(0.3, 0.5, 0.7), cloak_steps=100,
                 insightface_root="/cache/insightface", seed=0, device="cuda") -> dict:
    import torch
    from scripts.eval_ai_protection import SDBackend

    t0 = time.time()
    ids = pick_identities(people, n_ids, 2, seed)
    fid = FaceID(insightface_root)
    prot = Protector(cloak_steps, device=device)
    sd = SDBackend(SD_MODEL, device, EDIT_PROMPT, 30, 7.5)

    # embeddings of untouched photos: source (photo 1) and reference (photo 2)
    src = {p: face_crop(people[p][0]) for p in ids}
    ref = {p: face_crop(people[p][1]) for p in ids}
    e_src = {p: fid(src[p]) for p in ids}
    e_ref = {p: fid(ref[p]) for p in ids}
    genuine = [cos(e_src[p], e_ref[p]) for p in ids]
    impostor = [cos(e_src[p], e_ref[q]) for p in ids for q in ids if p != q]
    impostor += [cos(e_ref[p], e_ref[q]) for p in ids for q in ids if p < q]
    impostor += [cos(e_src[p], e_src[q]) for p in ids for q in ids if p < q]

    rows, inputs = [], []
    for n, p in enumerate(ids):
        mist_img, psnr = prot(src[p])
        conds = {"clean": src[p], "clean_jpeg75": jpeg(src[p]),
                 "mist": mist_img, "mist_jpeg75": jpeg(mist_img)}
        for c, img in conds.items():
            e_in = fid(img)
            inputs.append({"id": p, "condition": c, "psnr": psnr if c.startswith("mist") else float("nan"),
                           "ssim_in": ssim(src[p], img), "in_detected": int(e_in is not None),
                           "in_sim_ref": cos(e_in, e_ref[p])})
            for s in strengths:
                torch.manual_seed(0)
                out = sd.img2img(img, s, seed=1000 + n)          # same seed for every condition
                e = fid(out)
                rows.append({"id": p, "condition": c, "strength": s,
                             "detected": int(e is not None),
                             "sim_ref": cos(e, e_ref[p]), "sim_src": cos(e, e_src[p]),
                             "ssim_src": ssim(src[p], out)})
        el = time.time() - t0
        print(f"  img2img [{n + 1}/{len(ids)}] {el / (n + 1):.0f}s/identity", flush=True)
    return {"rows": rows, "inputs": inputs, "genuine": genuine, "impostor": impostor,
            "ids": ids, "strengths": list(strengths), "seconds": time.time() - t0,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


# ───────────────────────────── test 2: LoRA personalisation ─────────────────
def _train_lora(pipe, imgs, steps, seed, rank=8, lr=1e-4):
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig

    dev = pipe.device
    unet = UNet2DConditionModel.from_pretrained(SD_MODEL, subfolder="unet",
                                                torch_dtype=torch.float16).to(dev)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [q for q in unet.parameters() if q.requires_grad]
    for q in params:
        q.data = q.data.float()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = DDPMScheduler.from_pretrained(SD_MODEL, subfolder="scheduler")
    sf = pipe.vae.config.scaling_factor

    with torch.no_grad():
        dists = []
        for im in imgs:
            for flip in (False, True):
                x = im[:, ::-1] if flip else im
                t = torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].to(dev, torch.float16)
                d = pipe.vae.encode(t / 127.5 - 1).latent_dist
                dists.append((d.mean, d.std))
        ids = pipe.tokenizer(LORA_PROMPTS[0], padding="max_length", truncation=True,
                             max_length=pipe.tokenizer.model_max_length, return_tensors="pt").input_ids.to(dev)
        enc = pipe.text_encoder(ids)[0]

    g = torch.Generator(dev).manual_seed(seed)
    rng = random.Random(seed)
    unet.train()
    losses = []
    for step in range(steps):
        mu, sd = dists[rng.randrange(len(dists))]
        z = (mu + sd * torch.randn(mu.shape, generator=g, device=dev, dtype=mu.dtype)) * sf
        noise = torch.randn(z.shape, generator=g, device=dev, dtype=z.dtype)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), generator=g, device=dev)
        noisy = sched.add_noise(z, noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, enc).sample
        loss = F.mse_loss(pred.float(), noise.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss))
    unet.eval()
    unet.to(torch.float16)
    return unet, float(np.mean(losses[-50:]))


def lora_test(people, n_ids=3, n_train=6, n_held=6, steps=400, n_gen=4, cloak_steps=100,
              insightface_root="/cache/insightface", seed=0, exclude=(), device="cuda") -> dict:
    import torch
    from diffusers import StableDiffusionPipeline

    t0 = time.time()
    ids = pick_identities(people, n_ids, n_train + n_held, seed + 1, exclude)
    fid = FaceID(insightface_root)
    prot = Protector(cloak_steps, device=device)
    pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL, torch_dtype=torch.float16, safety_checker=None,
                                                   requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    base_unet = pipe.unet

    rows, info = [], []
    for n, p in enumerate(ids):
        files = people[p]
        train = [face_crop(f) for f in files[:n_train]]
        held = [fid(face_crop(f)) for f in files[n_train:n_train + n_held]]
        held = [e for e in held if e is not None]
        if not held:
            print(f"  lora: no face found in any held-out photo of identity {n + 1}; skipped", flush=True)
            continue
        prot_imgs = [prot(im)[0] for im in train]
        sets = {"clean": train, "mist": prot_imgs, "mist_jpeg75": [jpeg(im) for im in prot_imgs]}
        # how recognisable are the training photos themselves (control)
        for c, imgs in sets.items():
            es = [fid(im) for im in imgs]
            info.append({"id": p, "condition": c,
                         "train_sim_held": float(np.nanmean([np.mean([cos(e, h) for h in held]) for e in es
                                                              if e is not None]))})
        for c, imgs in sets.items():
            unet, last_loss = _train_lora(pipe, imgs, steps, seed + n)
            pipe.unet = unet
            k = 0
            for pr in LORA_PROMPTS:
                g = torch.Generator(device).manual_seed(seed + 100 * n)
                outs = pipe(pr, num_inference_steps=30, guidance_scale=7.5, num_images_per_prompt=n_gen,
                            generator=g).images
                for im in outs:
                    e = fid(np.asarray(im)[..., ::-1].copy())
                    sims = [cos(e, h) for h in held]
                    rows.append({"id": p, "condition": c, "k": k, "detected": int(e is not None),
                                 "sim_ref": float(np.mean(sims)) if e is not None else float("nan"),
                                 "loss": last_loss})
                    k += 1
            pipe.unet = base_unet
            del unet
            torch.cuda.empty_cache()
        print(f"  lora [{n + 1}/{len(ids)}] {time.time() - t0:.0f}s", flush=True)
    return {"rows": rows, "train_info": info, "ids": ids, "steps": steps, "n_train": n_train,
            "n_held": n_held, "seconds": time.time() - t0,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


# ───────────────────────────── summary ──────────────────────────────────────
def threshold(impostor, far=FAR):
    imp = np.sort(np.asarray([x for x in impostor if x == x]))
    return float(np.quantile(imp, 1 - far)) if len(imp) else float("nan")


def _boot_ci(d, n=4000, seed=0):
    d = np.asarray([x for x in d if x == x], float)
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def summarise(i2i: dict | None, lora: dict | None) -> dict:
    S = {}
    if i2i:
        thr = threshold(i2i["impostor"])
        gen = np.asarray(i2i["genuine"], float)
        S["calibration"] = {"threshold": thr, "far": FAR, "n_impostor": len(i2i["impostor"]),
                            "n_genuine": int(np.sum(gen == gen)),
                            "clean_true_match_rate": float(np.mean(np.nan_to_num(gen, nan=-1) >= thr)),
                            "genuine_mean": float(np.nanmean(gen)),
                            "impostor_mean": float(np.nanmean(i2i["impostor"]))}
        by = defaultdict(dict)
        for r in i2i["rows"]:
            by[(r["condition"], r["strength"])][r["id"]] = r
        cells = []
        for s in i2i["strengths"]:
            for c in COND_ORDER:
                rs = by[(c, s)]
                if not rs:
                    continue
                match = {k: float(r["detected"] and r["sim_ref"] >= thr) for k, r in rs.items()}
                cell = {"condition": c, "strength": s, "n": len(rs),
                        "detected": float(np.mean([r["detected"] for r in rs.values()])),
                        "sim_ref": float(np.nanmean([r["sim_ref"] for r in rs.values()])),
                        "sim_src": float(np.nanmean([r["sim_src"] for r in rs.values()])),
                        "match": float(np.mean(list(match.values()))),
                        "ssim_src": float(np.mean([r["ssim_src"] for r in rs.values()]))}
                if c != "clean":
                    base = by[("clean", s)]
                    bm = {k: float(r["detected"] and r["sim_ref"] >= thr) for k, r in base.items()}
                    d_sim = [rs[k]["sim_ref"] - base[k]["sim_ref"] for k in rs if k in base]
                    d_m = [match[k] - bm[k] for k in rs if k in bm]
                    cell["d_sim_ref"] = float(np.nanmean(d_sim)) if d_sim else float("nan")
                    cell["d_sim_ref_ci"] = _boot_ci(d_sim)
                    cell["d_match"] = float(np.mean(d_m)) if d_m else float("nan")
                    cell["d_match_ci"] = _boot_ci(d_m)
                cells.append(cell)
        S["img2img"] = cells
        inp = defaultdict(list)
        for r in i2i["inputs"]:
            inp[r["condition"]].append(r)
        S["inputs"] = {c: {"psnr": float(np.nanmean([r["psnr"] for r in rs])) if c.startswith("mist") else None,
                           "ssim": float(np.mean([r["ssim_in"] for r in rs])),
                           "detected": float(np.mean([r["in_detected"] for r in rs])),
                           "sim_ref": float(np.nanmean([r["in_sim_ref"] for r in rs])),
                           "match": float(np.mean([r["in_detected"] and r["in_sim_ref"] >= thr for r in rs]))}
                       for c, rs in inp.items()}
    if lora:
        thr = S.get("calibration", {}).get("threshold", float("nan"))
        by = defaultdict(list)
        for r in lora["rows"]:
            by[(r["id"], r["condition"])].append(r)
        per = []
        for (p, c), rs in sorted(by.items()):
            per.append({"id": p, "condition": c, "n": len(rs),
                        "detected": float(np.mean([r["detected"] for r in rs])),
                        "sim_ref": float(np.nanmean([r["sim_ref"] for r in rs])) if any(r["detected"] for r in rs) else float("nan"),
                        "match": float(np.mean([r["detected"] and r["sim_ref"] >= thr for r in rs])),
                        "loss": rs[0]["loss"]})
        tot = []
        for c in ("clean", "mist", "mist_jpeg75"):
            rs = [r for r in lora["rows"] if r["condition"] == c]
            if rs:
                tot.append({"condition": c, "n": len(rs),
                            "detected": float(np.mean([r["detected"] for r in rs])),
                            "sim_ref": float(np.nanmean([r["sim_ref"] for r in rs])),
                            "match": float(np.mean([r["detected"] and r["sim_ref"] >= thr for r in rs]))})
        S["lora"] = {"per_identity": per, "total": tot, "train_info": lora["train_info"]}
    return S


def _f(x, d=3, sign=False):
    if x is None or x != x:
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _pct(x):
    return "n/a" if x is None or x != x else f"{x:.0%}"


def report_md(S: dict, i2i: dict | None, lora: dict | None, meta: dict) -> str:
    L = ["# Mist face-recreation test", ""]
    L += [f"> {meta.get('note', '')}", ""] if meta.get("note") else []
    L += [f"- GPU: {meta.get('gpu', '?')} | generated: {meta.get('date', '?')}",
          f"- faces: LFW funneled, central 160 px crop upscaled to 512 px | identity model: InsightFace buffalo_l (ArcFace)",
          f"- edit model: `{SD_MODEL}`, prompt \"{EDIT_PROMPT}\", 30 steps, CFG 7.5, same seed for every condition",
          f"- Mist: `pipeline.protect` with the cloak on (eps 4/255, 100 PGD steps, VAE `{CLOAK_VAE}`), then the watermark", ""]
    if "calibration" in S:
        k = S["calibration"]
        L += ["## Same-person threshold", "",
              f"Cosine >= **{k['threshold']:.3f}** counts as the same person (1% false-match rate on "
              f"{k['n_impostor']} clean impostor pairs). On the clean source vs reference photos, "
              f"{_pct(k['clean_true_match_rate'])} of the {k['n_genuine']} genuine pairs pass "
              f"(mean cosine {k['genuine_mean']:.3f}; impostors {k['impostor_mean']:.3f}).", ""]
        L += ["## Published image (before any AI)", "",
              "| input | PSNR vs original | SSIM | face found | cos to reference | same person |", "|---|---|---|---|---|---|"]
        for c in COND_ORDER:
            r = S["inputs"].get(c)
            if r:
                L.append(f"| {COND_LABEL[c]} | {_f(r['psnr'], 1) if r['psnr'] is not None else '-'} | {_f(r['ssim'])} | "
                         f"{_pct(r['detected'])} | {_f(r['sim_ref'])} | {_pct(r['match'])} |")
        n = len(i2i["ids"]) if i2i else 0
        L += ["", f"## Test 1: img2img edit ({n} identities)", "",
              "cos = ArcFace cosine between the AI output and an untouched *different* photo of the same "
              "person. Δ columns are paired against the unprotected photo at the same strength, with a "
              "95% bootstrap interval over identities. A negative Δ means the cloak made the person "
              "less recognisable.", "",
              "| strength | input | face found | cos to reference | same person | Δ cos [95% CI] | Δ same person [95% CI] | SSIM to source |",
              "|---|---|---|---|---|---|---|---|"]
        for c in S["img2img"]:
            dci = c.get("d_sim_ref_ci", (None, None))
            mci = c.get("d_match_ci", (None, None))
            dcos = f"{_f(c['d_sim_ref'], 3, True)} [{_f(dci[0], 3, True)}, {_f(dci[1], 3, True)}]" if "d_sim_ref" in c else "-"
            dmat = (f"{c['d_match']:+.0%} [{dci_fmt(mci[0])}, {dci_fmt(mci[1])}]" if "d_match" in c else "-")
            L.append(f"| {c['strength']} | {COND_LABEL[c['condition']]} | {_pct(c['detected'])} | {_f(c['sim_ref'])} | "
                     f"{_pct(c['match'])} | {dcos} | {dmat} | {_f(c['ssim_src'])} |")
    if "lora" in S and lora:
        Lr = S["lora"]
        L += ["", f"## Test 2: LoRA personalisation ({len(lora['ids'])} identities)", "",
              f"Rank-8 LoRA on the UNet attention, {lora['steps']} steps, lr 1e-4, {lora['n_train']} training "
              f"photos (plus mirror copies), no prior preservation. {len(LORA_PROMPTS)} prompts x "
              f"{len(lora['rows']) // max(1, 3 * len(lora['ids'])) // len(LORA_PROMPTS)} images each; every "
              f"image is scored against up to {lora['n_held']} held-out photos (mean cosine).", "",
              "| trained on | images | face found | mean cos to held-out | same person |", "|---|---|---|---|---|"]
        for t in Lr["total"]:
            L.append(f"| {COND_LABEL[t['condition']]} | {t['n']} | {_pct(t['detected'])} | {_f(t['sim_ref'])} | {_pct(t['match'])} |")
        L += ["", "Per identity (names withheld):", "",
              "| identity | trained on | face found | mean cos | same person | final loss |", "|---|---|---|---|---|---|"]
        order = {p: i + 1 for i, p in enumerate(lora["ids"])}
        for r in Lr["per_identity"]:
            L.append(f"| #{order[r['id']]} | {COND_LABEL[r['condition']]} | {_pct(r['detected'])} | {_f(r['sim_ref'])} | "
                     f"{_pct(r['match'])} | {_f(r['loss'], 4)} |")
    L += ["", "## Cost", "", meta.get("cost", "")]
    return "\n".join(L) + "\n"


def dci_fmt(x):
    return "n/a" if x is None or x != x else f"{x:+.0%}"
