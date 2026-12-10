"""Render the README's AI lineage example figures on a Modal GPU.

    modal run scripts/modal_lineage_examples.py --out modal_out

Shows, on the three freely licensed sample photos (docs/assets/CREDITS.md), how Mist names the
registered photo an AI image came from, and which of its three routes does it:

    stamp      the generator ran lineage.record_derivative(), the output is shared as JPEG 75,
               and trace() reads the stamp and follows the signed record back (proof)
    pHash      no stamp; trace() on main, with its defaults (25-bit margin), links by fingerprint
    inversion  no stamp; the heavy-edit tracer from PR #8 (DDIM inversion through SD 1.5 + colour
               layout, method `adopt`, margin cut-off 1.967 fixed in
               docs/results/2026-12-10-ai-lineage-heavy-full.md). Not in trace() yet.

The three photos are registered among 497 Unsplash Lite photos (the same 700-photo set as the
lineage tests, research use, never shown or saved outside Modal), so a match has to beat 499
other originals. Three photos are an illustration, not a measurement: the measured numbers are in
docs/results/. Writes lineage_<photo>.jpg and lineage_examples.json to --out.
"""
import json
import os
import pathlib
import time

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
GPU = os.environ.get("MIST_MODAL_GPU", "L4")
L4_USD_PER_HOUR = 0.80

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libgl1")
    .pip_install(
        "torch>=2.6", "torchvision",
        "diffusers>=0.30", "transformers>=4.44", "accelerate",
        "numpy<2.1", "scipy", "opencv-python-headless", "reedsolo", "cryptography",
        "scikit-image", "pillow", "pyarrow", "huggingface_hub",
    )
    .add_local_dir(REPO, "/root/Mist", ignore=[".git", ".github", "runs", "modal_out",
                                              "dataset/raw", "outputs", "**/__pycache__"])
)
cache = modal.Volume.from_name("mist-hf-cache", create_if_missing=True)
app = modal.App("mist-lineage-examples", image=image)
PHOTOS = "/cache/lineage_photos"
ADOPT_CUTOFF = 1.967          # docs/results/2026-12-10-ai-lineage-heavy-full.md, method adopt, margin
OIL = "an oil painting, impressionist style"
# (label, model, strength); every AI copy is shared as JPEG 75
CASES = [("SD 1.5, 0.3", "sd15", 0.3), ("SD 1.5, 0.5", "sd15", 0.5), ("SD 1.5, 0.7", "sd15", 0.7),
         ("SD 1.5, 0.9", "sd15", 0.9), ("SDXL-Turbo, 0.7", "sdxl-turbo", 0.7)]


def _env():
    import sys
    os.environ["HF_HOME"] = "/cache/hf"
    os.chdir("/root/Mist")
    sys.path.insert(0, "/root/Mist")


@app.function(timeout=1800, volumes={"/cache": cache}, cpu=4)
def prepare() -> int:
    _env()
    from scripts import eval_lineage as E
    n = len(E.fetch_unsplash(PHOTOS, 700))
    cache.commit()
    return n


@app.function(gpu=GPU, timeout=3600, volumes={"/cache": cache}, memory=32768)
def render() -> dict:
    t0 = time.time()
    _env()
    cache.reload()
    import io

    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    from scripts import eval_lineage as E
    from scripts import eval_lineage_heavy as H
    from scripts import make_doc_examples as D
    from src.mist2 import lineage as L, pipeline, registry as R

    key = D.DEMO_KEY
    owner, _ = R.generate_owner_keys()
    reg = R.Registry(":memory:")
    M = H.Models()

    samples = {k: E.square512(v) for k, v in D.photos().items()}
    others = sorted(str(p) for p in pathlib.Path(PHOTOS).glob("*.png"))[:500 - len(samples)]
    names = list(samples) + [None] * len(others)
    raw = list(samples.values()) + [cv2.imread(p) for p in others]
    prot, ids = [], []
    for im in raw:
        r = pipeline.protect(im, key, owner, reg)
        prot.append(r.image)
        ids.append(r.image_id)
    t_reg = time.time()
    feats = H.registry_features(M, prot)
    ph = H.PHashFull(prot)
    id_to_name = {i: n for i, n in zip(ids, names)}
    print(f"registry: {len(prot)} photos, {time.time() - t0:.0f}s", flush=True)

    def adopt(q):
        f, _ = H.query_features(M, [q])
        sc = H.score_all(M, f, feats)
        sc["phash"] = ph.scores([q])
        derived, _ = H.derive(sc)
        arg, st = H.decision(derived["adopt"])
        return int(arg[0]), float(st["margin"][0])

    def who(image_id):
        n = id_to_name.get(image_id)
        return n if n else ("another photo" if image_id is not None else None)

    facts, files = {}, {}
    for s_i, (name, src) in enumerate(samples.items()):
        seed = 1000 + s_i
        rows = {"stamp": None, "cases": []}
        # Route A: the generator stamps and records its output, then it is shared as JPEG 75.
        gen = M.edit("sd15", [prot[s_i]], 0.5, OIL, [seed])[0]
        out = L.record_derivative(gen, ids[s_i], key, owner, reg, model="sd-1.5-img2img", prompt=OIL)
        stamped = E.jpeg(cv2.imdecode(np.frombuffer(out.published_bytes, np.uint8), 1))
        t = L.trace(stamped, key, reg)
        rows["stamp"] = {"found": t.found, "proven": t.proven, "route": t.route,
                         "source": who(t.source_id), "chain_len": len(t.chain), "note": t.note}
        tiles_ai = [D.tile(src, "Registered original", name, w=240)]
        ok = t.proven and who(t.source_id) == name
        tiles_ai.append(D.tile(stamped, "SD 1.5, 0.5, stamped", "shared as JPEG 75", w=240))
        tiles_ans = [_label(D, "What Mist answers", "for the copy above")]
        tiles_ans += [_answer(D, prot[s_i] if ok else None, "Proven (stamp)" if ok else "Not proven",
                             "signed record -> original" if ok else t.note[:34], ok)]
        # Route B: nobody stamped the output.
        for label, mdl, s in CASES:
            q = E.jpeg(M.edit(mdl, [prot[s_i]], s, OIL, [seed])[0])
            t = L.trace(q, key, reg)
            arg, margin = adopt(q)
            c = {"case": label, "model": mdl, "strength": s,
                 "trace": {"found": t.found, "proven": t.proven, "route": t.route, "method": t.method,
                           "source": who(t.source_id), "score": None if t.score is None else round(float(t.score), 3)},
                 "inversion": {"top1": names[arg] or "another photo", "margin": round(margin, 3),
                               "linked": bool(margin >= ADOPT_CUTOFF and names[arg] == name),
                               "wrong_link": bool(margin >= ADOPT_CUTOFF and names[arg] != name)}}
            rows["cases"].append(c)
            tiles_ai.append(D.tile(q, label, "no stamp, JPEG 75", w=240))
            if t.found and who(t.source_id) == name:
                tiles_ans.append(_answer(D, prot[s_i], "Linked by pHash",
                                         f"trace(), lead {t.score * 128:.0f} of 256 bits", True))
            elif c["inversion"]["linked"]:
                tiles_ans.append(_answer(D, prot[s_i], "Linked by inversion",
                                         f"margin {margin:.2f} >= {ADOPT_CUTOFF}", True))
            elif t.found or c["inversion"]["wrong_link"]:
                tiles_ans.append(_answer(D, None, "WRONG photo", "linked to another photo", False))
            else:
                hint = "right photo ranked 1st" if names[arg] == name else "right photo not 1st"
                tiles_ans.append(_answer(D, None, "Not found", f"below cut-off ({hint})", False))
        facts[name] = rows
        fig = D.grid([tiles_ai, tiles_ans])
        buf = io.BytesIO()
        fig.save(buf, "JPEG", quality=88)
        files[f"lineage_{name}.jpg"] = buf.getvalue()
        print(f"{name}: done, {time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0
    meta = {"generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            "registry_size": len(prot), "registry_build_s": round(t_reg - t0, 1),
            "adopt_cutoff": ADOPT_CUTOFF, "prompt": OIL, "shared_as": "JPEG 75",
            "gpu_seconds": round(secs), "usd_l4_list": round(secs / 3600 * L4_USD_PER_HOUR, 2)}
    return {"files": files, "json": {"meta": meta, "photos": facts}}


def _answer(D, img, title, sub, ok):
    """Bottom-row tile: the registry photo Mist named (green) or a grey box (red text)."""
    import numpy as np
    from PIL import ImageDraw
    if img is None:
        img = np.full((512, 512, 3), 225, np.uint8)
    t = D.tile(img, title, sub, colour=(20, 120, 40) if ok else (180, 30, 30), w=240)
    d = ImageDraw.Draw(t)
    d.rectangle([0, 0, 239, 239], outline=(20, 150, 50) if ok else (190, 40, 40), width=5)
    return t


def _label(D, title, sub):
    import numpy as np
    return D.tile(np.full((512, 512, 3), 255, np.uint8), title, sub, w=240)


@app.local_entrypoint()
def main(out: str = "modal_out"):
    print("photos:", prepare.remote())
    res = render.remote()
    os.makedirs(out, exist_ok=True)
    for k, v in res["files"].items():
        pathlib.Path(out, k).write_bytes(v)
    pathlib.Path(out, "lineage_examples.json").write_text(json.dumps(res["json"], indent=1))
    print(json.dumps(res["json"]["meta"], indent=1))
