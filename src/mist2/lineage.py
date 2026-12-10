"""
mist2.lineage - trace an AI-generated image back to the registered photo it came from.

Two routes, because the evidence (docs/results/) says one is not enough:

A. Stamp (proof, needs cooperation)
   Whoever runs the generation calls `record_derivative()`: the output becomes
   its own registry record whose signed body says `derived_from: <source id>`
   (plus model and a hash of the prompt), and it is watermarked with its *own*
   new ID.  `trace()` reads that mark and walks `derived_from` back to the root,
   so photo -> edit -> edit chains work.  The mark survives ordinary sharing
   (JPEG, resize, crops via the finder) but NOT another round of img2img:
   Stable Diffusion img2img erases Mist's watermark even at strength 0.3.

B. Embedding (evidence, needs nothing from the generator)
   Every registered image also gets a learned embedding (CLIP, DINOv2, or both).
   An AI image is compared with all of them by cosine similarity; the best match
   above a calibrated threshold is reported as "likely derived from #X" with its
   score.  This is similarity, not proof: it can be wrong, and a strong enough
   edit stops matching.  The threshold must come from a measurement on
   unrelated images (scripts/eval_lineage.py), never from a guess.

torch / transformers are imported lazily, so the stamp route and the tests run
without them (use `PHashEmbedder` or your own `Embedder` there).
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import fingerprint as FP
from .registry import Registry

LINEAGE_KIND = "ai_derivative"

# Measured default for the fingerprint route (docs/results/2026-12-10-phash-cutoff.md):
# the registry's pHash, scored by how far the best original leads the runner-up
# (margin = bits / 128).  25 of 256 bits is the smallest cut-off that none of 4,000
# calibration queries on 2,000 fresh unrelated photos reached; on 4,000 queries of
# 2,000 other photos it gave 2 false links (the old 17 gave 6), with 500 registered
# photos.  pHash distances are in practice always even (each hash sets half
# its bits), so 25 behaves like 26.  A larger
# registry gives more near-ties, so re-measure if yours is much bigger.
PHASH_MARGIN_DEFAULT = 25 / 128


# ───────────────────────────── embedders ────────────────────────────────────

class Embedder:
    """Maps BGR uint8 images to L2-normalised float32 vectors (rows)."""
    name = "base"

    def __call__(self, imgs_bgr: list[np.ndarray]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class PHashEmbedder(Embedder):
    """Mist's existing 256-bit perceptual hash as a +/-1 vector.
    cosine = 1 - 2 * hamming / 256, so it plugs into the same index."""
    name = "phash"

    def __call__(self, imgs_bgr):
        bits = [np.unpackbits(np.frombuffer(FP.phash256(i), np.uint8)) for i in imgs_bgr]
        return _l2(np.stack(bits).astype(np.float32) * 2 - 1)


class _HFEmbedder(Embedder):
    def __init__(self, model_id: str, device: str | None = None, batch: int = 32):
        import torch
        self.torch = torch
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = batch

    @staticmethod
    def _pil(img_bgr):
        from PIL import Image
        return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    def __call__(self, imgs_bgr):
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(imgs_bgr), self.batch):
                px = self.proc(images=[self._pil(x) for x in imgs_bgr[i:i + self.batch]],
                               return_tensors="pt")["pixel_values"].to(self.device)
                out.append(self._forward(px).float().cpu().numpy())
        return _l2(np.concatenate(out))


class ClipEmbedder(_HFEmbedder):
    """CLIP image embedding: semantic content ("a red rocket at night")."""
    name = "clip"

    def __init__(self, model_id: str = "openai/clip-vit-large-patch14", **kw):
        super().__init__(model_id, **kw)
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.proc = CLIPImageProcessor.from_pretrained(model_id)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_id).to(self.device).eval()

    def _forward(self, px):
        return self.model(pixel_values=px).image_embeds


class DinoEmbedder(_HFEmbedder):
    """DINOv2 CLS token: layout and object-level visual similarity."""
    name = "dino"

    def __init__(self, model_id: str = "facebook/dinov2-base", **kw):
        super().__init__(model_id, **kw)
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def _forward(self, px):
        return self.model(pixel_values=px).pooler_output


class EnsembleEmbedder(Embedder):
    """Concatenation of normalised embeddings / sqrt(k): its cosine is the mean
    of the members' cosines."""

    def __init__(self, members: list[Embedder]):
        self.members = members
        self.name = "+".join(m.name for m in members)

    def __call__(self, imgs_bgr):
        k = len(self.members)
        return np.concatenate([m(imgs_bgr) for m in self.members], axis=1) / np.sqrt(k)


# ───────────────────────────── index ────────────────────────────────────────

class LineageIndex:
    """Embeddings of registered images, kept in the registry's SQLite file
    (table `embeddings`) and searched by brute-force cosine.  Brute force is
    fine to ~10^5 images; use FAISS beyond that."""

    def __init__(self, reg: Registry, embedder: Embedder, threshold: float | None = None,
                 margin: bool = False):
        # margin=True: the score is (best cosine - second best cosine), which
        # measures how much the best match stands out from the rest of the
        # registry instead of how similar it is in absolute terms.
        self.reg, self.embedder, self.threshold, self.margin = reg, embedder, threshold, margin
        reg.db.execute("CREATE TABLE IF NOT EXISTS embeddings("
                       "image_id INTEGER NOT NULL, model TEXT NOT NULL, vec BLOB NOT NULL,"
                       "PRIMARY KEY(image_id, model))")
        rows = reg.db.execute("SELECT image_id, vec FROM embeddings WHERE model=?",
                              (embedder.name,)).fetchall()
        self.ids = [r[0] for r in rows]
        self.mat = (np.stack([np.frombuffer(r[1], np.float32) for r in rows])
                    if rows else None)

    def __len__(self):
        return len(self.ids)

    def add_vectors(self, image_ids: list[int], vecs: np.ndarray) -> None:
        vecs = _l2(vecs)
        for i, v in zip(image_ids, vecs):
            self.reg.db.execute("INSERT OR REPLACE INTO embeddings(image_id,model,vec) VALUES(?,?,?)",
                                (int(i), self.embedder.name, v.astype(np.float32).tobytes()))
        self.reg.db.commit()
        self.ids += [int(i) for i in image_ids]
        self.mat = vecs if self.mat is None else np.vstack([self.mat, vecs])

    def add(self, image_ids: list[int], imgs_bgr: list[np.ndarray]) -> None:
        self.add_vectors(image_ids, self.embedder(imgs_bgr))

    def search_vectors(self, q: np.ndarray, k: int = 5) -> list[list[tuple[int, float]]]:
        if self.mat is None:
            return [[] for _ in range(len(q))]
        s = _l2(q) @ self.mat.T
        top = np.argsort(-s, axis=1)[:, :k]
        return [[(self.ids[j], float(s[r, j])) for j in top[r]] for r in range(len(q))]

    def search(self, img_bgr: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        return self.search_vectors(self.embedder([img_bgr]), k)[0]


# ───────────────────────────── route A: record + stamp ──────────────────────

def lineage_key(embed_key: bytes) -> bytes:
    """Key for lineage stamps, derived from the owner's embed key.

    A light AI edit can keep the source photo's own mark.  A second stamp with
    the *same* key lands on the same chip sequence and the two payloads
    interfere (measured on the CPU test photos: the new stamp then fails after
    resize + JPEG for some ID pairs).  A separate key gives a near-orthogonal
    pattern, so both marks can be read independently."""
    return hmac.new(embed_key, b"mist2/lineage-stamp", hashlib.sha256).digest()


def _jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


# protect()'s usual self-tests plus the combined re-share case, so the stamp
# strength rises until a downscaled-then-recompressed copy still reads.
def _stamp_tests():
    from . import pipeline
    t = dict(pipeline.SELF_TESTS)
    t["resize0.6+jpeg75"] = lambda i: _jpeg(cv2.resize(i, None, fx=0.6, fy=0.6,
                                                        interpolation=cv2.INTER_AREA), 75)
    return t


def record_derivative(generated_bgr: np.ndarray, source_id: int, embed_key: bytes, owner_priv,
                      reg: Registry, model: str, prompt: str | None = None,
                      index: LineageIndex | None = None, fmt: str = "png", note: str = ""):
    """Call this where the image is generated (your app, a proxy in front of the
    model API, or the provider).  Registers the output as a signed record that
    points at its source, watermarks it with its own ID and returns
    pipeline.ProtectResult - publish `.published_bytes`."""
    from . import pipeline
    if reg.get(source_id) is None:
        raise KeyError(f"source #{source_id} is not in this registry")
    extra = {"kind": LINEAGE_KIND, "derived_from": int(source_id), "model": model,
             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest() if prompt else None,
             "stamp_key": "lineage"}
    res = pipeline.protect(generated_bgr, lineage_key(embed_key), owner_priv, reg, fmt=fmt,
                           note=note or f"AI output derived from #{source_id}", extra=extra,
                           self_tests=_stamp_tests())
    if index is not None:
        index.add([res.image_id], [res.image])
    return res


# ───────────────────────────── trace ────────────────────────────────────────

@dataclass
class Trace:
    found: bool
    proven: bool = False              # keyed watermark verified + signed chain
    route: str | None = None          # "stamp" | "embedding" (any fingerprint route, see method)
    image_id: int | None = None       # the record the image itself matched
    source_id: int | None = None      # the root of the chain: the original photo
    chain: list = field(default_factory=list)  # image ids, matched record -> root
    score: float | None = None        # embedding cosine (route B)
    candidates: list = field(default_factory=list)
    method: str | None = None         # fingerprint that matched: phash, clip..., inversion(...)
    note: str = ""


def _phash_hits(img_bgr, reg: Registry, k: int = 5) -> list[tuple[int, float]]:
    """Registry pHash lookup (multi-view, dihedral) as (image_id, cosine-equivalent)."""
    hits = reg.search(img_bgr, max_dist=FP.HASH_BITS)[:k]
    return [(r.image_id, 1 - 2 * d / FP.HASH_BITS) for r, d in hits if r is not None]


def _by_root(hits, reg: Registry):
    """Keep the best hit per original photo: an AI copy that was itself recorded
    must not count as a rival of its own source when the margin is computed."""
    best = {}
    for iid, sc in hits:
        chain = reg.lineage(iid)
        root = chain[-1].image_id if chain else iid
        if root not in best or sc > best[root][1]:
            best[root] = (iid, sc)
    return sorted(best.values(), key=lambda t: -t[1])


def _score(hits, margin: bool) -> float:
    if not hits:
        return float("-inf")
    return hits[0][1] - (hits[1][1] if len(hits) > 1 else 0.0) if margin else hits[0][1]


def trace(img_bgr: np.ndarray, embed_key: bytes, reg: Registry,
          index: LineageIndex | None = None, k: int = 5,
          phash_threshold: float | None = PHASH_MARGIN_DEFAULT, phash_margin: bool = True,
          inversion=None) -> Trace:
    """Where did this image come from?

    1. Stamp: read the watermark (directly or via fingerprint + alignment);
       if it verifies, follow `derived_from` to the root.  This is proof that
       the image carries a mark made with your key and that a signed record
       links it to the source.
    2. Fingerprint: the registry's own pHash (if `phash_threshold` is set),
       then the embedding index; the best match whose score clears that
       route's calibrated threshold is reported as likely derived from it.
       The score is the similarity, or with margin=True the lead of the best
       original over the runner-up.  Evidence, not proof.
    3. Inversion (optional, `inversion=mist2.inversion.InversionIndex(reg)`):
       only if nothing above matched, run the image backwards through
       Stable Diffusion 1.5 (and SDXL where enabled) and compare with the
       registered photos.  Catches heavy img2img edits the fingerprints miss;
       needs the model weights and takes seconds per image on a GPU.
    """
    from . import finder as F
    for key, what in ((lineage_key(embed_key), "lineage stamp"), (embed_key, "photo mark")):
        f = F.check_image("query", img_bgr, reg, key)
        if f is not None and f.verified and f.image_id is not None and reg.get(f.image_id):
            chain = [r.image_id for r in reg.lineage(f.image_id)]
            return Trace(True, True, "stamp", f.image_id, chain[-1], chain,
                         note=f"{what} verified via {f.route}; false-accept bound "
                              f"{min(1.0, 2 * f.false_accept):.1e} (two keys tried)")
    # each route is computed only if the ones before it found nothing (inversion is slow)
    routes = []
    if phash_threshold is not None:
        routes.append(("phash", lambda: _phash_hits(img_bgr, reg, k), phash_threshold, phash_margin))
    if index is not None and len(index):
        routes.append((index.embedder.name, lambda: index.search(img_bgr, k), index.threshold, index.margin))
    if inversion is not None and len(inversion):
        # name and cut-off depend on whether SDXL loads, so they are read only when this route runs
        routes.append((lambda: inversion.name, lambda: inversion.search(img_bgr, k),
                       lambda: inversion.threshold, True))
    if not routes:
        return Trace(False, note="no verified watermark and no fingerprint route configured")
    last = (None, [], False)
    for name, search, thr, margin in routes:
        hits = _by_root(search(), reg)
        name, thr = (name() if callable(name) else name), (thr() if callable(thr) else thr)
        last = (name, hits, margin)
        if thr is None or not hits:
            continue
        sc = _score(hits, margin)
        if sc >= thr:
            best_id = hits[0][0]
            chain = [r.image_id for r in reg.lineage(best_id)] or [best_id]
            what = "margin over the runner-up" if margin else "similarity"
            return Trace(True, False, "embedding", best_id, chain[-1], chain, score=sc, candidates=hits,
                         method=name, note=f"likely derived ({name} {what} {sc:.3f} >= {thr:.3f}); "
                              "similarity evidence, not proof")
    name, hits, margin = last
    return Trace(False, score=_score(hits, margin), candidates=hits,
                 note="no verified watermark; no fingerprint match above its threshold")
