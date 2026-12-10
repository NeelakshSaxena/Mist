"""Dataset manifests and group-disjoint splits.

A manifest lists every image an ARENA run used: an id, its group (the person
or source photo; items in one group are near-duplicates and must never be on
both sides of a split), the SHA-256 of its bytes, where it came from and its
licence. The manifest's own hash goes into every result file.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


@dataclass
class Item:
    id: str
    group: str
    sha256: str
    source: str
    licence: str


@dataclass
class Dataset:
    name: str
    items: list[Item]
    images: dict            # id -> BGR uint8 array (not serialised)

    def manifest(self) -> dict:
        items = [asdict(i) for i in sorted(self.items, key=lambda i: i.id)]
        body = {"format": "mist.arena.manifest/1", "name": self.name, "items": items}
        body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return body

    def subset(self, ids) -> "Dataset":
        ids = set(ids)
        return Dataset(self.name, [i for i in self.items if i.id in ids],
                       {k: v for k, v in self.images.items() if k in ids})

    def groups(self) -> list[str]:
        return sorted({i.group for i in self.items})


def _sha(arr_or_bytes) -> str:
    b = arr_or_bytes if isinstance(arr_or_bytes, bytes) else np.ascontiguousarray(arr_or_bytes).tobytes()
    return hashlib.sha256(b).hexdigest()


# Licences as stated in each package's own documentation (read from the installed packages).
BUNDLED = {
    "astronaut": ("skimage.data.astronaut", "public domain (NASA), per scikit-image docs"),
    "chelsea": ("skimage.data.chelsea", "CC0 (Stefan van der Walt), per scikit-image docs"),
    "coffee": ("skimage.data.coffee", "CC0 (Rachel Michetti), per scikit-image docs"),
    "rocket": ("skimage.data.rocket", "public domain (SpaceX), per scikit-image docs"),
    "china": ("sklearn load_sample_images china.jpg", "CC BY 2.0 (danielbuechele), per scikit-learn docs"),
    "flower": ("sklearn load_sample_images flower.jpg", "CC BY 2.0 (vultilion), per scikit-learn docs"),
}


def bundled(n_crops: int = 8, size: int = 512, seed: int = 7) -> Dataset:
    """Crops of the six photos that ship with scikit-image / scikit-learn.
    Only six independent sources: intervals use group (cluster) resampling."""
    from skimage import data
    from sklearn.datasets import load_sample_images
    srcs = {"astronaut": data.astronaut(), "chelsea": data.chelsea(), "coffee": data.coffee(),
            "rocket": data.rocket()}
    s = load_sample_images()
    for fn, im in zip(s.filenames, s.images):
        srcs[os.path.splitext(os.path.basename(fn))[0]] = im
    rng = np.random.default_rng(seed)
    items, images = [], {}
    for name, im in srcs.items():
        im = np.ascontiguousarray(im[:, :, ::-1])
        h, w = im.shape[:2]
        for c in range(n_crops):
            k = int(rng.uniform(0.45, 1.0) * min(h, w))
            y0 = int(rng.integers(0, h - k + 1))
            x0 = int(rng.integers(0, w - k + 1))
            crop = cv2.resize(im[y0:y0 + k, x0:x0 + k], (size, size), interpolation=cv2.INTER_AREA)
            iid = f"{name}_{c:02d}"
            images[iid] = crop
            src, lic = BUNDLED[name]
            items.append(Item(iid, name, _sha(crop), f"{src} crop {y0},{x0},{k}px -> {size}px", lic))
    return Dataset("bundled-sample-crops", items, images)


def from_folder(path: str, licence: str = "unknown", group_by: str = "file",
                max_n: int | None = None, size: int | None = None) -> Dataset:
    """Every image under `path`. group_by: 'file' (each file its own group) or
    'dir' (parent folder = group, e.g. one folder per person)."""
    files = []
    for root, _, fs in os.walk(path):
        files += [os.path.join(root, f) for f in fs if f.lower().endswith(EXTS)]
    files.sort()
    if max_n:
        files = files[:max_n]
    items, images = [], {}
    for f in files:
        raw = open(f, "rb").read()
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        if size:
            im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        rel = os.path.relpath(f, path)
        g = (os.path.dirname(rel) or rel) if group_by == "dir" else rel
        items.append(Item(rel, g, _sha(raw), rel, licence))
        images[rel] = im
    return Dataset(os.path.basename(os.path.normpath(path)), items, images)


def split(ds: Dataset, fractions: dict[str, float], seed: int = 0) -> dict[str, Dataset]:
    """Deterministic group-disjoint split. A group's side depends only on its
    name and the seed, so adding images never moves existing groups."""
    names = list(fractions)
    edges = np.cumsum([fractions[n] for n in names]) / sum(fractions.values())
    side = {}
    for g in ds.groups():
        u = int.from_bytes(hashlib.sha256(f"{seed}:{g}".encode()).digest()[:8], "big") / 2 ** 64
        side[g] = names[int(np.searchsorted(edges, u, side="right"))] if u < edges[-1] else names[-1]
    return {n: ds.subset([i.id for i in ds.items if side[i.group] == n]) for n in names}
