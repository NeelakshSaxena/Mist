"""
mist2.inversion - trace heavy AI edits by running the image backwards through open
diffusion models (DDIM inversion).  Route C of `lineage.trace()`.

img2img starts from the source photo's latent with noise added.  Running the edited image
backwards through the same family of model (DDIM inversion, empty prompt, no guidance)
lands close to that noised latent, so it can be compared with the registered photos'
latents.  Measured on 500 registered photos (docs/results/2026-12-10-ai-lineage-heavy-full.md
and docs/results/2026-12-10-ai-lineage-sdxl.md):

    SD 1.5 inversion + colour layout ("adopt"), always on:
        SD 1.5 edits at strength 0.7 / 0.9: 349 / 239 of 360 linked, SDXL-Turbo 0.7: 31.
    plus SDXL inversion ("family max", optional): each photo is scored once with the SD 1.5
    recipe and once with the same recipe through the SDXL 1.0 base UNet; the better of the
    two counts.  SDXL-Turbo 0.7: 172 of 360 linked, SD 1.5 0.9 drops to 211.
    Neither traces SDXL edits at strength 0.9.  0 to 1 false links in 1,800 test queries.

The score is a z-score margin over the whole registry, so the measured cut-offs hold for a
registry of about 500 photos; re-measure (scripts/modal_lineage_sdxl.py) for one much
larger or much smaller.  This is evidence, not proof.

Needs torch + diffusers + transformers (imported lazily).  Runs on a CUDA GPU, Apple MPS or
the CPU.  Weights: about 2 GB for SD 1.5, plus about 7 GB for SDXL (fp16 UNet, fp32 VAE, the
two text encoders only while loading).  SDXL is on by default only with a CUDA GPU of at least
12 GB; elsewhere it is off unless asked for, and if its weights cannot be loaded the index falls
back to SD 1.5 only.  Measured (docs/results/2026-12-10-inversion-check.md): an L4 GPU traces
one image in about 5 s with SDXL; 8 CPU threads take about 70 s with SD 1.5 only and about
200 s with SDXL.

Images are centre-cropped to a square and resized to 512 x 512 on both sides (the tests
used square 512 x 512 photos).  Each registered photo stores about 0.5 MB of features
(1 MB with SDXL) in the registry's SQLite file, table `inversion_features`, and the index keeps
them in memory (fp16) for the search.
"""
from __future__ import annotations

import io
import warnings

import cv2
import numpy as np

from .registry import Registry

SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"   # inversion UNet
SDXL_AUX = "stabilityai/sdxl-turbo"                      # VAE + text encoders, as in the test
SIZE = 512
# Mist's 8 registry views: whole image, three centre crops, four corner crops.
VIEWS = ((1.0, .5, .5), (0.9, .5, .5), (0.8, .5, .5), (0.7, .5, .5),
         (0.8, 0., 0.), (0.8, 0., 1.), (0.8, 1., 0.), (0.8, 1., 1.))
SD_LEVELS = (481, 681, 881)
SD_GRID = tuple(range(1, 882, 40))        # the 25-step PNDM grid img2img uses
XL_LEVELS = (499, 699, 899)
XL_GRID = tuple(range(19, 900, 40))
SDXL_MIN_GPU_GB = 12
# Cut-offs: highest margin any calibration query on unrelated photos reached (500-photo registry).
THRESHOLD_SD15 = 1.967    # heavy-edit test, 1,000 calibration queries (results/2026-12-10-ai-lineage-heavy-full)
THRESHOLD_SDXL = 3.052    # SDXL test, 600 calibration queries (results/2026-12-10-ai-lineage-sdxl)
FEATURES = ("lab8", "lab16", "sd_c", "sd_hp")
XL_FEATURES = ("xl_c", "xl_hp")


# ───────────────────────────── images and small features ────────────────────

def square(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    c = img[y0:y0 + s, x0:x0 + s]
    if c.shape[:2] == (size, size):
        return c
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_CUBIC)


def view(img: np.ndarray, frac: float, oy: float, ox: float, size: int = SIZE) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = int(round(h * frac)), int(round(w * frac))
    y0, x0 = int((h - ch) * oy), int((w - cw) * ox)
    v = img[y0:y0 + ch, x0:x0 + cw]
    return v if v.shape[:2] == (size, size) else cv2.resize(v, (size, size), interpolation=cv2.INTER_CUBIC)


def lab_grid(img: np.ndarray, n: int) -> np.ndarray:
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    g = cv2.resize(lab, (n, n), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    g = (g - g.mean(0)) / (g.std(0) + np.array([2.0, 2.0, 2.0]))
    return g.reshape(-1)


def l2(x) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def zrows(S: np.ndarray) -> np.ndarray:
    S = S.astype(np.float32)
    mu, sd = S.mean(1, keepdims=True), S.std(1, keepdims=True)
    return (S - mu) / np.maximum(sd, 1e-6)


def fuse(cos: dict[str, np.ndarray], sdxl: bool) -> np.ndarray:
    """(nq, N) scores from per-method cosines (each (nq, N), best over registry views).
    SD 1.5 recipe: mean z of lab8, lab16, best-level inversion and its high-pass;
    with SDXL, the same recipe through SDXL and the per-query max of the two."""
    def recipe(prefix, levels):
        inv = zrows(np.max(np.stack([zrows(cos[f"{prefix}{t}"]) for t in levels]), 0))
        hp = zrows(np.max(np.stack([zrows(cos[f"{prefix}{t}_hp"]) for t in levels]), 0))
        return np.mean([zrows(cos["lab8"]), zrows(cos["lab16"]), inv, hp], 0)

    sd = recipe("sd", SD_LEVELS)
    if not sdxl:
        return sd
    return np.max(np.stack([zrows(sd), zrows(recipe("xl", XL_LEVELS))]), 0)


def _pack(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(a, np.float16), allow_pickle=False)
    return buf.getvalue()


def _unpack(b: bytes) -> np.ndarray:
    return np.load(io.BytesIO(b), allow_pickle=False)


# ───────────────────────────── models (lazy) ────────────────────────────────

def pick_device(device: str | None = None) -> str:
    import torch
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sdxl_default(device: str) -> bool:
    """SDXL inversion is on by default only on a CUDA GPU with enough memory."""
    import torch
    if device != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(0).total_memory / 2 ** 30 >= SDXL_MIN_GPU_GB


class _Models:
    def __init__(self, device: str):
        import torch
        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.sd = self.xl = None

    def load_sd(self):
        if self.sd is not None:
            return self.sd
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
        t = self.torch
        # fp16 weight files everywhere (half the download), cast to fp32 off CUDA
        kw = {"variant": "fp16", "torch_dtype": self.dtype}
        vae = AutoencoderKL.from_pretrained(SD15, subfolder="vae", **kw).to(self.device)
        unet = UNet2DConditionModel.from_pretrained(SD15, subfolder="unet", **kw).to(self.device)
        tok = CLIPTokenizer.from_pretrained(SD15, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(SD15, subfolder="text_encoder", **kw).to(self.device)
        sch = DDIMScheduler.from_pretrained(SD15, subfolder="scheduler")
        with t.inference_mode():
            ids = tok([""], padding="max_length", max_length=tok.model_max_length, return_tensors="pt").input_ids
            empty = te(ids.to(self.device))[0]
        del te
        self.sd = {"vae": vae, "unet": unet, "scale": vae.config.scaling_factor, "empty": empty,
                   "ab": sch.alphas_cumprod.to(self.device, t.float32)}
        return self.sd

    def load_xl(self):
        if self.xl is not None:
            return self.xl
        from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
        t = self.torch
        # the SDXL VAE overflows in fp16, so it always runs in fp32 (from the fp16 weight file)
        vae = AutoencoderKL.from_pretrained(SDXL_AUX, subfolder="vae", variant="fp16",
                                            torch_dtype=t.float32).to(self.device)
        unet = UNet2DConditionModel.from_pretrained(SDXL_BASE, subfolder="unet", variant="fp16",
                                                    torch_dtype=self.dtype).to(self.device)
        sch = EulerDiscreteScheduler.from_pretrained(SDXL_AUX, subfolder="scheduler")
        hidden, pooled = [], None
        with t.inference_mode():
            for sub_tok, sub_te, cls in (("tokenizer", "text_encoder", CLIPTextModel),
                                         ("tokenizer_2", "text_encoder_2", CLIPTextModelWithProjection)):
                tok = CLIPTokenizer.from_pretrained(SDXL_AUX, subfolder=sub_tok)
                te = cls.from_pretrained(SDXL_AUX, subfolder=sub_te, variant="fp16",
                                         torch_dtype=self.dtype).to(self.device)
                ids = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True,
                          return_tensors="pt").input_ids.to(self.device)
                out = te(ids, output_hidden_states=True)
                if out[0].ndim == 2:
                    pooled = out[0]
                hidden.append(out.hidden_states[-2])
                del te
        ids = t.tensor([[SIZE, SIZE, 0, 0, SIZE, SIZE]], device=self.device, dtype=self.dtype)
        self.xl = {"vae": vae, "unet": unet, "scale": vae.config.scaling_factor, "pe": t.cat(hidden, -1),
                   "pooled": pooled, "ids": ids, "ab": sch.alphas_cumprod.to(self.device, t.float32)}
        return self.xl

    def _px(self, imgs, dtype):
        x = np.stack([cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in imgs]).astype(np.float32) / 127.5 - 1.0
        return self.torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(self.device, dtype)

    def latents(self, which, imgs, batch=8):
        t = self.torch
        m = self.sd if which == "sd" else self.xl
        batch = batch if which == "sd" else min(batch, 4)    # the fp32 SDXL VAE is memory hungry
        dtype = self.dtype if which == "sd" else t.float32
        out = []
        with t.inference_mode():
            for i in range(0, len(imgs), batch):
                out.append(m["vae"].encode(self._px(imgs[i:i + batch], dtype)).latent_dist.mean.float() * m["scale"])
        return t.cat(out)

    def invert(self, which, z0, batch=8):
        t = self.torch
        m = self.sd if which == "sd" else self.xl
        grid, levels = (SD_GRID, SD_LEVELS) if which == "sd" else (XL_GRID, XL_LEVELS)
        outs = {lv: [] for lv in levels}
        with t.inference_mode():
            for i in range(0, len(z0), batch):
                z = z0[i:i + batch].float()
                n = len(z)
                if which == "sd":
                    kw = {"encoder_hidden_states": m["empty"].expand(n, -1, -1)}
                else:
                    kw = {"encoder_hidden_states": m["pe"].expand(n, -1, -1),
                          "added_cond_kwargs": {"text_embeds": m["pooled"].expand(n, -1),
                                                "time_ids": m["ids"].expand(n, -1)}}
                for a_t, b_t in zip(grid[:-1], grid[1:]):
                    eps = m["unet"](z.to(self.dtype), a_t, **kw).sample.float()
                    a, an = m["ab"][a_t], m["ab"][b_t]
                    z = an.sqrt() * (z - (1 - a).sqrt() * eps) / a.sqrt() + (1 - an).sqrt() * eps
                    if b_t in outs:
                        outs[b_t].append(z.clone())
        return {lv: t.cat(v) for lv, v in outs.items()}


def lat_feats(z):
    """centred (per channel) and high-passed latents, flattened, L2-normalised, float16."""
    import torch
    F = torch.nn.functional
    c = z - z.mean(dim=(2, 3), keepdim=True)
    hp = z - F.avg_pool2d(z, 5, stride=1, padding=2, count_include_pad=False)
    return (F.normalize(c.flatten(1), dim=1).half().cpu().numpy(),
            F.normalize(hp.flatten(1), dim=1).half().cpu().numpy())


# ───────────────────────────── index ────────────────────────────────────────

class InversionIndex:
    """Registered photos' colour layout and diffusion latents over Mist's 8 views, kept in the
    registry's SQLite file, and the inversion search used by `lineage.trace(inversion=...)`.

    sdxl: None = on with a CUDA GPU of >= 12 GB, otherwise off; True = always (error if the
    weights fail to load); False = SD 1.5 only.  If SDXL is on but some indexed photos have no
    SDXL features (indexed while it was off), the search uses SD 1.5 only until they are re-added.
    """

    def __init__(self, reg: Registry, sdxl: bool | None = None, device: str | None = None,
                 threshold: float | None = None):
        self.reg = reg
        self._device, self._sdxl_req = device, sdxl
        self._models = None
        self._sdxl_auto = False
        self._threshold = threshold
        reg.db.execute("CREATE TABLE IF NOT EXISTS inversion_features("
                       "image_id INTEGER NOT NULL, feature TEXT NOT NULL, arr BLOB NOT NULL,"
                       "PRIMARY KEY(image_id, feature))")
        self._load()

    # -- state --
    def _load(self):
        rows = self.reg.db.execute("SELECT image_id, feature, arr FROM inversion_features").fetchall()
        by = {}
        for iid, f, b in rows:
            by.setdefault(f, {})[iid] = b
        self.ids = sorted(by.get("lab8", {}))
        self.feats = {f: np.stack([_unpack(by[f][i]) for i in self.ids]) if self.ids and
                      all(i in by.get(f, {}) for i in self.ids) else None for f in FEATURES + XL_FEATURES}

    def __len__(self):
        return len(self.ids)

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = pick_device()
        return self._device

    @property
    def models(self) -> _Models:
        if self._models is None:
            self._models = _Models(self.device)
        return self._models

    @property
    def sdxl(self) -> bool:
        """Whether SDXL inversion is in use (decided once, on first use)."""
        if self._sdxl_req is None:
            self._sdxl_req = sdxl_default(self.device)
            self._sdxl_auto = True
        if self._sdxl_req and self.models.xl is None:
            try:
                self.models.load_xl()
            except Exception as e:   # no weights / no memory: fall back, do not fail the trace
                if not self._sdxl_auto:
                    raise
                warnings.warn(f"SDXL inversion off ({type(e).__name__}: {e}); using SD 1.5 only")
                self._sdxl_req = False
        return bool(self._sdxl_req)

    @property
    def name(self) -> str:
        return "inversion(sd15+sdxl)" if self._use_xl() else "inversion(sd15)"

    @property
    def threshold(self) -> float:
        if self._threshold is not None:
            return self._threshold
        return THRESHOLD_SDXL if self._use_xl() else THRESHOLD_SD15

    def _use_xl(self) -> bool:
        return self.sdxl and self.feats.get("xl_c") is not None

    # -- features --
    def _sd_query(self, imgs):
        M = self.models
        M.load_sd()
        z = M.latents("sd", imgs)
        f = {}
        for lv, zt in M.invert("sd", z).items():
            f[f"sd{lv}"], f[f"sd{lv}_hp"] = lat_feats(zt)
        return f

    def _xl_query(self, imgs):
        M = self.models
        z = M.latents("xl", imgs)
        f = {}
        for lv, zt in M.invert("xl", z).items():
            f[f"xl{lv}"], f[f"xl{lv}_hp"] = lat_feats(zt)
        return f

    def add(self, image_ids: list[int], imgs_bgr: list[np.ndarray]) -> None:
        """Index registered photos (any size; centre-cropped to a square)."""
        M = self.models
        M.load_sd()
        use_xl = self.sdxl
        V = len(VIEWS)
        for iid, img in zip(image_ids, imgs_bgr):
            views = [view(square(img), *v) for v in VIEWS]
            f = {"lab8": l2([lab_grid(v, 8) for v in views]), "lab16": l2([lab_grid(v, 16) for v in views])}
            f["sd_c"], f["sd_hp"] = lat_feats(M.latents("sd", views))
            if use_xl:
                f["xl_c"], f["xl_hp"] = lat_feats(M.latents("xl", views))
            for k, a in f.items():
                self.reg.db.execute("INSERT OR REPLACE INTO inversion_features(image_id,feature,arr) VALUES(?,?,?)",
                                    (int(iid), k, _pack(np.asarray(a).reshape(V, -1))))
            self.reg.db.commit()
        self._load()

    def cosines(self, imgs_bgr: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Per-method cosine (nq, N), best over the registry views."""
        q = [square(i) for i in imgs_bgr]
        qf = {"lab8": l2([lab_grid(i, 8) for i in q]), "lab16": l2([lab_grid(i, 16) for i in q])}
        qf.update(self._sd_query(q))
        specs = {"lab8": "lab8", "lab16": "lab16"}
        specs.update({f"sd{t}{h}": f"sd_{'hp' if h else 'c'}" for t in SD_LEVELS for h in ("", "_hp")})
        if self._use_xl():
            qf.update(self._xl_query(q))
            specs.update({f"xl{t}{h}": f"xl_{'hp' if h else 'c'}" for t in XL_LEVELS for h in ("", "_hp")})
        out = {}
        for rk in sorted(set(specs.values())):
            R = self.feats[rk].astype(np.float32)               # (N, V, d), converted once per call
            n, V, d = R.shape
            R = R.reshape(n * V, d).T
            for m in (m for m, r in specs.items() if r == rk):
                s = np.asarray(qf[m], np.float32) @ R
                out[m] = s.reshape(len(q), n, V).max(-1)
        return out

    def scores(self, imgs_bgr: list[np.ndarray]) -> np.ndarray:
        """Fused score (nq, N) against every indexed photo (order: self.ids)."""
        if len(self.ids) < 3:
            raise ValueError("the inversion route needs at least 3 indexed photos (about 500 for its cut-off)")
        return fuse(self.cosines(imgs_bgr), self._use_xl())

    def search(self, img_bgr: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        if not self.ids:
            return []
        s = self.scores([img_bgr])[0]
        top = np.argsort(-s)[:k]
        return [(self.ids[j], float(s[j])) for j in top]
