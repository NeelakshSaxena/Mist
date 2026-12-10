"""mist2.inversion without model weights: a fake model stands in for SD 1.5 / SDXL."""
import numpy as np
import pytest

from src.mist2 import inversion as I
from src.mist2 import lineage as L
from src.mist2.registry import Registry

torch = pytest.importorskip("torch")


def _photo(seed, size=96):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    import cv2
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)


class FakeModels:
    """'Latents' are the 64x64 image itself; 'inversion' adds a little noise at each level."""

    def __init__(self, xl_ok=True):
        self.sd, self.xl, self.xl_ok = None, None, xl_ok
        self.calls = {"invert": 0}

    def load_sd(self):
        self.sd = True
        return self.sd

    def load_xl(self):
        if not self.xl_ok:
            raise OSError("no SDXL weights here")
        self.xl = True
        return self.xl

    def latents(self, which, imgs, batch=8):
        import cv2
        x = np.stack([cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA) for i in imgs]).astype(np.float32)
        x = x / 127.5 - 1.0
        return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()

    def invert(self, which, z0, batch=8):
        self.calls["invert"] += 1
        g = torch.Generator().manual_seed(0)
        levels = I.SD_LEVELS if which == "sd" else I.XL_LEVELS
        return {lv: z0 + 0.05 * torch.randn(z0.shape, generator=g) for lv in levels}


def _index(n=12, sdxl=False, xl_ok=True, reg=None):
    reg = reg or Registry()
    idx = I.InversionIndex(reg, sdxl=sdxl, device="cpu")
    idx._models = FakeModels(xl_ok)
    photos = [_photo(s) for s in range(n)]
    idx.add(list(range(100, 100 + n)), photos)
    return idx, photos, reg


def test_square_and_views():
    img = np.zeros((300, 200, 3), np.uint8)
    assert I.square(img).shape == (512, 512, 3)
    assert len(I.VIEWS) == 8
    assert I.view(I.square(img), 0.8, 1, 1).shape == (512, 512, 3)


def test_fuse_matches_the_test_recipe():
    rng = np.random.default_rng(1)
    names = ["lab8", "lab16"] + [f"sd{t}{h}" for t in I.SD_LEVELS for h in ("", "_hp")] \
        + [f"xl{t}{h}" for t in I.XL_LEVELS for h in ("", "_hp")]
    cos = {m: rng.normal(size=(3, 20)).astype(np.float32) for m in names}
    z = I.zrows
    inv = np.max([z(cos[f"sd{t}"]) for t in I.SD_LEVELS], 0)
    hp = np.max([z(cos[f"sd{t}_hp"]) for t in I.SD_LEVELS], 0)
    adopt = np.mean([z(cos["lab8"]), z(cos["lab16"]), z(inv), z(hp)], 0)
    assert np.allclose(I.fuse(cos, sdxl=False), adopt, atol=1e-5)
    xinv = np.max([z(cos[f"xl{t}"]) for t in I.XL_LEVELS], 0)
    xhp = np.max([z(cos[f"xl{t}_hp"]) for t in I.XL_LEVELS], 0)
    adopt_xl = np.mean([z(cos["lab8"]), z(cos["lab16"]), z(xinv), z(xhp)], 0)
    assert np.allclose(I.fuse(cos, sdxl=True), np.maximum(z(adopt), z(adopt_xl)), atol=1e-5)


def test_index_is_stored_in_the_registry_and_finds_the_source():
    idx, photos, reg = _index()
    assert len(idx) == 12
    again = I.InversionIndex(reg, sdxl=False, device="cpu")          # reloaded from SQLite
    assert again.ids == idx.ids and again.feats["sd_c"].shape[:2] == (12, 8)
    hits = idx.search(photos[5], k=3)
    assert hits[0][0] == 105 and hits[0][1] > hits[1][1]
    assert idx.name == "inversion(sd15)" and idx.threshold == I.THRESHOLD_SD15


def test_sdxl_features_used_when_on():
    idx, photos, _ = _index(sdxl=True)
    assert idx.feats["xl_c"] is not None
    assert idx.name == "inversion(sd15+sdxl)" and idx.threshold == I.THRESHOLD_SDXL
    assert "xl699" in idx.cosines([photos[0]])
    assert idx.search(photos[3])[0][0] == 103


def test_sdxl_auto_falls_back_without_weights():
    reg = Registry()
    idx = I.InversionIndex(reg, sdxl=None, device="cpu")    # CPU: auto means off
    idx._models = FakeModels(xl_ok=False)
    assert idx.sdxl is False
    idx2 = I.InversionIndex(reg, sdxl=None, device="cpu")
    idx2._models = FakeModels(xl_ok=False)
    idx2._sdxl_req, idx2._sdxl_auto = True, True              # as if a big GPU said yes
    with pytest.warns(UserWarning):
        assert idx2.sdxl is False
    idx3 = I.InversionIndex(reg, sdxl=True, device="cpu")    # asked for explicitly: an error
    idx3._models = FakeModels(xl_ok=False)
    with pytest.raises(OSError):
        _ = idx3.sdxl


def test_trace_uses_inversion_only_when_nothing_else_matched():
    idx, photos, reg = _index()
    idx._threshold = 0.5
    t = L.trace(photos[7], b"k" * 32, reg, phash_threshold=None, inversion=idx)
    assert t.found and not t.proven and t.source_id == 107 and t.method == "inversion(sd15)"
    calls = idx.models.calls["invert"]
    t = L.trace(photos[7], b"k" * 32, reg, phash_threshold=None, inversion=idx)
    assert idx.models.calls["invert"] == calls + 1
    idx._threshold = 99.0
    t = L.trace(photos[7], b"k" * 32, reg, phash_threshold=None, inversion=idx)
    assert not t.found and t.candidates[0][0] == 107
