"""Plumbing test for the GPU transfer suite, on CPU with stand-ins for the
face recogniser, the cloak and the diffusion models. Proves only that the
bookkeeping is right; the numbers mean nothing."""
import numpy as np

from scripts import arena_transfer as T
from scripts import eval_face_recreation as E


class FakeFaceID:
    def __init__(self, root):
        pass

    def __call__(self, img):
        # embedding = normalised mean colour of a coarse grid: same photo -> similar
        v = img[::64, ::64].astype(np.float32).ravel() - 128
        return v / (np.linalg.norm(v) + 1e-6)


class FakeProtector:
    def __init__(self, steps):
        pass

    def __call__(self, img):
        out = np.clip(img.astype(np.int16) + 3, 0, 255).astype(np.uint8)
        return out, 40.0


class FakeGen:
    def __init__(self, spec):
        if spec["repo"].endswith("sd-turbo"):
            raise RuntimeError("simulated load failure")

    def __call__(self, img, seed):
        return np.clip(img.astype(np.int16) + np.random.default_rng(seed).integers(-20, 20, img.shape),
                       0, 255).astype(np.uint8)

    def close(self):
        pass


def test_transfer_plumbing(monkeypatch):
    rng = np.random.default_rng(0)
    base = {f"p{i}": rng.integers(0, 255, (3, 3, 3)) for i in range(6)}

    def crop(path):
        p, k = path.split("/")
        im = np.kron(base[p], np.ones((171, 171, 1)))[:512, :512].astype(np.uint8)
        return np.clip(im + int(k) * 5, 0, 255).astype(np.uint8)

    monkeypatch.setattr(E, "FaceID", FakeFaceID)
    monkeypatch.setattr(E, "Protector", FakeProtector)
    monkeypatch.setattr(E, "face_crop", crop)
    monkeypatch.setattr(T, "Img2Img", FakeGen)
    people = {p: [f"{p}/0", f"{p}/1"] for p in base}
    res = T.run(people, n_ids=6, models=("sdxl-turbo", "sd-turbo", "sd15"), cloak_steps=1)
    assert set(res["per_model"]) == {"sdxl-turbo", "sd15"}
    assert "sd-turbo" in res["errors"]
    assert all(len(v["rows"]) == 6 * 4 for v in res["per_model"].values())
    S = T.summarise(res)
    md = T.report_md(S, res, {"gpu": "cpu", "date": "test", "cost": "n/a", "note": "plumbing"})
    assert "sdxl-turbo" in md and "Failed:" in md and "Same person" in md
    cells = S["models"]["sd15"]["cells"]
    assert [c["condition"] for c in cells] == E.COND_ORDER
    assert "d_match_ci" in cells[2]


def test_budget_skips_models(monkeypatch):
    monkeypatch.setattr(E, "FaceID", FakeFaceID)
    monkeypatch.setattr(E, "Protector", FakeProtector)
    monkeypatch.setattr(E, "face_crop", lambda p: np.full((512, 512, 3), 100 + 10 * int(p[1]), np.uint8))
    monkeypatch.setattr(T, "Img2Img", FakeGen)
    people = {f"p{i}": [f"p{i}a", f"p{i}b"] for i in range(3)}
    res = T.run(people, n_ids=3, models=("sdxl-turbo", "sd15"), budget_min=-1)
    assert res["skipped"] == ["sdxl-turbo", "sd15"] and not res["per_model"]
