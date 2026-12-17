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
    def __init__(self, steps, eps=4 / 255, eot="mixed"):
        self.d = max(1, round(eps * 255 * 0.75)) + (1 if eot == "jpeg" else 0)

    def __call__(self, img):
        out = np.clip(img.astype(np.int16) + self.d, 0, 255).astype(np.uint8)
        return out, 40.0 - self.d


class FakeGen:
    def __init__(self, spec):
        if spec["repo"].endswith("sd-turbo"):
            raise RuntimeError("simulated load failure")

    def __call__(self, img, seed, strength=0.5):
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
    assert [c["condition"] for c in cells] == ["clean", "clean_jpeg75", "mist", "mist_jpeg75"]
    assert "d_match_ci" in cells[2]


def test_budget_skips_models(monkeypatch):
    monkeypatch.setattr(E, "FaceID", FakeFaceID)
    monkeypatch.setattr(E, "Protector", FakeProtector)
    monkeypatch.setattr(E, "face_crop", lambda p: np.full((512, 512, 3), 100 + 10 * int(p[1]), np.uint8))
    monkeypatch.setattr(T, "Img2Img", FakeGen)
    people = {f"p{i}": [f"p{i}a", f"p{i}b"] for i in range(3)}
    res = T.run(people, n_ids=3, models=("sdxl-turbo", "sd15"), budget_min=-1)
    assert res["skipped"] == ["sdxl-turbo", "sd15"] and not res["per_model"]


def test_strength_sweep_and_cloak_cache(monkeypatch, tmp_path):
    calls = []

    class CountingProtector(FakeProtector):
        def __call__(self, img):
            calls.append(1)
            return super().__call__(img)

    monkeypatch.setattr(E, "FaceID", FakeFaceID)
    monkeypatch.setattr(E, "Protector", CountingProtector)
    monkeypatch.setattr(E, "face_crop", lambda p: np.full((512, 512, 3), 100 + 10 * int(p[1]), np.uint8))
    monkeypatch.setattr(T, "Img2Img", FakeGen)
    people = {f"p{i}": [f"p{i}a", f"p{i}b"] for i in range(3)}
    kw = dict(n_ids=3, models=("sdxl-turbo",), strengths={"sdxl-turbo": [0.2, 0.3]}, cloak_cache=str(tmp_path))
    r1 = T.run(people, **kw)
    r2 = T.run(people, **kw)
    assert len(calls) == 3 and r2["timing"]["cloaks_from_cache"] == 3
    assert len(r1["per_model"]["sdxl-turbo"]["rows"]) == 3 * 4 * 2
    S = T.summarise(r2)
    assert {c["strength"] for c in S["models"]["sdxl-turbo"]["cells"]} == {0.2, 0.3}
    assert "| 0.2 |" in T.report_md(S, r2, {"note": "", "gpu": "cpu", "date": "", "cost": ""})


def test_turbo_steps_give_two_denoising_steps():
    for s in (0.2, 0.25, 0.3, 0.4, 0.5):
        assert int(T.n_steps(T.MODELS["sdxl-turbo"], s) * s) == 2
    assert T.n_steps(T.MODELS["sd15"], 0.3) == 30


def test_second_cloak_strength(monkeypatch, tmp_path):
    """eps 8 adds two inputs, keeps eps 4 under its old name, and caches each separately."""
    calls = []

    class CountingProtector(FakeProtector):
        def __call__(self, img):
            calls.append(self.d)
            return super().__call__(img)

    monkeypatch.setattr(E, "FaceID", FakeFaceID)
    monkeypatch.setattr(E, "Protector", CountingProtector)
    monkeypatch.setattr(E, "face_crop", lambda p: np.full((512, 512, 3), 100 + 10 * int(p[1]), np.uint8))
    monkeypatch.setattr(T, "Img2Img", FakeGen)
    monkeypatch.setattr(E, "COND_ORDER", list(E.COND_ORDER))
    monkeypatch.setattr(E, "COND_LABEL", dict(E.COND_LABEL))
    people = {f"p{i}": [f"p{i}a", f"p{i}b"] for i in range(3)}
    T.run(people, n_ids=3, models=("sdxl-turbo",), cloak_cache=str(tmp_path))          # eps 4 only
    assert len(calls) == 3
    r = T.run(people, n_ids=3, models=("sdxl-turbo",), cloak_cache=str(tmp_path), cloak_eps=(4, 8))
    assert len(calls) == 6 and r["timing"]["cloaks_from_cache"] == 3                  # eps 4 reused
    assert r["cloak_eps"] == [4, 8]
    rows = r["per_model"]["sdxl-turbo"]["rows"]
    assert {x["condition"] for x in rows} == {"clean", "clean_jpeg75", "mist", "mist_jpeg75",
                                              "mist_e8", "mist_e8_jpeg75"}
    S = T.summarise(r)
    conds = [c["condition"] for c in S["models"]["sdxl-turbo"]["cells"]]
    assert conds[-2:] == ["mist_e8", "mist_e8_jpeg75"]
    md = T.report_md(S, r, {"note": "", "gpu": "cpu", "date": "", "cost": ""})
    assert "cloak 8/255, then JPEG-75" in md and "eps 4/255 and 8/255" in md
    assert S["inputs"]["mist_e8"]["psnr"] < S["inputs"]["mist"]["psnr"]


def test_jpeg_trained_variant(monkeypatch, tmp_path):
    """"8j" is its own cloak: own condition, own label, own cache entry, plain 8 reused."""
    made = []

    class CountingProtector(FakeProtector):
        def __init__(self, steps, eps=4 / 255, eot="mixed"):
            super().__init__(steps, eps, eot)
            self.eot = eot

        def __call__(self, img):
            made.append(self.eot)
            return super().__call__(img)

    monkeypatch.setattr(E, "FaceID", FakeFaceID)
    monkeypatch.setattr(E, "Protector", CountingProtector)
    monkeypatch.setattr(E, "face_crop", lambda p: np.full((512, 512, 3), 100 + 10 * int(p[1]), np.uint8))
    monkeypatch.setattr(T, "Img2Img", FakeGen)
    monkeypatch.setattr(E, "COND_ORDER", list(E.COND_ORDER))
    monkeypatch.setattr(E, "COND_LABEL", dict(E.COND_LABEL))
    people = {f"p{i}": [f"p{i}a", f"p{i}b"] for i in range(3)}
    T.run(people, n_ids=3, models=("sdxl-turbo",), cloak_cache=str(tmp_path), cloak_eps=(8,))
    assert made == ["mixed"] * 3
    r = T.run(people, n_ids=3, models=("sdxl-turbo",), cloak_cache=str(tmp_path), cloak_eps=(8, "8j"))
    assert made[3:] == ["jpeg"] * 3 and r["timing"]["cloaks_from_cache"] == 3
    assert r["cloak_eps"] == [8, "8j"]
    rows = r["per_model"]["sdxl-turbo"]["rows"]
    assert {x["condition"] for x in rows} == {"clean", "clean_jpeg75", "mist_e8", "mist_e8_jpeg75",
                                              "mist_e8j", "mist_e8j_jpeg75"}
    S = T.summarise(r)
    md = T.report_md(S, r, {"note": "", "gpu": "cpu", "date": "", "cost": ""})
    assert "cloak 8/255 JPEG-trained, then JPEG-75" in md and "8/255 and 8/255 JPEG-trained" in md
    assert T.parse_variant("8J") == (8, "jpeg") and T.norm_variant("4") == 4
