"""pytest tests/test_mist2.py  - regression tests for the mist2 stack."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import align, finder, fingerprint as FP, pipeline, registry as R  # noqa: E402
from src.mist2 import watermark as W  # noqa: E402

KEY = b"test-key-0123456789abcdef"


@pytest.fixture(scope="module")
def photos():
    from skimage import data
    return [np.ascontiguousarray(cv2.resize(f()[:, :, ::-1], (512, 512), interpolation=cv2.INTER_AREA))
            for f in (data.astronaut, data.coffee, data.chelsea, data.rocket)]


def jpeg(i, q):
    return cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def test_roundtrip_and_quality(photos):
    for n, im in enumerate(photos):
        wm = W.embed(im, KEY, 1000 + n)
        d = W.detect(wm, KEY)
        assert d.verified and d.image_id == 1000 + n
        assert W.psnr(im, wm) > 38


def test_payload_range():
    with pytest.raises(ValueError):
        W.embed(np.zeros((64, 64, 3), np.uint8), KEY, 2 ** 40)


@pytest.mark.parametrize("attack", [
    lambda i: jpeg(i, 75), lambda i: jpeg(i, 50),
    lambda i: cv2.GaussianBlur(i, (0, 0), 1.0),
    lambda i: cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    lambda i: cv2.resize(i, None, fx=1.5, fy=1.5),
    lambda i: np.clip(i + np.random.default_rng(0).normal(0, 6, i.shape), 0, 255).astype(np.uint8),
])
def test_survives_attacks(photos, attack):
    wm = W.embed(photos[0], KEY, 42)
    d = W.detect(attack(wm), KEY)
    assert d.verified and d.image_id == 42


def test_no_false_positives(photos):
    for im in photos:
        d = W.detect(im, KEY)
        assert not d.verified and d.presence_p > 1e-6
    wm = W.embed(photos[0], KEY, 7)
    assert not W.detect(wm, b"a-different-secret-key!").verified   # wrong key


def test_registry_chain_and_tamper(photos):
    priv, _ = R.generate_owner_keys()
    reg = R.Registry()
    for n, im in enumerate(photos):
        iid = reg.new_image_id()
        wm = W.embed(im, KEY, iid)
        reg.register(wm, cv2.imencode(".png", wm)[1].tobytes(), priv, iid)
    assert reg.verify_chain() == (True, None)
    root = reg.merkle_root()
    reg.db.execute("UPDATE log SET body=replace(body,'\"v\": 1','\"v\": 9') WHERE seq=2")
    reg.db.commit()
    ok, bad = reg.verify_chain()
    assert not ok and bad == 2
    assert reg.merkle_root() == root   # root covers entry hashes; chain check catches body edits


def test_finder_routes(photos):
    priv, _ = R.generate_owner_keys()
    reg = R.Registry()
    marked = {}
    for im in photos:
        iid = reg.new_image_id()
        wm = W.embed(im, KEY, iid)
        reg.register(wm, wm.tobytes(), priv, iid)
        marked[iid] = wm
    h, w = photos[0].shape[:2]
    for iid, wm in marked.items():
        f = finder.check_image("jpeg", jpeg(wm, 50), reg, KEY)
        assert f and f.verified and f.image_id == iid and f.route == "watermark"
        f = finder.check_image("flip", wm[:, ::-1].copy(), reg, KEY)
        assert f and f.verified and f.image_id == iid
        m = int(h * 0.1)
        f = finder.check_image("crop", wm[m:h - m, m:w - m], reg, KEY)
        assert f and f.verified and f.image_id == iid and f.route == "fingerprint+align"
    unrelated = np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    assert finder.check_image("noise", unrelated, reg, KEY) is None


def test_pipeline_protect_verify(photos):
    priv, _ = R.generate_owner_keys()
    reg = R.Registry()
    r = pipeline.protect(photos[1], KEY, priv, reg, vae=None)
    assert all(r.checks.values())
    v = pipeline.verify(jpeg(r.image, 60), KEY, reg)
    assert v["found"] and v["watermark_verified"] and v["signature_valid"]
    assert v["image_id"] == r.image_id


def test_fingerprint_distance_gap(photos):
    a = FP.phash256(photos[0])
    assert FP.hamming(a, FP.phash256(jpeg(photos[0], 40))) < 20
    assert FP.hamming(a, FP.phash256(photos[1])) > 60


def test_cloak_mechanics():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    from src.mist2 import cloak
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2, block_out_channels=(16, 32),
        latent_channels=4, layers_per_block=1, norm_num_groups=8, sample_size=64).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    im = np.random.default_rng(0).integers(60, 200, (64, 64, 3), dtype=np.uint8)
    r = cloak.cloak(im, vae, eps=4 / 255, steps=8)
    assert r.linf <= 4.5                      # budget respected (rounding slack)
    assert r.loss_end < r.loss_start          # optimisation actually moves the latent
    assert r.image.shape == im.shape and r.image.dtype == np.uint8


def test_eval_summary_and_verdict_logic():
    """Synthetic rows: cloak clearly disrupts, watermark survives -> PASS; vacuous baseline -> INCONCLUSIVE."""
    from scripts import eval_ai_protection as E
    rows = []
    for i in range(5):
        for pur in ("none", "jpeg75"):
            for s in (0.3, 0.5):
                rows.append(dict(image=f"i{i}", condition="original", purify=pur, strength=s,
                                 inv_psnr=99, inv_ssim=1.0, ssim_to_orig=0.9 - s / 2, lpips_to_orig=0.2))
                for c, wm in (("wm_only", 1), ("cloak_eps4", 1)):
                    cl = c.startswith("cloak")
                    rows.append(dict(image=f"i{i}", condition=c, purify=pur, strength=s,
                                     inv_psnr=40, inv_ssim=0.98,
                                     ssim_to_orig=(0.9 - s / 2) - (0.25 if cl else 0.0),
                                     lpips_to_orig=0.2 + (0.25 if cl else 0.0),
                                     wm_verified=wm, found=wm, linked=wm, wm_score=50, found_route="watermark", fp_hamming=3))
    S = E.summarise(rows, [0.3, 0.5], ["cloak_eps4"])
    v = S["verdict"]["cloak_eps4"]
    assert all(x["pass"] for x in v.values()), v
    for r in rows:                      # kill the baseline watermark under JPEG-75
        if r["condition"] == "wm_only" and r["purify"] == "jpeg75":
            r["wm_verified"] = 0
    v = E.summarise(rows, [0.3, 0.5], ["cloak_eps4"])["verdict"]["cloak_eps4"]
    assert not v["cloak_does_not_hurt_watermark"]["pass"]
    assert "INCONCLUSIVE" in v["cloak_does_not_hurt_watermark"]["detail"]
