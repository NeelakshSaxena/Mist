"""pytest tests/test_lineage.py - AI lineage: signed derived_from records, stamp
route and embedding route (CPU only; the embedding route uses the pHash
embedder here, the learned ones are measured by scripts/eval_lineage.py)."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import lineage as L, pipeline, registry as R  # noqa: E402

KEY = b"test-key-0123456789abcdef"


@pytest.fixture(scope="module")
def photos():
    from skimage import data
    return [np.ascontiguousarray(cv2.resize(f()[:, :, ::-1], (512, 512), interpolation=cv2.INTER_AREA))
            for f in (data.astronaut, data.coffee, data.chelsea, data.rocket)]


@pytest.fixture()
def world(photos):
    owner, _ = R.generate_owner_keys()
    reg = R.Registry(":memory:")
    idx = L.LineageIndex(reg, L.PHashEmbedder(), threshold=0.6)
    srcs = [pipeline.protect(p, KEY, owner, reg) for p in photos[:3]]
    idx.add([s.image_id for s in srcs], [s.image for s in srcs])
    return reg, owner, idx, srcs


def fake_ai_edit(img):
    """Stand-in for a generator on CPU: a mild colour/contrast re-render."""
    out = cv2.bilateralFilter(img, 7, 40, 7).astype(np.float32)
    return np.clip((out - 128) * 1.1 + 132, 0, 255).astype(np.uint8)


def jpeg(i, q=75):
    return cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def test_extra_fields_are_signed_and_chained(world):
    reg, owner, idx, srcs = world
    gen = fake_ai_edit(srcs[0].image)
    d = L.record_derivative(gen, srcs[0].image_id, KEY, owner, reg, model="test-model", prompt="a photo")
    rec = reg.get(d.image_id)
    assert rec.body["derived_from"] == srcs[0].image_id and rec.body["kind"] == L.LINEAGE_KIND
    assert rec.body["model"] == "test-model" and len(rec.body["prompt_sha256"]) == 64
    assert R.Registry.verify_signature(rec)
    assert reg.verify_chain() == (True, None)
    # tampering with the lineage link breaks the signature
    rec.body["derived_from"] = srcs[1].image_id
    assert not R.Registry.verify_signature(rec)


def test_plain_records_unchanged(world):
    reg, _, _, srcs = world
    assert "derived_from" not in reg.get(srcs[0].image_id).body
    assert [r.image_id for r in reg.lineage(srcs[0].image_id)] == [srcs[0].image_id]


def test_extra_cannot_overwrite_core_fields(world, photos):
    reg, owner, _, _ = world
    with pytest.raises(ValueError):
        pipeline.protect(photos[3], KEY, owner, reg, extra={"owner_pub": "00"})


def test_record_needs_registered_source(world):
    reg, owner, _, srcs = world
    with pytest.raises(KeyError):
        L.record_derivative(srcs[0].image, 12345, KEY, owner, reg, model="m")


@pytest.mark.parametrize("attack", [lambda i: i, jpeg,
                                    lambda i: jpeg(cv2.resize(i, None, fx=0.6, fy=0.6,
                                                              interpolation=cv2.INTER_AREA))])
def test_stamp_route_proves_source(world, attack):
    reg, owner, idx, srcs = world
    gen = fake_ai_edit(srcs[1].image)
    d = L.record_derivative(gen, srcs[1].image_id, KEY, owner, reg, model="m", index=idx)
    t = L.trace(attack(d.image), KEY, reg, idx)
    assert t.found and t.proven and t.route == "stamp"
    assert t.image_id == d.image_id and t.source_id == srcs[1].image_id
    assert t.chain == [d.image_id, srcs[1].image_id]


def test_stamp_and_kept_source_mark_both_read(world):
    reg, owner, _, srcs = world
    from src.mist2 import watermark as W
    gen = fake_ai_edit(srcs[0].image)
    assert W.detect(gen, KEY).image_id == srcs[0].image_id     # the source mark survived the edit
    d = L.record_derivative(gen, srcs[0].image_id, KEY, owner, reg, model="m")
    assert d.checks["resize0.6+jpeg75"]
    shared = jpeg(cv2.resize(d.image, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    assert W.detect(shared, L.lineage_key(KEY)).image_id == d.image_id


def test_source_mark_alone_still_proves_the_photo(world):
    reg, _, idx, srcs = world
    t = L.trace(jpeg(fake_ai_edit(srcs[2].image)), KEY, reg, idx)   # light edit, nobody stamped it
    assert t.proven and t.image_id == srcs[2].image_id and t.chain == [srcs[2].image_id]


def test_multi_step_chain(world):
    reg, owner, idx, srcs = world
    d1 = L.record_derivative(fake_ai_edit(srcs[2].image), srcs[2].image_id, KEY, owner, reg, model="m")
    d2 = L.record_derivative(fake_ai_edit(d1.image), d1.image_id, KEY, owner, reg, model="m")
    t = L.trace(jpeg(d2.image), KEY, reg, idx)
    assert t.proven and t.chain == [d2.image_id, d1.image_id, srcs[2].image_id]


def test_embedding_route_when_stamp_is_gone(world):
    reg, _, idx, srcs = world
    # an unstamped AI-style copy of an *unwatermarked* render: only route B can link it
    unmarked = fake_ai_edit(cv2.GaussianBlur(srcs[0].image, (0, 0), 3))
    t = L.trace(unmarked, KEY, reg, idx, phash_threshold=None)
    assert t.found and not t.proven and t.route == "embedding" and t.method == "phash"
    assert t.source_id == srcs[0].image_id and t.score >= idx.threshold
    t2 = L.trace(unmarked, KEY, reg)                      # default: registry pHash, margin rule
    assert t2.found and t2.method == "phash" and t2.source_id == srcs[0].image_id


def test_unrelated_image_not_linked(world, photos):
    reg, _, idx, _ = world
    idx.threshold = 0.9
    t = L.trace(photos[3], KEY, reg, idx, phash_threshold=None)
    assert not t.found and t.candidates
    assert not L.trace(photos[3], KEY, reg).found


def test_index_persists_in_registry_file(tmp_path, photos):
    owner, _ = R.generate_owner_keys()
    path = str(tmp_path / "reg.db")
    reg = R.Registry(path)
    idx = L.LineageIndex(reg, L.PHashEmbedder())
    r = pipeline.protect(photos[0], KEY, owner, reg)
    idx.add([r.image_id], [r.image])
    reg.db.close()
    idx2 = L.LineageIndex(R.Registry(path), L.PHashEmbedder())
    assert idx2.ids == [r.image_id] and idx2.search(r.image)[0][1] > 0.99


def test_registry_phash_route_and_margin(world, photos):
    reg, _, _, srcs = world
    unmarked = fake_ai_edit(cv2.GaussianBlur(srcs[1].image, (0, 0), 3))
    t = L.trace(unmarked, KEY, reg, phash_threshold=0.2, phash_margin=True)
    assert t.found and not t.proven and t.source_id == srcs[1].image_id
    assert t.score == pytest.approx(t.candidates[0][1] - t.candidates[1][1])
    assert not L.trace(photos[3], KEY, reg, phash_threshold=0.9, phash_margin=True).found


def test_margin_ignores_own_recorded_copy(world):
    reg, owner, idx, srcs = world
    idx.margin, idx.threshold = True, 0.05
    d = L.record_derivative(fake_ai_edit(srcs[0].image), srcs[0].image_id, KEY, owner, reg,
                            model="m", index=idx)
    # an unstamped look-alike of the recorded copy: copy and source are one root, not rivals
    t = L.trace(cv2.GaussianBlur(d.image, (0, 0), 3), KEY, reg, idx, phash_threshold=None)
    assert t.found and t.source_id == srcs[0].image_id
    assert len({c[0] for c in t.candidates}) == len(t.candidates)
