"""pytest tests/test_phash_cutoff.py - the pHash cut-off test's scoring and analysis (CPU only)."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import eval_phash_cutoff as C  # noqa: E402
from src.mist2 import lineage as L, pipeline, registry as R  # noqa: E402

KEY = b"test-key-0123456789abcdef"


@pytest.fixture(scope="module")
def photos():
    from skimage import data
    return [np.ascontiguousarray(cv2.resize(f()[:, :, ::-1], (512, 512), interpolation=cv2.INTER_AREA))
            for f in (data.astronaut, data.coffee, data.chelsea, data.rocket)]


def test_margin_matches_trace(photos):
    """The test scores queries exactly as trace()'s registry pHash route does."""
    owner, _ = R.generate_owner_keys()
    reg = R.Registry(":memory:")
    prot = [pipeline.protect(p, KEY, owner, reg) for p in photos[:3]]
    ph = C.PHashRegistry([p.image for p in prot])
    queries = [cv2.GaussianBlur(prot[0].image, (0, 0), 3), photos[3],
               cv2.resize(prot[2].image, None, fx=0.5, fy=0.5)]
    best, d1, d2 = ph.best_two(queries)
    for q, b, a, c in zip(queries, best, d1, d2):
        hits = L._by_root(L._phash_hits(q, reg), reg)
        if c > a:     # with a tie the margin is 0 and nothing links, whichever comes first
            assert hits[0][0] == prot[b].image_id
        assert L._score(hits, True) == pytest.approx((c - a) / 128)


def _fake(neg_cal, neg_test, src):
    """src: list of (group, correct, margin bits)."""
    neg = {"meta": [], "best": [], "d1": [], "d2": []}
    for split, ms in (("cal", neg_cal), ("test", neg_test)):
        for k, m in enumerate(ms):
            neg["meta"].append({"split": split, "kind": "ai" if k % 2 else "plain", "j": len(neg["best"]) // 2})
            neg["best"].append(0)
            neg["d1"].append(100)
            neg["d2"].append(100 + m)
    s = {"meta": [], "best": [], "d1": [], "d2": [], "index": [5, 6]}
    for j, (g, ok, m) in enumerate(src):
        s["meta"].append({"group": g, "post": "none", "j": j % 2})
        s["best"].append(s["index"][j % 2] if ok else 9)
        s["d1"].append(50)
        s["d2"].append(50 + m)
    return s, neg


def test_analyze_picks_one_above_the_highest_calibration_negative():
    src, neg = _fake([3, 10, 25, 7], [26, 30, 2, 1],
                     [("sd15@0.5", True, 40), ("sd15@0.5", True, 26), ("sd15@0.5", False, 60),
                      ("untouched", True, 18)])
    A = C.analyze(src, neg, bits=(17, 30))
    assert A["max_cal_bits"] == 25 and A["chosen_bits"] == 26
    r = A["rows"]
    assert r[26]["cal_false"] == 0 and r[26]["test_false"] == 2 and r[17]["test_false"] == 2
    assert r[17]["cal_false"] == 1 and r[30]["test_false"] == 1
    assert r[26]["linked"] == {"sd15@0.5": 2, "untouched": 0}
    assert r[17]["linked"] == {"sd15@0.5": 2, "untouched": 1}
    assert A["top1"] == {"sd15@0.5": 2, "untouched": 1}
    md = C.report_md(A, {"date": "d", "gpu": "g", "cost": "c", "setup_lines": ["x"]})
    assert "**(new default)**" in md and "(old default)" in md


def test_upper_bound():
    assert C.upper95(0, 4000) == pytest.approx(3 / 4000, rel=0.01)   # rule of three
    assert 1 / 4000 < C.upper95(1, 4000) < 6 / 4000


def test_jobs_layout():
    s = C.source_jobs()
    assert len(s) == len(C.EDITS) * 2 * 3 * 60 + 3 * 60
    n = C.negative_jobs(12)
    assert len(n) == 24 and {j["kind"] for j in n} == {"ai", "plain"}
    assert {j["edit"][:2] for j in n if j["edit"]} == set(C.EDITS)


def test_default_matches_the_measurement():
    """PHASH_MARGIN_DEFAULT is the cut-off the latest committed measurement chose."""
    import glob
    import json
    runs = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "docs", "results", "*-phash-cutoff.json")))
    if not runs:
        pytest.skip("no measurement committed")
    chosen = json.load(open(runs[-1]))["analysis"]["chosen_bits"]
    assert L.PHASH_MARGIN_DEFAULT == pytest.approx(chosen / 128)
