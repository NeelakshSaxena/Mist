"""pytest tests/test_e2e.py - the end-to-end test's edits, plan and analysis (CPU only)."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import eval_e2e as E  # noqa: E402
from src.mist2 import pipeline, registry as R  # noqa: E402


@pytest.fixture(scope="module")
def photos():
    from skimage import data
    return [np.ascontiguousarray(cv2.resize(f()[:, :, ::-1], (512, 512), interpolation=cv2.INTER_AREA))
            for f in (data.astronaut, data.coffee, data.chelsea)]


def test_every_edit_gives_a_colour_image(photos):
    for name, f in E.EDITS.items():
        out = f(photos[0])
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3, name
        assert min(out.shape[:2]) >= 200, name
    assert not np.array_equal(E.EDITS["mirror"](photos[0]), photos[0])


def test_plan_layout():
    qs = E.queries()
    assert len(qs) == E.N_SOURCES * len(E.CONDS) + 2 * E.N_NEG
    neg = [c for who, _, c in qs if who == "neg"]
    assert sum(c.startswith("ai_") for c in neg) == E.N_NEG
    ai = E.ai_jobs()
    assert len(ai) == E.N_SOURCES * len(E.AI_CONDS) + E.N_NEG
    need = {(who, j, E.ai_name(c)) for who, j, c, _ in ai}
    assert {q for q in qs if q[2].startswith("ai_")} == need


def test_analyze_counts():
    qs = [("src", 0, "as_is"), ("src", 1, "as_is"), ("src", 0, "mirror"), ("neg", 0, "as_is"),
          ("neg", 0, "ai_sd15@0.5")]
    hit = lambda src, proven: {"found": True, "proven": proven, "route": "stamp", "source": src,  # noqa: E731
                               "score": 1.0, "s": 0.5}
    miss = {"found": False, "proven": False, "route": None, "source": None, "score": None, "s": 0.4}
    res = {"small": [hit(10, True), hit(10, False), miss, miss, hit(11, False)]}
    A = E.analyze(qs, res, [10, 11])
    assert A["sources"]["small"]["as_is"] == {"proven": 1, "linked": 0, "wrong": 1, "missed": 0, "n": 2}
    assert A["sources"]["small"]["mirror"]["missed"] == 1
    n = A["negatives"]["small"]
    assert n["queries"] == 2 and n["wrong"] == 1 and n["wrong_ai"] == 1 and n["wrong_everyday"] == 0
    md = E.report_md(A, {"date": "d", "open_s": {"small": 1.0}, "setup_lines": [], "cost": "c"})
    assert "| as_is | 1 / 0 / 1 / 0 |" in md


def test_protect_then_trace(photos):
    """The real code path on a tiny registry: a protected photo shared as JPEG is proven."""
    owner = R.priv_from_bytes(b"\x01" * 32)
    reg = R.Registry(":memory:")
    prot = [pipeline.protect(p, E.KEY, owner, reg) for p in photos[:2]]
    r = E.trace_one(E.EDITS["messenger_0.75x_jpeg60"](prot[0].image), reg)
    assert r["found"] and r["proven"] and r["source"] == prot[0].image_id
    assert not E.trace_one(photos[2], reg)["found"]
