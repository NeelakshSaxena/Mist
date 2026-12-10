"""Analysis code of scripts/eval_lineage_heavy.py (no GPU, no models)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import eval_lineage_heavy as H  # noqa: E402


def _fake(n_src=4, n_neg=6, n_reg=20, seed=0):
    rng = np.random.default_rng(seed)
    meta_s, meta_n = [], []
    for s in H.STRENGTHS:
        for j in range(n_src):
            meta_s.append({"cond": f"sd15@{s}/photo", "strength": s, "post": "none", "j": j,
                           "split": None, "kind": "ai", "model": "sd15", "group": f"sd15@{s}"})
    for j in range(n_neg):
        meta_n.append({"cond": "untouched", "strength": None, "post": "none", "j": j,
                       "split": "cal" if j % 2 == 0 else "test", "kind": "plain"})
    index = list(range(5, 5 + n_src))
    sc_s = {m: rng.normal(0, 0.05, (len(meta_s), n_reg)).astype(np.float16) for m in H.BASE}
    sc_n = {m: rng.normal(0, 0.05, (len(meta_n), n_reg)).astype(np.float16) for m in H.BASE}
    for r, m in enumerate(meta_s):          # the true source clearly on top for every method
        for k in H.BASE:
            sc_s[k][r, index[m["j"]]] = 0.9
    return {"meta": meta_s, "scores": sc_s, "index": index}, {"meta": meta_n, "scores": sc_n}


def test_decision_stats():
    S = np.array([[0.1, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], np.float32)
    arg, st = H.decision(S)
    assert list(arg) == [1, 0]
    assert np.allclose(st["top"], [0.5, 0.3])
    assert np.allclose(st["margin"], [0.3, 0.0])
    assert st["z"][0] > st["z"][1]


def test_analyze_links_true_sources_and_counts_false_links():
    src, neg = _fake()
    A = H.analyze(src, neg, "pilot", search=False)
    for m in ("phash", "inv", "all", "layout"):
        r = A["methods"][m]["top"]
        assert r["top1_total"] == 8
        assert r["linked_total"] == 8
        assert r["test_queries"] == 3 and r["test_false_links"] <= 3
    assert set(A["methods"]) >= set(H.BASE) | set(H.MAXOF) | set(H.FUSIONS)


def test_report_renders():
    src, neg = _fake()
    A = H.analyze(src, neg, "pilot", search=True)
    meta = {"date": "d", "gpu": "g", "setup": "s", "setup_lines": ["x"], "cost": "c",
            }
    md = H.report_md(A, meta, "pilot")
    assert "| all" in md and "Best combinations" in md


def test_views_and_lab_grid():
    img = (np.arange(512 * 512 * 3) % 251).astype(np.uint8).reshape(512, 512, 3)
    for v in H.VIEWS:
        assert H.view(img, *v).shape == (512, 512, 3)
    g = H.lab_grid(img, 16)
    assert g.shape == (16 * 16 * 3,) and np.isfinite(g).all()
