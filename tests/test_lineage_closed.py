"""Analysis code of scripts/eval_lineage_closed.py (no GPU, no models)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import eval_lineage_closed as C  # noqa: E402


def _fake(n_reg=40, seed=0, good=("ctrl_lab16",)):
    """Sources where only the methods in `good` find the true photo; others are noise."""
    rng = np.random.default_rng(seed)
    src_jobs = C.source_jobs(smoke=True)
    neg_jobs = C.negative_jobs(smoke=True)

    def meta(jobs):
        out = []
        for jb in jobs:
            ed, s, p = jb["edit"] if jb["edit"] else (None, None, None)
            out.append({"cond": f"{ed}@{s}/{p}" if s else "untouched", "model": ed, "strength": s,
                        "group": f"{ed}@{s}" if s else None, "post": jb["post"], "j": jb["j"],
                        "split": jb["split"], "kind": jb["kind"]})
        return out

    ms, mn = meta(src_jobs), meta(neg_jobs)
    index = [5 + j for j in range(C.SMOKE["sources"])]
    ss = {m: rng.normal(0, 0.05, (len(ms), n_reg)).astype(np.float16) for m in C.BASE}
    sn = {m: rng.normal(0, 0.05, (len(mn), n_reg)).astype(np.float16) for m in C.BASE}
    for r, m in enumerate(ms):
        for k in good:
            ss[k][r, index[m["j"]]] = 0.9
    return {"meta": ms, "scores": ss, "index": index}, {"meta": mn, "scores": sn}


def test_jobs_layout():
    s = C.source_jobs()
    assert len(s) == 60 * len(C.EDITORS) * 2 * 2 * 3
    assert {j["split"] for j in s} == {"dev", "test"}
    assert all(j["seed"] == C.SRC_SEED + j["j"] for j in s)
    n = C.negative_jobs()
    assert len(n) == 2 * (C.N_CAL + C.N_TEST)
    assert sum(j["split"] == "cal" for j in n) == 2 * C.N_CAL
    eds = {j["edit"][0] for j in n if j["edit"]}
    assert eds == set(C.EDITORS)


def test_clean_caption_drops_style_words():
    assert C.clean_caption("an oil painting of a cat sitting on a chair") == "a cat sitting on a chair"
    assert "painting" not in C.clean_caption("a painting of a red boat on a lake, impressionist style")
    assert C.clean_caption("painting") == "a scene"


def test_feature_helpers_shapes_and_norm():
    img = (np.arange(512 * 512 * 3) % 251).astype(np.uint8).reshape(512, 512, 3)
    e = C.edge_feats([img, img[::-1]])
    assert e.shape == (2, 32 * 32)
    assert np.allclose(np.linalg.norm(e.astype(np.float32), axis=1), 1, atol=1e-2)
    g = C.grid_feat(np.random.default_rng(0).random((512, 512)), 16)
    assert g.shape == (256,) and abs(g.mean()) < 1e-4


def test_analyze_picks_the_working_method_and_keeps_halves_apart():
    src, neg = _fake(good=("ctrl_lab16", "ip2p_dino_grid"))
    A = C.analyze(src, neg, search=True, max_k=2)
    ch = A["chosen"]
    assert set(ch["combo"]) <= {"ctrl_lab16", "ip2p_dino_grid"}
    n = len(src["meta"])
    assert ch["result"]["all"]["top1_total"] == n
    assert ch["result"]["dev"]["n_src"] + ch["result"]["test"]["n_src"] == n
    assert A["methods"]["phash"]["all"]["margin"]["top1_total"] < n // 4
    md = C.report_md(A, {"phase": "p", "date": "d", "gpu": "g", "setup": "s", "setup_lines": ["x"], "cost": "c"})
    assert "chosen rebuild fusion" in md and "| adopt |" in md


def test_chosen_scores_matches_fusion():
    src, _ = _fake()
    S = C.chosen_scores(src["scores"], ["ctrl_lab16"])
    assert (S.argmax(1) == np.array([src["index"][m["j"]] for m in src["meta"]])).all()
