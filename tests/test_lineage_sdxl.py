"""Analysis code of scripts/eval_lineage_sdxl.py (no GPU, no models)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import eval_lineage_sdxl as X  # noqa: E402


def _meta(jobs):
    out = []
    for jb in jobs:
        ed, s, p = jb["edit"] if jb["edit"] else (None, None, None)
        out.append({"cond": f"{ed}@{s}/{p}" if s else "untouched", "model": ed, "strength": s,
                    "group": f"{ed}@{s}" if s else None, "post": jb["post"], "j": jb["j"],
                    "split": jb["split"], "kind": jb["kind"]})
    return out


def _fake(n_reg=40, seed=0, good=("xlt699",), only=None):
    """Sources where only the methods in `good` find the true photo (on edits by `only`)."""
    rng = np.random.default_rng(seed)
    ms, mn = _meta(X.source_jobs(smoke=True)), _meta(X.negative_jobs(smoke=True))
    index = [5 + j for j in range(X.SMOKE["sources"])]
    ss = {m: rng.normal(0, 0.05, (len(ms), n_reg)).astype(np.float16) for m in X.BASE}
    sn = {m: rng.normal(0, 0.05, (len(mn), n_reg)).astype(np.float16) for m in X.BASE}
    for r, m in enumerate(ms):
        if only and m["model"] != only:
            continue
        for k in good:
            ss[k][r, index[m["j"]]] = 0.9
    return {"meta": ms, "scores": ss, "index": index}, {"meta": mn, "scores": sn}


def test_jobs_match_the_heavy_test():
    s = X.source_jobs()
    assert len(s) == 60 * 2 * 2 * 2 * 3
    assert {j["edit"][0] for j in s} == {"sd15", "sdxl-turbo"}
    assert all(j["seed"] == X.SRC_SEED + j["j"] for j in s)
    n = X.negative_jobs()
    assert len(n) == 2 * (X.N_CAL + X.N_TEST)
    assert {j["edit"][0] for j in n if j["edit"]} == {"sd15", "sdxl-turbo"}


def test_grid_hits_every_level():
    assert all(t in X.XL_GRID for t in X.XL_LEVELS)
    assert X.XL_GRID[-1] == max(X.XL_LEVELS)
    for p in X.INVERTERS:
        assert X.SPECS[f"{p}699"] == (f"{p}699", "xl_lat")


def test_family_max_takes_the_better_family():
    src, neg = _fake(good=tuple(f"xlt{t}{h}" for t in X.XL_LEVELS for h in ("", "_hp")), only="sdxl-turbo")
    for r, m in enumerate(src["meta"]):
        if m["model"] == "sd15":
            for k in ("inv481", "inv681", "inv881", "lab8", "lab16"):
                src["scores"][k][r, src["index"][m["j"]]] = 0.9
    A = X.analyze(src, neg, search=False)
    n = len(src["meta"])
    fam = A["methods"]["family_max_t"]["all"]["z"]["top1_total"]
    adopt = A["methods"]["adopt"]["all"]["margin"]["top1_total"]
    assert adopt <= n // 2 + 2 and fam == n


def test_analyze_search_and_report():
    src, neg = _fake(good=("xlb499", "xlb699", "xlb899"))
    A = X.analyze(src, neg, search=True, max_k=2)
    assert any(p.startswith("xlb") for p in A["chosen"]["combo"])
    n = len(src["meta"])
    assert A["chosen"]["result"]["all"]["top1_total"] == n
    assert A["chosen"]["result"]["dev"]["n_src"] + A["chosen"]["result"]["test"]["n_src"] == n
    md = X.report_md(A, {"phase": "p", "date": "d", "gpu": "g", "setup": "s", "setup_lines": ["x"], "cost": "c"})
    assert "| adopt |" in md and "**chosen**" in md and "family_max_t" in md
