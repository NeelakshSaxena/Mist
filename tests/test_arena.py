"""MIST-ARENA v0 harness tests (CPU, a few seconds)."""
import json
import math
import time

import numpy as np
import pytest

from src.mist2 import fingerprint as FP
from src.mist2.arena import data, report, results, stats, suites
from src.mist2.arena.__main__ import main as arena_main
from src.mist2.arena.transforms import TRANSFORMS


# ── statistics ───────────────────────────────────────────────────────────────
def test_wilson_known_values():
    # reference values computed by hand from the Wilson formula, z = 1.96
    lo, hi = stats.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    lo, hi = stats.wilson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-3)


def test_exact_interval_edges():
    lo, hi = stats.clopper_pearson(0, 30)
    assert lo == 0 and hi == pytest.approx(1 - 0.025 ** (1 / 30), rel=1e-6)
    lo, hi = stats.clopper_pearson(30, 30)
    assert hi == 1 and lo == pytest.approx(0.025 ** (1 / 30), rel=1e-6)
    assert stats.rule_of_three(300) == pytest.approx(0.01)
    assert stats.zero_upper(300) == pytest.approx(0.00994, abs=1e-4)


def test_cluster_interval_wider_than_iid_when_groups_correlate():
    # 6 groups of 10 identical outcomes: effectively 6 trials, not 60
    succ = [1] * 30 + [0] * 30
    groups = [g for g in range(6) for _ in range(10)]
    lo_c, hi_c = stats.cluster_bootstrap_rate(succ, groups)
    lo_w, hi_w = stats.wilson(30, 60)
    assert hi_c - lo_c > 1.5 * (hi_w - lo_w)


def test_paired_bootstrap_sign_and_nan():
    a = [0.5, 0.6, 0.7, np.nan, 0.4]
    b = [0.2, 0.3, 0.3, 0.9, 0.1]
    d = stats.paired_bootstrap(a, b)
    assert d["n"] == 4 and d["mean"] < 0 and d["ci"][1] < 0


def test_rate_reports_group_bound_for_all_or_nothing():
    c = stats.rate(0, 12, [0] * 12, [g for g in range(3) for _ in range(4)])
    assert c["n_groups"] == 3 and c["upper95_zero"] == pytest.approx(1 - 0.05 ** (1 / 3))
    c = stats.rate(12, 12, [1] * 12, list(range(12)))
    assert c["lower95_all"] == pytest.approx(0.05 ** (1 / 12))


# ── data ─────────────────────────────────────────────────────────────────────
def test_bundled_manifest_is_deterministic_and_licensed():
    a, b = data.bundled(n_crops=2, size=64), data.bundled(n_crops=2, size=64)
    ma, mb = a.manifest(), b.manifest()
    assert ma["sha256"] == mb["sha256"]
    assert len(ma["items"]) == 12 and len(a.groups()) == 6
    assert all(i["licence"] and i["licence"] != "unknown" for i in ma["items"])
    assert all(len(i["sha256"]) == 64 for i in ma["items"])


def test_split_is_group_disjoint_stable_and_complete():
    ds = data.bundled(n_crops=3, size=64)
    s1 = data.split(ds, {"a": 0.5, "b": 0.5}, seed=3)
    s2 = data.split(ds, {"a": 0.5, "b": 0.5}, seed=3)
    assert set(s1["a"].groups()).isdisjoint(s1["b"].groups())
    assert {i.id for i in s1["a"].items} == {i.id for i in s2["a"].items}
    assert len(s1["a"].items) + len(s1["b"].items) == len(ds.items)
    # adding groups never moves existing ones
    small = ds.subset([i.id for i in ds.items if i.group != "rocket"])
    s3 = data.split(small, {"a": 0.5, "b": 0.5}, seed=3)
    assert set(s3["a"].groups()) == set(s1["a"].groups()) - {"rocket"}


def test_folder_manifest_hashes_file_bytes(tmp_path):
    import cv2
    for person in ("p1", "p2"):
        (tmp_path / person).mkdir()
        for k in range(2):
            cv2.imwrite(str(tmp_path / person / f"{k}.png"), np.full((32, 32, 3), 40 * k, np.uint8))
    ds = data.from_folder(str(tmp_path), licence="test", group_by="dir")
    assert ds.groups() == ["p1", "p2"]
    import hashlib
    it = [i for i in ds.items if i.id.endswith("p1/0.png") or i.id == "p1/0.png"][0]
    assert it.sha256 == hashlib.sha256((tmp_path / "p1" / "0.png").read_bytes()).hexdigest()


# ── results ──────────────────────────────────────────────────────────────────
def test_config_hash_is_order_independent():
    assert results.config_hash({"a": 1, "b": [1, 2]}) == results.config_hash({"b": [1, 2], "a": 1})
    assert results.config_hash({"a": 1}) != results.config_hash({"a": 2})


def test_transforms_are_deterministic():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    for name, (_, fn) in TRANSFORMS.items():
        assert np.array_equal(fn(img), fn(img)), name


# ── suites end to end ────────────────────────────────────────────────────────
def test_tiny_cli_run_writes_complete_results(tmp_path):
    assert arena_main(["run", "--tiny", "--transforms", "none", "jpeg90", "--out", str(tmp_path)]) == 0
    files = sorted(p.name for p in tmp_path.iterdir())
    assert any(f.startswith("watermark-") and f.endswith(".json") for f in files)
    assert any(f.startswith("finder-") and f.endswith(".md") for f in files)
    res = json.loads(next(tmp_path.glob("watermark-*[0-9a-f].json")).read_text())
    assert res["format"] == "mist.arena.result/1" and res["status"] == "experimental"
    for k in ("config_hash", "seeds", "environment", "dataset", "metrics", "seconds"):
        assert k in res
    assert res["dataset"]["manifest_sha256"] == json.loads(
        next(tmp_path.glob("watermark-*.manifest.json")).read_text())["sha256"]
    none = res["metrics"]["rows"][0]
    assert none["transform"] == "none" and none["correct_id"]["k"] == none["correct_id"]["n"]
    assert none["false_verify_unmarked"]["k"] == 0


def test_finder_suite_keeps_registered_and_unregistered_apart():
    ds = data.bundled(n_crops=1, size=256)
    res, _ = suites.finder(ds, ["none"], seed=0)
    assert set(res["dataset"]["registered_groups"]).isdisjoint(res["dataset"]["unregistered_groups"])
    row = res["metrics"]["rows"][0]
    assert row["found"]["k"] == row["found"]["n"] > 0
    assert row["unregistered_false_verify"]["k"] == 0
    assert "| none |" in report.finder_md(res)


# ── HashIndex: loading used to be quadratic ─────────────────────────────────
def test_hashindex_bulk_add_is_linear_and_correct():
    rng = np.random.default_rng(0)
    # 80,000 rows = about 1,500 registered images at 52 views each. Measured on a
    # 4-core x86 machine: old np.vstack version 23.5 s, this version 0.06 s.
    hs = [rng.integers(0, 256, FP.HASH_BYTES, dtype=np.uint8).tobytes() for _ in range(80000)]
    idx = FP.HashIndex()
    t = time.time()
    for k, h in enumerate(hs):
        idx.add(k, h)
    assert time.time() - t < 3.0
    assert len(idx) == 80000
    assert idx.search(hs[12345], 0) == [(12345, 0)]
    assert FP.HashIndex().search(hs[0]) == []
