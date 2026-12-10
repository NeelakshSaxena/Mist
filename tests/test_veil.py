"""pytest tests/test_veil.py - VEIL v2: canonical JSON, transparency tree, hybrid
post-quantum keys, key rotation/revocation, checkpoints, manifests, timestamps.
CPU only; needs cryptography>=48 for ML-DSA (skipped otherwise)."""
import base64
import copy
import hashlib
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import pipeline, registry as R  # noqa: E402
from src.mist2.veil import jcs, tlog as T  # noqa: E402
from src.mist2.veil import keys as K  # noqa: E402
from src.mist2.veil import manifest as M  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "rfc3161")
needs_pq = pytest.mark.skipif(K._mldsa is None, reason="ML-DSA backend not available")


# ── RFC 8785 ────────────────────────────────────────────────────────────────
def test_jcs_sorting_follows_utf16_code_units():
    # RFC 8785 section 3.2.3 example
    keys = ["€", "\r", "דּ", "1", "\U0001F600", "\u0080", "ö"]
    out = jcs.canonicalize({k: 0 for k in keys}).decode()
    order = [json.loads("[" + p.split(":")[0] + "]")[0] for p in out[1:-1].split(",")]
    assert order == ["\r", "1", "\u0080", "ö", "€", "\U0001F600", "דּ"]


def test_jcs_strings_and_literals():
    assert jcs.canonicalize({"b": [True, None, -3], "a": "x\n\u000f\"\\é"}) == \
        '{"a":"x\\n\\u000f\\"\\\\é","b":[true,null,-3]}'.encode()


def test_jcs_rejects_floats_and_unsafe_ints():
    with pytest.raises(TypeError):
        jcs.canonicalize({"x": 1.5})
    with pytest.raises(ValueError):
        jcs.canonicalize({"x": 2 ** 53})


# ── RFC 6962 tree ───────────────────────────────────────────────────────────
CT_LEAVES = ["", "00", "10", "2021", "3031", "40414243", "5051525354555657",
             "606162636465666768696a6b6c6d6e6f"]
CT_ROOTS = [
    "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
    "fac54203e7cc696cf0dfcb42c92a1d9dbaf70ad9e621f4bd8d98662f00e3c125",
    "aeb6bcfe274b70a14fb067a5e5578264db0fa9b51af5e0ba159158f329e06e77",
    "d37ee418976dd95753c1c73862b9398fa2a2cf9b4ff0fdfe8b30cd95209614b7",
    "4e3bbb1f7b478dcfe71fb631631519a3bca12c9aefca1612bfce4c13a86264d4",
    "76e67dadbcdf1e10e1b74ddc608abd2f98dfb16fbce75277b5232a127f2087ef",
    "ddb89be403809e325750d3d263cd78929c2942b7942a34b77e122c9594a74c8c",
    "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328",
]


def test_tree_matches_certificate_transparency_vectors():
    lh = [T.leaf_hash(bytes.fromhex(x)) for x in CT_LEAVES]
    assert T.root([]).hex() == hashlib.sha256(b"").hexdigest()
    for n in range(1, 9):
        assert T.root(lh[:n]).hex() == CT_ROOTS[n - 1]


def _leaves(n):
    return [T.leaf_hash(hashlib.sha256(str(i).encode()).digest()) for i in range(n)]


def test_every_inclusion_proof_verifies_and_tampering_fails():
    for n in range(1, 34):
        lh = _leaves(n)
        r = T.root(lh)
        for i in range(n):
            p = T.inclusion_proof(i, lh)
            assert T.verify_inclusion(lh[i], i, n, p, r)
            assert not T.verify_inclusion(lh[(i + 1) % n], i, n, p, r) or n == 1
            if p:
                bad = list(p)
                bad[0] = bytes(32)
                assert not T.verify_inclusion(lh[i], i, n, bad, r)
        assert not T.verify_inclusion(lh[0], n, n, [], r)


def test_every_consistency_proof_verifies_and_tampering_fails():
    big = _leaves(33)
    for n in range(1, 34):
        for m in range(1, n + 1):
            p = T.consistency_proof(m, big[:n])
            r_m, r_n = T.root(big[:m]), T.root(big[:n])
            assert T.verify_consistency(m, n, r_m, r_n, p)
            if m < n:
                assert not T.verify_consistency(m, n, bytes(32), r_n, p)
                assert not T.verify_consistency(m, n, r_m, bytes(32), p)


# ── hybrid keys ─────────────────────────────────────────────────────────────
@needs_pq
def test_hybrid_signature_needs_both_halves():
    k = K.HybridPrivateKey.generate()
    s = k.sign("record", b"data")
    assert k.public.verify("record", b"data", s)
    assert not k.public.verify("record", b"datA", s)
    assert not k.public.verify("checkpoint", b"data", s)          # domain separated
    for alg in (K.ED, K.ML):
        t = dict(s)
        b = bytearray(bytes.fromhex(t[alg]))
        b[5] ^= 1
        t[alg] = b.hex()
        assert not k.public.verify("record", b"data", t)          # either half breaks it
        assert not k.public.verify("record", b"data", {alg: s[alg]})
    other = K.HybridPrivateKey.generate().sign("record", b"data")
    assert not k.public.verify("record", b"data", {K.ED: s[K.ED], K.ML: other[K.ML]})


@needs_pq
def test_key_file_is_encrypted_and_roundtrips(tmp_path):
    k = K.HybridPrivateKey.generate()
    p = str(tmp_path / "owner_v2.key")
    k.save(p, b"correct horse")
    raw = open(p).read()
    assert k.secret_bytes().hex() not in raw
    assert oct(os.stat(p).st_mode & 0o777) == "0o600"
    assert K.HybridPrivateKey.load(p, b"correct horse").key_id == k.key_id
    with pytest.raises(ValueError):
        K.HybridPrivateKey.load(p, b"wrong")
    with pytest.raises(FileExistsError):
        k.save(p, b"x")                                           # never overwrites


# ── registry v2 ─────────────────────────────────────────────────────────────
def _img(seed):
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8), (256, 256),
                      interpolation=cv2.INTER_CUBIC)
    return np.clip(base.astype(int) + rng.integers(-20, 20, base.shape), 0, 255).astype(np.uint8)


def _reg(reg, img, owner, extra=None):
    raw = cv2.imencode(".png", img)[1].tobytes()
    return reg.register(img, raw, owner, reg.new_image_id(), extra=extra)


def test_v1_registry_unchanged_and_backfilled_in_order(tmp_path):
    db = str(tmp_path / "v1.db")
    reg = R.Registry(db)
    owner, _ = R.generate_owner_keys()
    recs = [_reg(reg, _img(i), owner) for i in range(5)]
    root_v1 = reg.merkle_root()
    # make it look like a registry written before the tree existed
    reg.db.execute("DELETE FROM tlog"); reg.db.commit(); reg.db.close()
    reg = R.Registry(db)
    assert reg.merkle_root() == root_v1                       # legacy value untouched
    assert reg.tree_size() == 5
    assert [reg.inclusion_proof(r.image_id)["leaf_index"] for r in recs] == list(range(5))
    assert reg.verify_all()["ok"]
    assert all(R.Registry.verify_signature(r) for r in recs)


@needs_pq
def test_mixed_v1_v2_log_verifies_and_tampering_is_caught(tmp_path):
    db = str(tmp_path / "mix.db")
    reg = R.Registry(db)
    v1owner, _ = R.generate_owner_keys()
    _reg(reg, _img(0), v1owner)
    hk = K.HybridPrivateKey.generate()
    with pytest.raises(ValueError):
        _reg(reg, _img(1), hk)                                 # key not added yet
    reg.add_key(hk)
    r2 = _reg(reg, _img(1), hk, extra={"derived_from": 5})
    assert r2.body["v"] == 2 and r2.body["key_id"] == hk.key_id
    assert reg.verify_record(r2) and not R.Registry.verify_signature(r2)
    assert reg.verify_all()["ok"]
    # tamper with the signed body
    row = reg.db.execute("SELECT seq, body FROM log WHERE image_id=?", (r2.image_id,)).fetchone()
    b = json.loads(row[1]); b["note"] = "edited"
    reg.db.execute("UPDATE log SET body=? WHERE seq=?", (json.dumps(b, sort_keys=True), row[0]))
    assert reg.verify_chain() == (False, row[0])
    reg.db.execute("UPDATE log SET body=? WHERE seq=?", (row[1], row[0]))
    # tamper with only the ML-DSA half of the signature
    sig = json.loads(reg.get(r2.image_id).signature)
    s = bytearray(bytes.fromhex(sig[K.ML])); s[0] ^= 1; sig[K.ML] = s.hex()
    reg.db.execute("UPDATE log SET signature=? WHERE seq=?",
                   (jcs.canonicalize(sig).decode(), row[0]))
    assert not reg.verify_chain()[0]


def test_tree_tampering_is_caught(tmp_path):
    reg = R.Registry(str(tmp_path / "t.db"))
    o, _ = R.generate_owner_keys()
    for i in range(4):
        _reg(reg, _img(i), o)
    good = reg.tlog_root()
    reg.db.execute("UPDATE tlog SET entry_hash=(SELECT entry_hash FROM tlog WHERE idx=2) "
                   "WHERE idx=1")                                # swap a leaf
    assert reg.verify_tlog() == (False, 1) and reg.tlog_root() != good


@needs_pq
def test_rotation_and_revocation(tmp_path):
    reg = R.Registry(str(tmp_path / "rot.db"))
    k1, k2 = K.HybridPrivateKey.generate(), K.HybridPrivateKey.generate()
    reg.add_key(k1)
    a = _reg(reg, _img(0), k1)
    reg.rotate_key(k1, k2)
    with pytest.raises(ValueError):
        _reg(reg, _img(1), k1)                                 # retired key refused
    b = _reg(reg, _img(2), k2)
    assert reg.verify_record(a) and reg.verify_record(b)     # old record stays valid
    assert reg.verify_all()["ok"]
    # k1 later found leaked from its first record on: revoke, signed by successor
    leak_idx = reg.inclusion_proof(a.image_id)["leaf_index"]
    reg.revoke_key(k1.key_id, k2, "key leaked", compromised_from_idx=leak_idx)
    assert not reg.verify_record(a) and reg.verify_record(b)
    assert reg.verify_keylog() == (True, None)
    with pytest.raises(ValueError):
        reg.revoke_key(k2.key_id, k1)                          # only the key or its successor


@needs_pq
def test_checkpoints_are_consistent_over_time(tmp_path):
    reg = R.Registry(str(tmp_path / "cp.db"))
    k = K.HybridPrivateKey.generate()
    reg.add_key(k)
    for i in range(3):
        _reg(reg, _img(i), k)
    c1 = reg.checkpoint(k)
    for i in range(3, 8):
        _reg(reg, _img(i), k)
    c2 = reg.checkpoint(k)
    m, n = c1["body"]["tree_size"], c2["body"]["tree_size"]
    proof = [bytes.fromhex(p) for p in reg.consistency_proof(m, n)]
    assert T.verify_consistency(m, n, bytes.fromhex(c1["body"]["root"]),
                                bytes.fromhex(c2["body"]["root"]), proof)
    assert k.public.verify("checkpoint", jcs.canonicalize(c2["body"]), c2["signature"])


# ── manifests ───────────────────────────────────────────────────────────────
@needs_pq
def test_manifest_verifies_offline_and_detects_tampering(tmp_path):
    reg = R.Registry(str(tmp_path / "m.db"))
    v1, _ = R.generate_owner_keys()
    old = _reg(reg, _img(0), v1)
    k = K.HybridPrivateKey.generate()
    reg.add_key(k)
    new = _reg(reg, _img(1), k)
    for i in range(2, 6):
        _reg(reg, _img(i), k)
    reg.checkpoint(k)
    for rec in (old, new):
        m = json.loads(json.dumps(M.export_manifest(reg, rec.image_id)))   # offline copy
        res = M.verify_manifest(m, trusted_key_ids={k.key_id})
        assert res["ok"], res
        assert M.verify_manifest(m, trusted_key_ids={"someone-else"})["ok"] is False
        for mutate in (
            lambda d: d["record"]["body"].__setitem__("note", "x"),
            lambda d: d["inclusion"].__setitem__("leaf_index", d["inclusion"]["leaf_index"] ^ 1),
            lambda d: d["checkpoint"]["body"].__setitem__("root", "00" * 32),
            lambda d: d["checkpoint"]["body"].__setitem__("tree_size", 99),
        ):
            t = copy.deepcopy(m)
            mutate(t)
            assert not M.verify_manifest(t)["ok"]
    assert M.verify_manifest(M.export_manifest(reg, new.image_id))["algorithms"] == \
        ["ed25519", "ml-dsa-65"]


@needs_pq
def test_manifest_reflects_revocation(tmp_path):
    reg = R.Registry(str(tmp_path / "rv.db"))
    k1, k2 = K.HybridPrivateKey.generate(), K.HybridPrivateKey.generate()
    reg.add_key(k1)
    a = _reg(reg, _img(0), k1)
    reg.rotate_key(k1, k2)
    reg.revoke_key(k1.key_id, k2, "leak", compromised_from_idx=0)
    reg.checkpoint(k2)
    res = M.verify_manifest(M.export_manifest(reg, a.image_id))
    assert res["record_signature"] and not res["key_valid_at_leaf"] and not res["ok"]


# ── RFC 3161 timestamps ─────────────────────────────────────────────────────
def test_real_tsa_token_verifies_and_wrong_message_fails():
    pytest.importorskip("rfc3161_client")
    from src.mist2.veil import anchor
    tok = open(os.path.join(FIX, "sigstage-hello-sha256.tsr"), "rb").read()
    chain = open(os.path.join(FIX, "sigstage-ts_chain.pem"), "rb").read()
    ok = anchor.verify_timestamp(tok, b"hello", chain)
    assert ok["ok"] and ok["gen_time"].startswith("2025-05-09")
    assert not anchor.verify_timestamp(tok, b"hellp", chain)["ok"]
    assert not anchor.verify_timestamp(tok[:-3], b"hello", chain)["ok"]


def test_timestamp_request_carries_only_the_digest():
    pytest.importorskip("rfc3161_client")
    from src.mist2.veil import anchor
    data = b"a checkpoint body"
    req = anchor.build_request(data)
    assert hashlib.sha256(data).digest() in req and data not in req


# ── end to end through the existing pipeline ────────────────────────────────
@needs_pq
def test_pipeline_protect_and_verify_with_hybrid_key():
    from skimage import data
    img = np.ascontiguousarray(cv2.resize(data.astronaut()[:, :, ::-1], (512, 512)))
    reg = R.Registry()
    k = K.HybridPrivateKey.generate()
    reg.add_key(k)
    res = pipeline.protect(img, b"embed-key-0123456789", k, reg)
    v = pipeline.verify(cv2.imdecode(np.frombuffer(res.published_bytes, np.uint8), 1),
                        b"embed-key-0123456789", reg)
    assert v["found"] and v["image_id"] == res.image_id and v["signature_valid"] is True
    assert res.record.body["v"] == 2


@needs_pq
def test_cli_hybrid_flow(tmp_path, monkeypatch, capsys):
    from skimage import data
    from src.mist2 import cli
    monkeypatch.setenv("MIST_PASSPHRASE", "test-passphrase")
    d, src, dst = str(tmp_path / "d"), str(tmp_path / "a.png"), str(tmp_path / "a_p.png")
    cv2.imwrite(src, cv2.resize(data.astronaut()[:, :, ::-1], (512, 512)))
    cli.main(["init", "--dir", d, "--hybrid"])
    cli.main(["protect", src, dst, "--dir", d])
    cli.main(["checkpoint", "--dir", d])
    iid = sqlite3.connect(os.path.join(d, "registry.db")).execute(
        "SELECT image_id FROM log").fetchone()[0]
    cli.main(["manifest", str(iid), str(tmp_path / "m.json"), "--dir", d])
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.main(["verify-manifest", str(tmp_path / "m.json")])
    assert e.value.code == 0 and '"ok": true' in capsys.readouterr().out
    cli.main(["audit", "--dir", d])
    assert '"ok": true' in capsys.readouterr().out
