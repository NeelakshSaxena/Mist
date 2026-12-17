"""Key hardening: encrypted keyring, epochs (rotate / revoke), signed key epoch in
records, and the check that a valid mark sits on the picture it was registered for."""
import json
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mist2 import finder, pipeline, registry as R  # noqa: E402
from src.mist2 import watermark as W  # noqa: E402
from src.mist2.veil import keystore as KS  # noqa: E402

PW = b"correct horse battery staple"


@pytest.fixture(scope="module")
def photos():
    from skimage import data
    return {n: np.ascontiguousarray(cv2.resize(getattr(data, n)()[:, :, ::-1], (512, 512)))
            for n in ("astronaut", "coffee", "chelsea", "rocket")}


def _decode(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), 1)


def _jpeg(i, q):
    return cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


# ── keyring file ─────────────────────────────────────────────────────────────
def test_keyring_roundtrip_and_wrong_passphrase(tmp_path):
    ring = KS.Keyring.generate()
    ring.rotate()
    p = str(tmp_path / "embed.keyring")
    ring.save(p, PW)
    assert oct(os.stat(p).st_mode & 0o777) == "0o600"
    raw = open(p).read()
    assert ring.active.key.hex() not in raw and ring.get(0).key.hex() not in raw
    back = KS.Keyring.load(p, PW)
    assert [e.key for e in back.epochs] == [e.key for e in ring.epochs]
    assert back.active.epoch == 1 and back.get(0).status == KS.RETIRED
    with pytest.raises(ValueError, match="wrong passphrase"):
        KS.Keyring.load(p, b"nope")
    with pytest.raises(ValueError, match="passphrase is needed"):
        KS.Keyring.load(p, None)
    with pytest.raises(FileExistsError):
        ring.save(p, PW)                       # never overwrites by accident


def test_editing_the_readable_part_breaks_the_file(tmp_path):
    """Someone who can write the file cannot quietly un-revoke a leaked epoch."""
    ring = KS.Keyring.generate()
    ring.revoke(0, "leaked")
    p = str(tmp_path / "k")
    ring.save(p, PW)
    d = json.load(open(p))
    d["epochs"][0]["status"] = "active"
    json.dump(d, open(p, "w"))
    with pytest.raises(ValueError):
        KS.Keyring.load(p, PW)


def test_owner_key_file(tmp_path):
    priv, pub = R.generate_owner_keys()
    p = str(tmp_path / "owner.key.enc")
    KS.save_owner(p, R.priv_to_bytes(priv), PW)
    assert R.priv_to_bytes(priv).hex() not in open(p).read()
    assert KS.load_owner(p, PW) == R.priv_to_bytes(priv)
    with pytest.raises(ValueError):
        KS.load_owner(p, b"wrong")


def test_revoke_active_starts_new_epoch():
    ring = KS.Keyring.generate()
    new = ring.revoke(0, "laptop stolen")
    assert new.epoch == 1 and ring.active.epoch == 1
    assert ring.get(0).status == KS.REVOKED and ring.get(0).reason == "laptop stolen"
    assert KS.key_id(ring.get(0).key) == ring.public()[0]["key_id"]


# ── verification with epochs ─────────────────────────────────────────────────
def test_old_raw_key_photos_still_verify(photos):
    """Photos marked with the old embed.key keep verifying after migration (epoch 0)."""
    old_key = os.urandom(32)
    owner, _ = R.generate_owner_keys()
    reg = R.Registry()
    r = pipeline.protect(photos["coffee"], old_key, owner, reg)
    assert "wm_epoch" not in r.record.body                 # byte-for-byte old record
    ring = KS.Keyring.from_legacy(old_key)
    v = pipeline.verify(_jpeg(_decode(r.published_bytes), 75), ring, reg)
    assert v["verdict"] == "verified" and v["key_epoch"] == 0


def test_rotate_then_revoke(photos):
    ring = KS.Keyring.generate()
    owner, _ = R.generate_owner_keys()
    reg = R.Registry()
    a = pipeline.protect(photos["astronaut"], ring, owner, reg)
    ring.rotate()
    b = pipeline.protect(photos["coffee"], ring, owner, reg)
    assert a.record.body["wm_epoch"] == 0 and b.record.body["wm_epoch"] == 1
    va = pipeline.verify(_decode(a.published_bytes), ring, reg)
    vb = pipeline.verify(_decode(b.published_bytes), ring, reg)
    assert (va["verdict"], va["key_epoch"], va["key_status"]) == ("verified", 0, "retired")
    assert (vb["verdict"], vb["key_epoch"]) == ("verified", 1)
    assert va["signature_valid"] and va["matches_registered_image"]

    ring.revoke(0, "leaked")
    va = pipeline.verify(_decode(a.published_bytes), ring, reg)
    assert va["verdict"] == "key_revoked" and va["matches_registered_image"]
    assert pipeline.verify(_decode(b.published_bytes), ring, reg)["verdict"] == "verified"


def test_stolen_key_forgery_on_another_picture_is_caught(photos):
    """A thief with the key stamps the owner's image ID onto an unrelated photo.
    The mark verifies, but the photo is not the registered one."""
    ring = KS.Keyring.generate()
    owner, _ = R.generate_owner_keys()
    reg = R.Registry()
    a = pipeline.protect(photos["astronaut"], ring, owner, reg)
    stolen = ring.active.key
    forged = W.embed(photos["rocket"], stolen, a.image_id, 1.5)
    v = pipeline.verify(_jpeg(forged, 90), ring, reg)
    assert v["watermark_verified"] and v["image_id"] == a.image_id
    assert v["verdict"] == "mark_on_other_image" and v["matches_registered_image"] is False
    assert v["fingerprint_distance"] > finder.BIND_MAX


def test_mark_copied_from_retired_epoch_is_caught(photos):
    """A leaked old key is used to stamp an ID that was registered under a newer epoch."""
    ring = KS.Keyring.generate()
    owner, _ = R.generate_owner_keys()
    reg = R.Registry()
    old = ring.active.key
    ring.rotate()
    b = pipeline.protect(photos["chelsea"], ring, owner, reg)       # epoch 1
    forged = W.embed(photos["chelsea"], old, b.image_id, 1.5)       # same picture, old key
    v = pipeline.verify(forged, ring, reg)
    assert v["key_epoch"] == 0 and v["record_key_epoch"] == 1
    assert v["verdict"] == "wrong_key_epoch"


def test_ordinary_edits_keep_the_binding(photos):
    """Edits that keep the mark readable stay well inside the binding limit.
    (Measured on 15 distinct photos x 9 edits: at most 44 of 256 bits after a
    +30 brightness change; unrelated photos were 88 or more apart.)"""
    ring = KS.Keyring.generate()
    owner, _ = R.generate_owner_keys()
    reg = R.Registry()
    for name, img in photos.items():
        p = _decode(pipeline.protect(img, ring, owner, reg).published_bytes)
        for edited in (_jpeg(p, 60), cv2.resize(p, (300, 300), interpolation=cv2.INTER_AREA),
                       p[:, ::-1].copy(), np.clip(p.astype(int) + 30, 0, 255).astype(np.uint8)):
            v = pipeline.verify(edited, ring, reg)
            assert v["verdict"] == "verified", (name, v)


def test_cli_encrypted_init_rotate_revoke_and_migrate(tmp_path, monkeypatch, capsys, photos):
    from src.mist2 import cli
    monkeypatch.setenv("MIST_PASSPHRASE", PW.decode())
    monkeypatch.setattr(cli, "_PASS", None)
    src = str(tmp_path / "a.png")
    cv2.imwrite(src, photos["astronaut"])

    # new folder: encrypted by default
    d = str(tmp_path / "new")
    cli.main(["init", "--dir", d])
    assert sorted(os.listdir(d)) == ["embed.keyring", "owner.key.enc"]
    cli.main(["protect", src, str(tmp_path / "a_p.png"), "--dir", d])
    capsys.readouterr()
    cli.main(["verify", str(tmp_path / "a_p.png"), "--dir", d])
    assert json.loads(capsys.readouterr().out)["verdict"] == "verified"
    cli.main(["keys", "revoke", "--epoch", "0", "--reason", "test", "--dir", d])
    capsys.readouterr()
    cli.main(["verify", str(tmp_path / "a_p.png"), "--dir", d])
    assert json.loads(capsys.readouterr().out)["verdict"] == "key_revoked"
    cli.main(["keys", "list", "--dir", d])
    eps = json.loads(capsys.readouterr().out)["epochs"]
    assert [e["status"] for e in eps] == ["revoked", "active"]

    # old folder with raw key files: migrate, old photo keeps verifying
    d2 = str(tmp_path / "old")
    cli.main(["init", "--dir", d2, "--unencrypted"])
    cli.main(["protect", src, str(tmp_path / "b_p.png"), "--dir", d2])
    cli.main(["keys", "encrypt", "--dir", d2])
    assert sorted(os.listdir(d2)) == ["embed.keyring", "owner.key.enc", "registry.db"]
    capsys.readouterr()
    cli.main(["verify", str(tmp_path / "b_p.png"), "--dir", d2])
    assert json.loads(capsys.readouterr().out)["verdict"] == "verified"
    cli.main(["keys", "rotate", "--dir", d2])
    cli.main(["protect", src, str(tmp_path / "c_p.png"), "--dir", d2])
    capsys.readouterr()
    cli.main(["verify", str(tmp_path / "c_p.png"), "--dir", d2])
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "verified" and out["key_epoch"] == 1
