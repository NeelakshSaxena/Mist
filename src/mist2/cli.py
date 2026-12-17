"""
python -m src.mist2.cli <command>

  init     --dir mistdata                      create encrypted watermark keyring + owner key
  keys     list|encrypt|rotate|revoke --dir mistdata
                                               manage watermark keys (see docs/KEYS.md)
  protect  IN OUT --dir mistdata [--cloak]     (cloak) + watermark + register
  verify   IMAGE  --dir mistdata               is this image ours? (signed proof)
  find     FOLDER_OR_URLFILE --dir mistdata    scan candidates for registered images
  audit    --dir mistdata                      verify log, key log and tree; print roots

VEIL v2 (hybrid Ed25519 + ML-DSA-65 keys, transparency tree, signed checkpoints):
  init --hybrid                                also create owner_v2.key (passphrase-encrypted)
  checkpoint --dir mistdata                    sign the current tree size and root
  anchor --tsa URL --dir mistdata              RFC 3161 timestamp for the latest checkpoint
  manifest IMAGE_ID OUT.json --dir mistdata    export an offline-verifiable proof
  verify-manifest FILE [--trust KEY_ID ...] [--tsa-chain PEM]
The passphrase comes from $MIST_PASSPHRASE, or is asked for.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

from . import finder, pipeline, registry as R


def _paths(d):
    return (os.path.join(d, "embed.key"), os.path.join(d, "owner.key"),
            os.path.join(d, "registry.db"))


def _v2_path(d):
    return os.path.join(d, "owner_v2.key")


def _ring_path(d):
    return os.path.join(d, "embed.keyring")


def _owner_enc_path(d):
    return os.path.join(d, "owner.key.enc")


_PASS: bytes | None = None


def _passphrase(confirm=False) -> bytes:
    """One passphrase for every key file in the folder (MIST_PASSPHRASE, or asked once)."""
    global _PASS
    if _PASS is not None and not confirm:
        return _PASS
    env = os.environ.get("MIST_PASSPHRASE")
    if env:
        _PASS = env.encode()
        return _PASS
    import getpass
    p = getpass.getpass("Mist key passphrase: ")
    if confirm and getpass.getpass("Repeat passphrase: ") != p:
        sys.exit("passphrases differ")
    if not p:
        sys.exit("an empty passphrase is not allowed")
    _PASS = p.encode()
    return _PASS


def _warn(msg):
    print("warning:", msg, file=sys.stderr)


def _load_ring(d):
    from .veil.keystore import Keyring
    ek = _paths(d)[0]
    if os.path.exists(_ring_path(d)):
        if os.path.exists(ek):
            _warn(f"{ek} (unencrypted) is still here next to embed.keyring; delete it once "
                  "you have checked your backup")
        return Keyring.load(_ring_path(d), _passphrase())
    if os.path.exists(ek):
        _warn(f"{ek} is stored unencrypted: anyone who copies it can forge or strip your marks. "
              f"Run `mist2 keys encrypt --dir {d}`.")
        return Keyring.from_legacy(open(ek, "rb").read())
    sys.exit(f"no embed key in {d}: run `mist2 init --dir {d}`")


def _load_owner(d):
    if os.path.exists(_v2_path(d)):
        from .veil.keys import HybridPrivateKey
        return HybridPrivateKey.load(_v2_path(d), _passphrase())
    if os.path.exists(_owner_enc_path(d)):
        from .veil.keystore import load_owner
        return R.priv_from_bytes(load_owner(_owner_enc_path(d), _passphrase()))
    ok = _paths(d)[1]
    _warn(f"{ok} is stored unencrypted. Run `mist2 keys encrypt --dir {d}`.")
    return R.priv_from_bytes(open(ok, "rb").read())


def _load(d, need_owner=True):
    ring = _load_ring(d)
    owner = _load_owner(d) if need_owner else None
    return ring, owner, R.Registry(_paths(d)[2])


def _keys_cmd(a):
    from .veil.keystore import Keyring, load_owner, save_owner
    d = a.dir
    ek, ok, _ = _paths(d)
    if a.keys_cmd == "list":
        ring = _load_ring(d)
        print(json.dumps({"encrypted": not ring.legacy, "epochs": ring.public()}, indent=2))
        return
    if a.keys_cmd == "encrypt":
        if os.path.exists(_ring_path(d)):
            sys.exit("embed.keyring already exists")
        pw = _passphrase(confirm=True)
        ring = Keyring.from_legacy(open(ek, "rb").read())
        ring.save(_ring_path(d), pw)
        back = Keyring.load(_ring_path(d), pw)                # check before deleting anything
        assert back.active.key == ring.active.key
        if os.path.exists(ok) and not os.path.exists(_owner_enc_path(d)):
            raw = open(ok, "rb").read()
            save_owner(_owner_enc_path(d), raw, pw)
            assert load_owner(_owner_enc_path(d), pw) == raw
        removed = []
        if not a.keep_plain:
            for f in (ek, ok):
                if os.path.exists(f):
                    os.remove(f)
                    removed.append(os.path.basename(f))
        print(json.dumps({"wrote": ["embed.keyring"] + (["owner.key.enc"] if os.path.exists(
            _owner_enc_path(d)) else []), "removed_unencrypted": removed,
            "epoch_0_key_id": ring.active.key_id,
            "note": "photos you marked before keep verifying (they are epoch 0). Back up the "
                    "new files and remember the passphrase: without it the keys are lost."},
            indent=2))
        return
    ring = _load_ring(d)
    if ring.legacy:
        sys.exit(f"encrypt the keys first: mist2 keys encrypt --dir {d}")
    if a.keys_cmd == "rotate":
        new = ring.rotate()
        msg = {"new_epoch": new.epoch, "key_id": new.key_id}
    else:  # revoke
        new = ring.revoke(a.epoch, a.reason)
        msg = {"revoked_epoch": a.epoch, "new_active_epoch": ring.active.epoch,
               "note": "marks made with the revoked key are no longer treated as proof; "
                       "photos registered under it still match by fingerprint and signature"}
        if new is not None:
            msg["started_new_epoch"] = new.epoch
    ring.save(_ring_path(d), _passphrase(), replace=True)
    print(json.dumps(msg, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mist2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--dir", default="mistdata")
    p.add_argument("--hybrid", action="store_true",
                   help="also create a hybrid Ed25519 + ML-DSA-65 key (VEIL v2)")
    p.add_argument("--unencrypted", action="store_true",
                   help="old behaviour: raw key files, no passphrase (not recommended)")
    p = sub.add_parser("keys", help="encrypt, list, rotate or revoke watermark keys")
    ks = p.add_subparsers(dest="keys_cmd", required=True)
    for name in ("list", "encrypt", "rotate", "revoke"):
        q = ks.add_parser(name); q.add_argument("--dir", default="mistdata")
        if name == "encrypt":
            q.add_argument("--keep-plain", action="store_true",
                           help="keep embed.key / owner.key after encrypting")
        if name == "revoke":
            q.add_argument("--epoch", type=int, required=True)
            q.add_argument("--reason", default="")
    p = sub.add_parser("protect"); p.add_argument("src"); p.add_argument("dst")
    p.add_argument("--dir", default="mistdata"); p.add_argument("--cloak", action="store_true")
    p.add_argument("--eps", type=float, default=4.0, help="cloak budget in /255 units")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    p = sub.add_parser("verify"); p.add_argument("image"); p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("find"); p.add_argument("target", help="folder, or text file of URLs")
    p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("audit"); p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("checkpoint"); p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("anchor"); p.add_argument("--tsa", required=True,
                                                 help="RFC 3161 timestamp authority URL")
    p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("manifest"); p.add_argument("image_id", type=int); p.add_argument("out")
    p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("verify-manifest"); p.add_argument("file")
    p.add_argument("--trust", nargs="*", default=None, help="key ids you trust")
    p.add_argument("--tsa-chain", default=None, help="PEM chain of the TSA, leaf first")
    a = ap.parse_args(argv)

    if a.cmd == "verify-manifest":
        from .veil.manifest import verify_manifest
        chain = open(a.tsa_chain, "rb").read() if a.tsa_chain else None
        res = verify_manifest(json.load(open(a.file)),
                              set(a.trust) if a.trust is not None else None, chain)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["ok"] else 1)

    if a.cmd == "keys":
        _keys_cmd(a)
        return

    if a.cmd == "init":
        os.makedirs(a.dir, exist_ok=True)
        ek, ok, _ = _paths(a.dir)
        if any(os.path.exists(f) for f in (ek, ok, _ring_path(a.dir), _owner_enc_path(a.dir))):
            sys.exit("keys already exist; refusing to overwrite")
        priv, pub = R.generate_owner_keys()
        if a.unencrypted:
            open(ek, "wb").write(os.urandom(32))
            open(ok, "wb").write(R.priv_to_bytes(priv))
            os.chmod(ek, 0o600); os.chmod(ok, 0o600)
            _warn("keys written unencrypted; anyone who copies them can forge your marks")
            files = "embed.key and owner.key"
        else:
            from .veil.keystore import Keyring, save_owner
            pw = _passphrase(confirm=True)
            ring = Keyring.generate()
            ring.save(_ring_path(a.dir), pw)
            save_owner(_owner_enc_path(a.dir), R.priv_to_bytes(priv), pw)
            print("watermark key id (epoch 0):", ring.active.key_id)
            files = "embed.keyring and owner.key.enc (and your passphrase)"
        print("created keys in", a.dir, "\nowner public key:", R.pub_hex(pub),
              f"\nBACK UP {files} - without them you cannot prove ownership.")
        if a.hybrid:
            from .veil.keys import HybridPrivateKey
            hk = HybridPrivateKey.generate()
            hk.save(_v2_path(a.dir), _passphrase(confirm=not _PASS))
            R.Registry(_paths(a.dir)[2]).add_key(hk)
            print("hybrid key id (publish this):", hk.key_id)
        return

    needs_owner = a.cmd in ("protect", "checkpoint")
    embed_key, owner, reg = _load(a.dir, need_owner=needs_owner)

    if a.cmd == "protect":
        raw_in = open(a.src, "rb").read()
        img = cv2.imread(a.src)
        vae = None
        if a.cloak:
            from . import cloak
            vae = cloak.load_vae(a.vae)
        fmt = "png" if a.dst.lower().endswith(".png") else "jpg"
        r = pipeline.protect(img, embed_key, owner, reg, vae=vae, cloak_eps=a.eps / 255.0,
                             cloak_steps=a.steps, fmt=fmt, original_bytes=raw_in)
        open(a.dst, "wb").write(r.published_bytes)
        print(json.dumps({"image_id": r.image_id, "strength": r.strength,
                          "psnr_vs_original": round(r.psnr_total, 2), "cloak": r.cloak,
                          "self_test": r.checks, "warnings": r.warnings}, indent=2))
    elif a.cmd == "verify":
        print(json.dumps(pipeline.verify(cv2.imread(a.image), embed_key, reg), indent=2))
    elif a.cmd == "find":
        if os.path.isdir(a.target):
            cands = finder.iter_folder(a.target)
        else:
            cands = finder.iter_urls(l.strip() for l in open(a.target) if l.strip())
        for f in finder.scan(cands, reg, embed_key):
            print(json.dumps(f.__dict__))
    elif a.cmd == "audit":
        res = reg.verify_all()
        print(json.dumps({"chain_ok": res["log_ok"], **res, **reg.anchor_statement()}, indent=2))
    elif a.cmd == "checkpoint":
        from .veil.keys import HybridPrivateKey
        if not isinstance(owner, HybridPrivateKey):
            sys.exit("checkpoints need a hybrid key: run init --hybrid")
        print(json.dumps(reg.checkpoint(owner)["body"], indent=2))
    elif a.cmd == "anchor":
        from .veil import anchor, jcs
        cp = reg.latest_checkpoint()
        if cp is None:
            sys.exit("no checkpoint yet: run checkpoint first")
        tok = anchor.request_timestamp(jcs.canonicalize(cp["body"]), a.tsa)
        reg.add_anchor(cp, "rfc3161", tok)
        print(json.dumps({"anchored_tree_size": cp["body"]["tree_size"],
                          "root": cp["body"]["root"], "token_bytes": len(tok)}, indent=2))
    elif a.cmd == "manifest":
        from .veil.manifest import export_manifest
        with open(a.out, "w") as f:
            json.dump(export_manifest(reg, a.image_id), f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
