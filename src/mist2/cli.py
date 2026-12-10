"""
python -m src.mist2.cli <command>

  init     --dir mistdata                      create embed key + owner key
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


def _passphrase(confirm=False) -> bytes:
    env = os.environ.get("MIST_PASSPHRASE")
    if env:
        return env.encode()
    import getpass
    p = getpass.getpass("Passphrase for owner_v2.key: ")
    if confirm and getpass.getpass("Repeat passphrase: ") != p:
        sys.exit("passphrases differ")
    if not p:
        sys.exit("an empty passphrase is not allowed")
    return p.encode()


def _load(d, need_owner=True):
    ek, ok, db = _paths(d)
    embed_key = open(ek, "rb").read()
    owner = None
    if need_owner:
        if os.path.exists(_v2_path(d)):
            from .veil.keys import HybridPrivateKey
            owner = HybridPrivateKey.load(_v2_path(d), _passphrase())
        else:
            owner = R.priv_from_bytes(open(ok, "rb").read())
    return embed_key, owner, R.Registry(db)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mist2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--dir", default="mistdata")
    p.add_argument("--hybrid", action="store_true",
                   help="also create a hybrid Ed25519 + ML-DSA-65 key (VEIL v2)")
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

    if a.cmd == "init":
        os.makedirs(a.dir, exist_ok=True)
        ek, ok, _ = _paths(a.dir)
        if os.path.exists(ek) or os.path.exists(ok):
            sys.exit("keys already exist; refusing to overwrite")
        open(ek, "wb").write(os.urandom(32))
        priv, pub = R.generate_owner_keys()
        open(ok, "wb").write(R.priv_to_bytes(priv))
        os.chmod(ek, 0o600); os.chmod(ok, 0o600)
        print("created keys in", a.dir, "\nowner public key:", R.pub_hex(pub),
              "\nBACK UP embed.key and owner.key - without them you cannot prove ownership.")
        if a.hybrid:
            from .veil.keys import HybridPrivateKey
            hk = HybridPrivateKey.generate()
            hk.save(_v2_path(a.dir), _passphrase(confirm=True))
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
