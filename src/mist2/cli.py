"""
python -m src.mist2.cli <command>

  init     --dir mistdata                      create embed key + owner key
  protect  IN OUT --dir mistdata [--cloak]     (cloak) + watermark + register
  verify   IMAGE  --dir mistdata               is this image ours? (signed proof)
  find     FOLDER_OR_URLFILE --dir mistdata    scan candidates for registered images
  audit    --dir mistdata                      verify the hash chain, print Merkle root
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


def _load(d):
    ek, ok, db = _paths(d)
    embed_key = open(ek, "rb").read()
    owner = R.priv_from_bytes(open(ok, "rb").read())
    return embed_key, owner, R.Registry(db)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mist2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("protect"); p.add_argument("src"); p.add_argument("dst")
    p.add_argument("--dir", default="mistdata"); p.add_argument("--cloak", action="store_true")
    p.add_argument("--eps", type=float, default=4.0, help="cloak budget in /255 units")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    p = sub.add_parser("verify"); p.add_argument("image"); p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("find"); p.add_argument("target", help="folder, or text file of URLs")
    p.add_argument("--dir", default="mistdata")
    p = sub.add_parser("audit"); p.add_argument("--dir", default="mistdata")
    a = ap.parse_args(argv)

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
        return

    embed_key, owner, reg = _load(a.dir)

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
        ok, bad = reg.verify_chain()
        print(json.dumps({"chain_ok": ok, "first_bad_seq": bad, **reg.anchor_statement()}, indent=2))


if __name__ == "__main__":
    main()
