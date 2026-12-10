"""python -m src.mist2.arena run --suite watermark finder [--images DIR] [--tiny] --out DIR"""
from __future__ import annotations

import argparse
import os
import sys

from . import data, report, results, suites
from .transforms import TINY, TRANSFORMS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.mist2.arena")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run suites and write JSON + markdown")
    r.add_argument("--suite", nargs="+", default=["watermark", "finder"], choices=list(suites.SUITES))
    r.add_argument("--images", help="folder of images (default: bundled sample photos)")
    r.add_argument("--licence", default="unknown", help="licence of the images in --images")
    r.add_argument("--group-by", default="file", choices=["file", "dir"])
    r.add_argument("--max", type=int, default=None)
    r.add_argument("--size", type=int, default=512)
    r.add_argument("--crops", type=int, default=8, help="crops per bundled photo")
    r.add_argument("--tiny", action="store_true", help="few images and transforms: a CPU smoke run")
    r.add_argument("--transforms", nargs="+")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="runs/arena")
    t = sub.add_parser("transforms", help="list transforms")
    m = sub.add_parser("manifest", help="write a manifest for a folder")
    m.add_argument("images")
    m.add_argument("--licence", default="unknown")
    m.add_argument("--group-by", default="file", choices=["file", "dir"])
    m.add_argument("out")
    a = ap.parse_args(argv)

    if a.cmd == "transforms":
        for k, (fam, _) in TRANSFORMS.items():
            print(f"{k:<16}{fam}")
        return 0
    if a.cmd == "manifest":
        import json
        ds = data.from_folder(a.images, a.licence, a.group_by)
        json.dump(ds.manifest(), open(a.out, "w"), indent=1)
        print(f"{len(ds.items)} images, {len(ds.groups())} groups -> {a.out}")
        return 0

    if a.images:
        ds = data.from_folder(a.images, a.licence, a.group_by, a.max, a.size)
    else:
        ds = data.bundled(n_crops=2 if a.tiny else a.crops, size=256 if a.tiny else a.size)
    tf = a.transforms or (TINY if a.tiny else list(TRANSFORMS))
    unknown = [x for x in tf if x not in TRANSFORMS]
    if unknown:
        ap.error(f"unknown transforms {unknown}")
    print(f"{len(ds.items)} images, {len(ds.groups())} groups, {len(tf)} transforms", flush=True)
    for s in a.suite:
        res, man = suites.SUITES[s](ds, tf, seed=a.seed)
        if a.tiny:
            res["notes"].append("tiny smoke run: too few images for any conclusion")
        stem = f"{s}-{res['config_hash'][:8]}"
        results.save(res, man, a.out, stem)
        md = report.RENDER[s](res)
        open(os.path.join(a.out, stem + ".md"), "w", encoding="utf-8").write(md)
        print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
