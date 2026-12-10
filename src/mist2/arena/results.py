"""Versioned ARENA result files: what was run, on what, with what, and what came out."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys

from . import VERSION

FORMAT = "mist.arena.result/1"


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def _git(*args) -> str | None:
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def environment() -> dict:
    import cv2
    import numpy as np
    env = {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__,
           "platform": platform.platform(), "machine": platform.machine(),
           "cpu_count": os.cpu_count(), "arena": VERSION,
           "git_commit": os.environ.get("GITHUB_SHA") or _git("rev-parse", "HEAD"),
           "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no"))}
    try:
        import torch
        env["torch"] = str(torch.__version__)   # TorchVersion would need torch to unpickle
        if torch.cuda.is_available():
            env["gpu"] = str(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        pass
    return env


def new_result(suite: str, config: dict, manifest: dict, seeds: dict) -> dict:
    return {"format": FORMAT, "suite": suite, "config": config, "config_hash": config_hash(config),
            "dataset": {"name": manifest["name"], "n_items": len(manifest["items"]),
                        "n_groups": len({i["group"] for i in manifest["items"]}),
                        "manifest_sha256": manifest["sha256"]},
            "seeds": seeds, "environment": environment(),
            "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "status": "experimental", "metrics": {}, "notes": []}


def finish(res: dict, seconds: float) -> dict:
    res["finished"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    res["seconds"] = round(seconds, 2)
    return res


def save(res: dict, manifest: dict, out_dir: str, stem: str | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    stem = stem or f"{res['suite']}-{res['config_hash'][:8]}"
    p = os.path.join(out_dir, stem + ".json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=_jsonable)
    with open(os.path.join(out_dir, stem + ".manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return p


def _jsonable(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except Exception:  # noqa: BLE001
        pass
    if isinstance(x, tuple):
        return list(x)
    return str(x)
