"""Markdown tables from ARENA result files. Every rate is printed with k/n and
an interval; a zero is printed with its upper bound."""
from __future__ import annotations


def _pct(c: dict, key: str = "cluster") -> str:
    if not c["n"]:
        return "n/a"
    lo, hi = c.get(key) or c["wilson"]
    if lo != lo:                       # NaN (one group): fall back to Wilson
        lo, hi = c["wilson"]
    if c["k"] == 0:
        return f"0/{c['n']} (≤{100 * c['upper95_zero']:.0f}%)"
    if c["k"] == c["n"]:
        return f"{c['n']}/{c['n']} (≥{100 * c['lower95_all']:.0f}%)"
    return f"{100 * c['rate']:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] ({c['k']}/{c['n']})"


def header(res: dict) -> list[str]:
    e, d = res["environment"], res["dataset"]
    return [f"## ARENA {res['suite']} suite ({res['status']})", "",
            f"- data: `{d['name']}`, {d['n_items']} images in {d['n_groups']} groups, "
            f"manifest sha256 `{d['manifest_sha256'][:16]}`",
            f"- config hash `{res['config_hash'][:16]}`, seeds {res['seeds']}",
            f"- code `{(e.get('git_commit') or 'unknown')[:10]}`{' (uncommitted changes)' if e.get('git_dirty') else ''}, "
            f"python {e['python']}, numpy {e['numpy']}, opencv {e['opencv']}, {e['machine']} x{e['cpu_count']}"
            + (f", {e['gpu']}" if e.get("gpu") else ""),
            f"- {res['started']}, {res['seconds']} s", ""]


def watermark_md(res: dict) -> str:
    m = res["metrics"]
    L = header(res)
    L += [f"PSNR after embedding: mean {m['psnr_db']['mean']:.1f} dB, min {m['psnr_db']['min']:.1f} dB.", "",
          "Intervals are 95%, resampling whole groups (source photos), so crops of one photo "
          "are not counted as independent.", "",
          "| transform | correct id verified | wrong id verified | watermark present (p<1e-6) | unmarked image falsely verified |",
          "|---|---|---|---|---|"]
    for r in m["rows"]:
        L.append(f"| {r['transform']} | {_pct(r['correct_id'])} | {_pct(r['wrong_id'])} | "
                 f"{_pct(r['presence'])} | {_pct(r['false_verify_unmarked'])} |")
    return "\n".join(L) + "\n"


def finder_md(res: dict) -> str:
    m = res["metrics"]
    L = header(res)
    L += [f"{m['registered']} registered images, {m['unregistered']} unregistered images from "
          "different source photos (group-disjoint split).", "",
          "| transform | registered image found | found and watermark verified | routes | unregistered flagged | unregistered falsely verified |",
          "|---|---|---|---|---|---|"]
    for r in m["rows"]:
        routes = ", ".join(f"{k} {v}" for k, v in sorted(r["routes"].items()))
        L.append(f"| {r['transform']} | {_pct(r['found'])} | {_pct(r['found_and_verified'])} | {routes} | "
                 f"{_pct(r['unregistered_flagged'])} | {_pct(r['unregistered_false_verify'])} |")
    return "\n".join(L) + "\n"


RENDER = {"watermark": watermark_md, "finder": finder_md}
