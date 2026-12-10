"""Draw the README charts in docs/assets/charts/ from numbers copied out of docs/results/.

    python scripts/make_doc_charts.py            # needs matplotlib
"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
out = sys.argv[1] if len(sys.argv) > 1 else "docs/assets/charts"
C = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

def bars(ax, groups, series, colors, width=0.26):
    x = np.arange(len(groups))
    n = len(series)
    for i, ((name, vals), c) in enumerate(zip(series, colors)):
        xs = x + (i - (n - 1) / 2) * width
        for xx, v in zip(xs, vals):
            if v is None:
                ax.text(xx, 2, "not\ntested", ha="center", va="bottom", fontsize=7, color=INK2)
                continue
            ax.bar(xx, max(v, 0.6), width - 0.03, color=c)
            ax.text(xx, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

from matplotlib.patches import Patch
def dedupe_legend(ax, series, colors, **kw):
    ax.legend([Patch(color=c) for c in colors], [n for n, _ in series], frameon=False, **kw)

# A: lineage, % of AI copies traced to the right photo (no stamp)
fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=150)
groups = ["SD 1.5\n0.3", "SD 1.5\n0.5", "SD 1.5\n0.7", "SD 1.5\n0.9", "SDXL-Turbo\n0.7", "SDXL-Turbo\n0.9"]
series = [("pHash, trace() today (25-bit cut-off)", [311/3.6, 230/3.6, 54/3.6, 4/3.6, 0, 0]),
          ("SD 1.5 inversion + colour layout (PR #8, not in trace())", [None, None, 348/3.6, 237/3.6, 29/3.6, 0]),
          ("SD 1.5 + SDXL inversion (PR #11, not in trace())", [None, None, 172/1.8, 111/1.8, 83/1.8, 0])]
bars(ax, groups, series, C)
ax.set_ylabel("% linked to the right photo")
ax.set_title("Unstamped AI copies traced back among 500 registered photos, by img2img strength",
             fontsize=11, loc="left", color=INK)
dedupe_legend(ax, series, C, loc="upper right", fontsize=8.5)
fig.text(0.01, 0.01, "Stamped copies (generator ran record_derivative): 60 of 60 proven at every strength. "
         "Sources: phash-cutoff, heavy-full and SDXL reports, 10 Dec 2026;\n"
         "360 queries per bar (SDXL-inversion bars: 180, test half). False links: about 1 in 2,000 (pHash), "
         "1 in 1,000 (SD 1.5 inversion), 0 in 1,800 (with SDXL).", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{out}/lineage_by_strength.png")

# B: cloak, faces still recognised
fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=150)
groups = ["img2img 0.3 (light)", "img2img 0.5 (medium)", "img2img 0.7 (heavy)"]
series = [("Unprotected photo", [100, 70, 7]),
          ("Mist cloak", [97, 23, 3]),
          ("Mist cloak, then one JPEG-75 save", [97, 53, 0])]
bars(ax, groups, series, C)
ax.set_ylabel("% of AI outputs still the same person")
ax.set_title("Faces Stable Diffusion 1.5 still recreates from a photo (30 people, ArcFace)",
             fontsize=11, loc="left", color=INK)
dedupe_legend(ax, series, C, loc="upper right", fontsize=8.5)
fig.text(0.01, 0.01, "Lower is better protection. Same-person line set at a 1% false-match rate. "
         "Source: docs/results/2026-12-10-face-recreation.md (PR #5), 10 Dec 2026.", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{out}/cloak_faces.png")
