# Example photos and figures

The figures in the README use only freely licensed photos that ship with
[scikit-image](https://scikit-image.org/) (`skimage.data`). Licences as stated in
scikit-image 0.26:

| Photo | `skimage.data` | Author / source | Licence |
|---|---|---|---|
| Coffee cup | `coffee()` | Rachel Michetti, courtesy of Pikolo Espresso Bar | CC0 |
| Chelsea the cat | `chelsea()` | Stefan van der Walt | CC0 |
| Falcon 9 launch carrying DSCOVR | `rocket()` | SpaceX | Public domain |
| Astronaut Eileen Collins | `astronaut()` | NASA | Public domain (used only in the closed-model figures) |

## How the figures are made

| File | Made by | Hardware |
|---|---|---|
| `examples/how_it_looks.jpg`, `examples/zoom_crop.png`, `examples/survives_edits.jpg`, `examples/coffee_protected.png`, `examples/examples.json` | `python -m scripts.make_doc_examples` | CPU, a few seconds |
| `examples/ai_*.jpg`, `examples/ai_examples.json` | `modal run scripts/modal_doc_examples.py` (or the *Mist README examples (Modal GPU)* workflow) | Modal L4 |
| `lineage/lineage_*.jpg`, `lineage/lineage_examples.json` | `modal run scripts/modal_lineage_examples.py` (or the *Mist lineage example figures (Modal GPU)* workflow). The three photos are registered among 497 Unsplash Lite photos, which are never shown or saved. | Modal L4 |
| `closed-model/*.jpg`, `closed-model/examples.json` | `scripts/modal_lineage_closed.py` on branch `lineage/closed-models` (PR #11, not merged) | Modal L4 |
| `charts/*.png` | `python scripts/make_doc_charts.py`, from numbers in `docs/results/` | CPU |

Every figure uses a fixed **demo** embed key that is written in `scripts/make_doc_examples.py`, so
anyone can reproduce the figures and read the mark in `coffee_protected.png`. Never use that key
for real images.

The Stable Diffusion evaluation in `docs/results/` used Unsplash Lite photos under their research
terms; those photos and their output grids are not in this repository.
