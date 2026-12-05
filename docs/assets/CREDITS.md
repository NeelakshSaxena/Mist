# Example photos and figures

The figures in the README use only freely licensed photos that ship with
[scikit-image](https://scikit-image.org/) (`skimage.data`). Licences as stated in
scikit-image 0.26:

| Photo | `skimage.data` | Author / source | Licence |
|---|---|---|---|
| Coffee cup | `coffee()` | Rachel Michetti, courtesy of Pikolo Espresso Bar | CC0 |
| Chelsea the cat | `chelsea()` | Stefan van der Walt | CC0 |
| Falcon 9 launch carrying DSCOVR | `rocket()` | SpaceX | Public domain |

## How the figures are made

| File | Made by | Hardware |
|---|---|---|
| `examples/how_it_looks.jpg`, `examples/zoom_crop.png`, `examples/survives_edits.jpg`, `examples/coffee_protected.png`, `examples/examples.json` | `python -m scripts.make_doc_examples` | CPU, a few seconds |
| `examples/ai_*.jpg`, `examples/ai_examples.json` | `modal run scripts/modal_doc_examples.py` (or the *Mist README examples (Modal GPU)* workflow) | Modal L4 |

Every figure uses a fixed **demo** embed key that is written in `scripts/make_doc_examples.py`, so
anyone can reproduce the figures and read the mark in `coffee_protected.png`. Never use that key
for real images.

The Stable Diffusion evaluation in `docs/results/` used Unsplash Lite photos under their research
terms; those photos and their output grids are not in this repository.
