# MIST-ARENA v0

*Research branch `arena/v0`, December 2026. Not merged into `main`.*

ARENA is the harness every Mist number should come from. v0 has two CPU suites, one
GPU suite and the bookkeeping that makes a result checkable later.

## Rules the code enforces

* **Every rate has its n and an interval.** Tables print `k/n`, a 95% interval, and for
  0/n or n/n a one-sided exact bound instead of "0%" or "100%".
* **Correlated samples are not counted as independent.** Images carry a *group* (the
  source photo a crop came from, or the person). Intervals resample whole groups, and
  the 0/n bound counts groups, not images.
* **Splits are group-disjoint and stable.** A group's side depends only on its name and
  the seed (`arena.data.split`), so adding photos never moves existing ones.
* **Every result file says what produced it:** config and its hash, the dataset manifest
  (SHA-256 of every file, source, licence) and its hash, seeds, git commit and whether
  the tree was dirty, library versions, CPU/GPU. Format `mist.arena.result/1`.
* **Everything is labelled experimental** until a result has been repeated.

## Suites

| suite | hardware | question |
|---|---|---|
| `watermark` | CPU | After a transform, is the correct id verified? Is an unmarked image ever verified? |
| `finder` | CPU | Half the groups are registered through `pipeline.protect`; is a transformed copy found (and by which route), and is an unregistered photo ever flagged or verified? |
| `scripts/arena_transfer.py` | GPU | Does the cloak, built against one VAE, still stop img2img from recreating a recognisable face on SD 1.5, SD-Turbo and SDXL-Turbo? |

```
python -m src.mist2.arena run --tiny                        # 10-second smoke run
python -m src.mist2.arena run                               # bundled photos, all transforms
python -m src.mist2.arena run --images DIR --licence "..."  # your photos
python -m src.mist2.arena transforms                        # list transforms
modal run scripts/modal_arena.py --gpu-ids 0                # real photos on Modal CPU
modal run scripts/modal_arena.py                            # + GPU transfer test (capped)
```

On GitHub, pushing to `arena/v0` with `[arena:cpu]` or `[arena:gpu]` in the commit
message runs `.github/workflows/mist-arena-modal.yml`; other pushes run only the CPU tests.

## Cost control for GPU runs

Downloads and the face-detector check run in CPU containers first; the GPU job does not
start if they fail. The GPU function has a hard 80-minute Modal timeout, and the script
stops starting new models after 62 minutes, still returning what it has. Held-out models
run first. At Modal's L4 list price that caps the GPU part at about $1.10.

## Also in this branch

* `fingerprint.HashIndex.add` was quadratic (it copied the whole matrix on each add). With
  52 views per image, 80,000 rows (about 1,500 images) took 23.5 s to load; it now takes
  0.06 s. Regression test in `tests/test_arena.py`.

## Not in v0

LPIPS and other learned quality metrics, the DreamBooth/LoRA suite, closed models,
C2PA/VEIL checks, and a fixed held-out photo set with published hashes. Results so far
are single runs.
