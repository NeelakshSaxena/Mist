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

## First results (December 10, 2026, single runs, experimental)

**Watermark and finder on 124 real photos** ([`2026-12-10-arena-cpu.md`](results/2026-12-10-arena-cpu.md)):
no unmarked photo was ever verified (0/124 per transform, so at most about 2%), and no
unregistered photo was flagged by the finder (0/52, at most about 6%). The watermark
alone survives JPEG down to quality 50, resizing, light blur, colour changes and the
re-share pipelines (97-100%), is weaker after WebP 60 (87%) and blur sigma 2 (60%),
and fails on any crop, rotation or flip. The finder recovers all of those through its
fingerprint-and-align route: every registered photo was found under every transform,
and verified by watermark in 64-100% of cases.

**Cloak transfer, faces** ([`2026-12-10-arena-transfer.md`](results/2026-12-10-arena-transfer.md),
60 LFW people, img2img strength 0.5):

| model | unprotected: same person | Mist: change | Mist then JPEG-75: change |
|---|---|---|---|
| SD 1.5 (near white-box) | 78% | −37 pts [−48, −25] | −13 pts [−25, −3] |
| SD-Turbo (SD-family VAE, different UNet) | 58% | −27 pts [−40, −13] | −12 pts [−22, −3] |
| SDXL-Turbo (different VAE and UNet) | 10% | +0 pts [−8, +8] | +2 pts [−7, +10] |

The SD 1.5 effect repeats the earlier 30-person test (−47 pts then; the intervals overlap).
It carries over to SD-Turbo, at a smaller size. **SDXL-Turbo tells us nothing yet:** at
strength 0.5 it loses the person from unprotected photos by itself (10%), so there is no
recognition left for the cloak to remove.

**Second run, lower strengths** ([`2026-12-10-arena-transfer-lowstrength.md`](results/2026-12-10-arena-transfer-lowstrength.md),
same 60 people, same cloaks):

| model | strength | unprotected: same person | Mist: change | Mist then JPEG-75: change |
|---|---|---|---|---|
| SDXL-Turbo | 0.2 | 88% | −12 pts [−20, −5] | −12 pts [−22, −3] |
| SDXL-Turbo | 0.3 | 67% | −12 pts [−22, −3] | −10 pts [−20, +0] |
| SDXL-Turbo | 0.4 | 33% | −10 pts [−22, +0] | −8 pts [−18, +2] |
| SD-Turbo | 0.3 | 98% | −13 pts [−22, −5] | +0 pts [+0, +0] |
| SD-Turbo | 0.4 | 83% | −20 pts [−30, −10] | −5 pts [−12, +0] |

Where SDXL-Turbo still keeps the face, the cloak does reach it, but weakly: about
10-12 points, with intervals that touch zero from strength 0.3 up and after JPEG. Against
SD-Turbo, one JPEG-75 re-save removes most or all of the effect at these strengths.
Read together: the cloak is a measurable but small and fragile effect on models it was
not optimised for, and it should not be described as protection against them.

**Third run, cloak twice as strong** ([`2026-12-17-arena-transfer-eps8.md`](results/2026-12-17-arena-transfer-eps8.md),
same 60 people; the 4/255 rows repeat run 2 exactly from cached cloaks):

| model | strength | cloak | Mist: change | Mist then JPEG-75: change | PSNR |
|---|---|---|---|---|---|
| SD-Turbo | 0.3 | 4/255 | −13 pts [−22, −5] | +0 pts [+0, +0] | 40.1 dB |
| SD-Turbo | 0.3 | 8/255 | −30 pts [−42, −18] | −5 pts [−12, +0] | 36.6 dB |
| SD-Turbo | 0.4 | 4/255 | −20 pts [−30, −10] | −5 pts [−12, +0] | 40.1 dB |
| SD-Turbo | 0.4 | 8/255 | −47 pts [−60, −33] | −13 pts [−23, −5] | 36.6 dB |
| SDXL-Turbo | 0.2 | 4/255 | −12 pts [−20, −5] | −12 pts [−22, −3] | 40.1 dB |
| SDXL-Turbo | 0.2 | 8/255 | −12 pts [−22, −3] | −10 pts [−18, −2] | 36.6 dB |

Doubling the budget roughly doubles the effect on SD-Turbo before any re-save, and
JPEG-75 still removes three quarters or more of it. Against SDXL-Turbo it buys
nothing measurable. It costs 3.5 dB of image quality. So a bigger budget is not the fix
for the JPEG problem; the cloak would have to be optimised through JPEG (EOT), which is
the `cloak/pipeline-eot` branch's idea and the next thing worth measuring.

**Fourth run, cloak trained through JPEG: did not finish.** The code is in this branch:
`cloak(eot="jpeg")` pulls the latent of the cloaked image and of one differentiable
JPEG round trip (quality 60-90) to the target at every step, for the same GPU time as
the plain cloak; the benchmark calls it variant `8j`. The run (Actions run 50051178225,
Dec 17) made 50 of the 60 cloaks (45 s each) and then Modal disabled the workspace at
about 42 GPU minutes, most likely because the credit ran out. No results, so nothing
is known yet about whether JPEG training helps. To repeat it, push `.github/arena-run.env`
as it stands with `[arena:gpu]` once the Modal workspace has credit.

## Also in this branch

* `fingerprint.HashIndex.add` was quadratic (it copied the whole matrix on each add). With
  52 views per image, 80,000 rows (about 1,500 images) took 23.5 s to load; it now takes
  0.06 s. Regression test in `tests/test_arena.py`.

## Not in v0

LPIPS and other learned quality metrics, the DreamBooth/LoRA suite, closed models,
C2PA/VEIL checks, and a fixed held-out photo set with published hashes. Results so far
are single runs.
