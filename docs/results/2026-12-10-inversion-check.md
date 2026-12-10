# Inversion route check (2026-12-10)

Checks the new `mist2.inversion` code (route C of `lineage.trace`) end to end. Registry: the 500 photos of the earlier lineage tests, indexed by the new code. Queries: fresh heavy edits of 12 registered photos no earlier test edited, and 12 unrelated photos. 12 per row is a check that the code works, not a measurement; the measured rates are in 2026-12-10-ai-lineage-heavy-full.md and 2026-12-10-ai-lineage-sdxl.md.

GitHub Actions run 48553834133, commit f72a17d on lineage/sdxl-trace.

GPU: NVIDIA L4 (22 GB), SDXL on: True, peak GPU memory 17.7 GB.

| query | n | linked, SD 1.5 only | linked, with SDXL | wrong photo linked | trace() agrees |
|---|---|---|---|---|---|
| sd15@0.7 | 12 | 12 | 12 | 0 | 12/12 |
| sd15@0.9 | 12 | 11 | 9 | 0 | 12/12 |
| sdxl-turbo@0.7 | 12 | 1 | 7 | 0 | 12/12 |
| unrelated | 12 | 0 | 0 | 0 | 12/12 |

Speed and memory:

- GPU (NVIDIA L4): indexing 500 photos took 11.1 min (1.34 s per photo); tracing one image 4.6 s (median).
- CPU (8 threads, no GPU): SD 1.5 only: load 31 s, 18.8 s to index a photo, 70 s to trace an image. With SDXL: load 14 s, 40.1 s per photo, 199 s per image.

Cost: 20 min on the L4 and 10 min on CPU, about $0.37 at Modal list prices, paid from free monthly credit.
