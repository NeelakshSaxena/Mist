# pHash cut-off for `trace()`, re-measured on fresh photos

2026-12-10 10:57 UTC on NVIDIA L4. GitHub Actions run 48525188085, commit 131bc75 on lineage/phash-cutoff.

trace() links an image to the registered photo with the closest pHash when that photo leads the runner-up by at least the cut-off (in bits of the 256-bit hash). The registry holds 500 photos. Rule fixed before the run: the new default is the smallest cut-off that no calibration negative reaches. 4000 calibration queries (2000 photos) set it; 4000 test queries (2000 other photos) only count false links.

**Result: 25 bits** (the highest calibration negative reached 24). On the test negatives it gave 2 false links in 4000 queries (2 photos; 95% upper bound 1.57 per 1,000 queries). The old 17-bit default gave 6.

Linked = the right photo is first and leads by at least the cut-off. Sources: 60 photos x 2 prompts x 3 ways of sharing per AI edit; untouched: 60 photos x 3 ways of sharing.

| cut-off (bits) | false links, calibration | false links, test | sd15@0.3 (of 360) | sd15@0.5 (of 360) | sd15@0.7 (of 360) | sd15@0.9 (of 360) | sdxl-turbo@0.5 (of 360) | sdxl-turbo@0.7 (of 360) | untouched (of 180) |
|---|---|---|---|---|---|---|---|---|---|
| 17 (old default) | 4 / 4000 | 6 / 4000 | 335 | 271 | 90 | 5 | 95 | 0 | 180 |
| 20 | 3 / 4000 | 6 / 4000 | 331 | 260 | 85 | 5 | 85 | 0 | 180 |
| 22 | 2 / 4000 | 4 / 4000 | 327 | 249 | 74 | 4 | 70 | 0 | 180 |
| 24 | 1 / 4000 | 3 / 4000 | 320 | 242 | 66 | 4 | 57 | 0 | 180 |
| 25 **(new default)** | 0 / 4000 | 2 / 4000 | 311 | 230 | 54 | 4 | 48 | 0 | 180 |
| 26 | 0 / 4000 | 2 / 4000 | 311 | 230 | 54 | 4 | 48 | 0 | 180 |
| 28 | 0 / 4000 | 2 / 4000 | 305 | 211 | 49 | 3 | 40 | 0 | 180 |
| 30 | 0 / 4000 | 1 / 4000 | 302 | 193 | 43 | 2 | 35 | 0 | 180 |
| 32 | 0 / 4000 | 0 / 4000 | 295 | 177 | 34 | 1 | 31 | 0 | 180 |
| 34 | 0 / 4000 | 0 / 4000 | 290 | 164 | 30 | 0 | 28 | 0 | 180 |
| 36 | 0 / 4000 | 0 / 4000 | 282 | 145 | 25 | 0 | 22 | 0 | 179 |
| 40 | 0 / 4000 | 0 / 4000 | 264 | 114 | 17 | 0 | 11 | 0 | 179 |
| right photo first, any lead | | | 355 | 324 | 235 | 39 | 222 | 25 | 180 |

## By way of sharing (linked at 17 bits → 25 bits, of right-photo-first)

| edit | none | jpeg75 | reshare |
|---|---|---|---|
| sd15@0.3 | 113 → 104 of 118 | 112 → 104 of 119 | 110 → 103 of 118 |
| sd15@0.5 | 93 → 82 of 109 | 95 → 83 of 109 | 83 → 65 of 106 |
| sd15@0.7 | 37 → 24 of 83 | 36 → 24 of 82 | 17 → 6 of 70 |
| sd15@0.9 | 2 → 2 of 16 | 2 → 2 of 17 | 1 → 0 of 6 |
| sdxl-turbo@0.5 | 38 → 21 of 80 | 39 → 19 of 81 | 18 → 8 of 61 |
| sdxl-turbo@0.7 | 0 → 0 of 9 | 0 → 0 of 10 | 0 → 0 of 6 |
| untouched | 60 → 60 of 60 | 60 → 60 of 60 | 60 → 60 of 60 |

## What this means

- **The default is now 25 bits** (`lineage.PHASH_MARGIN_DEFAULT = 25/128`), by the rule fixed before
  the run. pHash distances are in practice always even (each hash sets half its bits; all 20,680 measured here were), so 25 behaves like 26.
- **It is not zero false links.** 2 of 4,000 test queries still linked to the wrong photo (about 1 in
  2,000; 95% upper bound 1.6 in 1,000), and one calibration query in the heavy-edit test reached 28
  bits. A fingerprint link stays "likely derived from", not proof. 32 bits gave no false links on this
  test set, but picking it from the test set would be tuning on the answer, and it would drop SD 1.5
  at 0.5 from 230 to 177 linked.
- **What it costs:** fewer links after medium AI edits (SD 1.5 at 0.5: 271 to 230 of 360; SDXL-Turbo
  at 0.5: 95 to 48). Untouched copies, including cropped and re-saved ones, still link 180 of 180.
- **Registry size matters:** this was measured with 500 registered photos. A much larger registry has
  more near-ties, so the false-link rate per query will rise; re-run this test at that size.

## Setup

- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; 4000 negatives that neither earlier lineage test used, first 2000 calibration, last 2000 test
- registry: the heavy-edit test's 500 photos; sources are registry photos 60-119, protected with `pipeline.protect` before the AI saw them; new seeds
- AI edits: SD 1.5 img2img (25 steps, CFG 7.5) and SDXL-Turbo (10 steps, CFG 0) at sd15@0.3, sd15@0.5, sd15@0.7, sd15@0.9, sdxl-turbo@0.5, sdxl-turbo@0.7; prompts: photo = "a high quality photograph"; oil = "an oil painting, impressionist style"
- shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)
- pHash: Mist's registry search (multi-view registered hashes, 8 dihedral variants of the query), the same lookup trace() uses
- every query's best match and two smallest distances are in the JSON
- GPU time 107 min on NVIDIA L4 across 5 containers (model loading included), about $1.42 at Modal's L4 list price of $0.80/h, paid from free monthly credit (the CPU download step is extra and small)
