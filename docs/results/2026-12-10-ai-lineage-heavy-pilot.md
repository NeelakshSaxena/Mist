# AI lineage after heavy AI edits: pilot (development set)

2026-12-10 09:36 UTC on NVIDIA L4. GitHub Actions run 48510920594, commit a74e89a on lineage/heavy-edits.

Can Mist name the registered photo that an AI image was made from, when SD 1.5 img2img ran at strength 0.7 or 0.9 and nobody stamped the output? The registry holds 500 photos, so a random guess is right 1 time in 500. Development set: the 60 sources, seeds and settings of the 2026-12-10 lineage test; negatives are that test's 60 AI-edited and 100 untouched photos (even index sets the cut-off, odd index counts false links).

Cells: **linked** (top-1 correct and above the cut-off), with top-1 correct in brackets, out of 360 queries per strength (60 sources x 2 prompts x 3 ways of sharing). Cut-off = highest score any calibration negative reached; false links are counted on separate test negatives.

| method | score (best on this set) | 0.7 linked (top-1) | 0.9 linked (top-1) | false links / test queries | cut-off |
|---|---|---|---|---|---|
| phash | margin | 120 (246) | 5 (30) | 11 / 510 | 0.094 |
| clip | margin | 1 (58) | 0 (11) | 5 / 510 | 0.072 |
| dino | top | 1 (54) | 0 (10) | 0 / 510 | 0.854 |
| lab8 | margin | 249 (341) | 36 (187) | 0 / 510 | 0.151 |
| lab16 | margin | 267 (344) | 37 (198) | 0 / 510 | 0.156 |
| dino_grid | margin | 3 (114) | 0 (32) | 3 / 510 | 0.229 |
| lat0 | margin | 228 (349) | 26 (192) | 1 / 510 | 0.122 |
| lat0_hp | z | 248 (337) | 0 (211) | 0 / 510 | 17.496 |
| inv481 | margin | 303 (358) | 61 (278) | 2 / 510 | 0.061 |
| inv481_hp | margin | 335 (353) | 227 (259) | 4 / 510 | 0.017 |
| inv681 | margin | 340 (360) | 207 (315) | 1 / 510 | 0.032 |
| inv681_hp | top | 339 (352) | 233 (255) | 1 / 510 | 0.043 |
| inv881 | margin | 358 (360) | 281 (333) | 1 / 510 | 0.015 |
| inv881_hp | top | 328 (350) | 230 (251) | 0 / 510 | 0.043 |
| inv | z | 338 (360) | 234 (331) | 1 / 510 | 4.938 |
| inv_hp | margin | 335 (353) | 231 (257) | 4 / 510 | 2.761 |
| layout | margin | 89 (263) | 8 (109) | 6 / 510 | 1.812 |
| cheap | margin | 230 (316) | 19 (94) | 4 / 510 | 1.421 |
| inv_both | margin | 351 (359) | 244 (307) | 0 / 510 | 2.610 |
| all **(adopted)** | z | 356 (360) | 246 (304) | 2 / 510 | 5.545 |

## Adopted method: `all`, score `z`

Fixed before this run. Linked 602 of 720 source queries; 2 false links on 510 test negative queries (1 of 80 photos; 0 of the false links were AI-edited negatives).

| AI edit | none | jpeg75 | reshare |
|---|---|---|---|
| sd15@0.7/oil | 60 (60) of 60 | 60 (60) of 60 | 57 (60) of 60 |
| sd15@0.7/photo | 60 (60) of 60 | 60 (60) of 60 | 59 (60) of 60 |
| sd15@0.9/oil | 56 (60) of 60 | 56 (60) of 60 | 7 (29) of 60 |
| sd15@0.9/photo | 59 (60) of 60 | 56 (59) of 60 | 12 (36) of 60 |

## Best combinations found by search (chosen on these sources: optimistic)

| methods | score | 0.7 linked (top-1) | 0.9 linked (top-1) | false links (test) |
|---|---|---|---|---|
| lab8 + lab16 + inv + inv_hp | margin | 357 (360) | 247 (322) | 0 |
| lab16 + dino_grid + inv + inv_hp | z | 354 (360) | 247 (314) | 3 |
| lab8 + dino_grid + inv + inv_hp | z | 353 (360) | 245 (313) | 2 |
| clip + lab8 + inv + inv_hp | margin | 355 (360) | 242 (318) | 0 |
| lab8 + dino_grid + inv + inv_hp | top | 353 (360) | 244 (313) | 2 |
| lab16 + dino_grid + inv + inv_hp | top | 354 (360) | 243 (314) | 2 |
| clip + lab16 + inv + inv_hp | margin | 355 (360) | 241 (321) | 0 |
| lab8 + lab16 + inv + inv_hp | top | 354 (360) | 242 (322) | 0 |
| inv + inv_hp | margin | 351 (359) | 244 (307) | 0 |
| lab8 + lab16 + inv + inv_hp | z | 353 (360) | 241 (322) | 0 |
| clip + lab16 + inv + inv_hp | top | 352 (360) | 242 (321) | 1 |
| phash + lab8 + inv + inv_hp | top | 353 (360) | 240 (309) | 0 |

## Setup

- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources protected with `pipeline.protect` before the AI saw them
- AI edit: SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) img2img, 25 steps, CFG 7.5, strengths 0.7, 0.9; prompts: photo = "a high quality photograph"; oil = "an oil painting, impressionist style"
- shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)
- DDIM inversion: empty prompt, no guidance, 22 steps along img2img's own 25-step grid, read out at t = 481, 681, 881
- registry views for spatial methods: full, centre 90/80/70%, four 80% corners
- z-scores: each method's 500 scores standardised per query; fusions average those
- GPU time 42 min on NVIDIA L4 across 3 containers (model loading included), about $0.56 at Modal's L4 list price of $0.80/h, paid from free monthly credit (CPU download steps are extra and small)
