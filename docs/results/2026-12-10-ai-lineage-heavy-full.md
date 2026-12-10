# AI lineage after heavy AI edits: full (fresh test set)

2026-12-10 10:16 UTC on NVIDIA L4. GitHub Actions run 48516896320, commit 9f644fd on lineage/heavy-edits.

Can Mist name the registered photo that an AI image was made from, when img2img ran at strength 0.7 or 0.9 and nobody stamped the output? The registry holds 500 photos, so a random guess is right 1 time in 500. Fresh test set: 60 different sources (registry photos 60-119, new seeds) and 2500 unrelated photos never used before, each shared once AI-edited and once untouched: 500 set the cut-off only, 2000 count false links only. Method and score types were fixed from the pilot before this run.

Cells: **linked** (top-1 correct and above the cut-off), with top-1 correct in brackets, out of 360 queries per column (60 sources x 2 prompts x 3 ways of sharing). Cut-off = highest score any calibration negative reached; false links are counted on separate test negatives.

| method | score (fixed from pilot) | sd15@0.7 linked (top-1) | sd15@0.9 linked (top-1) | sdxl-turbo@0.7 linked (top-1) | sdxl-turbo@0.9 linked (top-1) | false links / test queries | cut-off |
|---|---|---|---|---|---|---|---|
| phash | margin | 47 (240) | 1 (43) | 4 (31) | 0 (0) | 1 / 4000 | 0.219 |
| clip | margin | 0 (73) | 0 (8) | 0 (22) | 0 (4) | 1 / 4000 | 0.135 |
| dino | top | 3 (57) | 0 (11) | 0 (22) | 0 (5) | 10 / 4000 | 0.895 |
| lab8 | margin | 159 (351) | 18 (233) | 16 (217) | 0 (30) | 4 / 4000 | 0.237 |
| lab16 | margin | 193 (350) | 27 (236) | 16 (217) | 0 (27) | 4 / 4000 | 0.230 |
| dino_grid | margin | 1 (128) | 0 (31) | 0 (58) | 0 (3) | 1 / 4000 | 0.360 |
| lat0 | margin | 187 (341) | 28 (234) | 19 (178) | 0 (36) | 1 / 4000 | 0.167 |
| lat0_hp | z | 214 (340) | 0 (210) | 0 (31) | 0 (0) | 1 / 4000 | 23.653 |
| inv481 | margin | 264 (355) | 27 (301) | 12 (195) | 0 (40) | 0 / 4000 | 0.103 |
| inv481_hp | margin | 285 (357) | 93 (271) | 0 (22) | 0 (1) | 0 / 4000 | 0.040 |
| inv681 | margin | 305 (359) | 86 (329) | 13 (214) | 0 (33) | 0 / 4000 | 0.059 |
| inv681_hp | top | 324 (353) | 219 (262) | 0 (11) | 0 (1) | 7 / 4000 | 0.044 |
| inv881 | margin | 348 (359) | 256 (340) | 24 (225) | 0 (26) | 1 / 4000 | 0.025 |
| inv881_hp | top | 326 (348) | 222 (251) | 0 (9) | 0 (1) | 10 / 4000 | 0.041 |
| inv | z | 326 (359) | 205 (339) | 33 (215) | 2 (33) | 1 / 4000 | 6.094 |
| inv_hp | margin | 284 (357) | 91 (269) | 0 (19) | 0 (1) | 0 / 4000 | 6.589 |
| layout | margin | 20 (279) | 0 (122) | 0 (155) | 0 (17) | 3 / 4000 | 3.980 |
| cheap | margin | 157 (330) | 10 (130) | 20 (142) | 0 (10) | 6 / 4000 | 2.591 |
| inv_both | margin | 339 (359) | 231 (314) | 11 (114) | 0 (3) | 2 / 4000 | 2.968 |
| all | z | 348 (359) | 217 (327) | 48 (204) | 0 (19) | 14 / 4000 | 6.399 |
| adopt **(adopted)** | margin | 348 (360) | 237 (338) | 29 (222) | 0 (30) | 4 / 4000 | 1.967 |

## Adopted method: `adopt` = lab8 + lab16 + inv + inv_hp, score `margin`

Linked 614 of 1440 source queries; 4 false links on 4000 test negative queries (4 of 2000 photos; 1 of the false links were AI-edited negatives).

| AI edit | none | jpeg75 | reshare |
|---|---|---|---|
| sd15@0.7/oil | 60 (60) of 60 | 60 (60) of 60 | 53 (60) of 60 |
| sd15@0.7/photo | 60 (60) of 60 | 60 (60) of 60 | 55 (60) of 60 |
| sd15@0.9/oil | 58 (60) of 60 | 56 (60) of 60 | 5 (49) of 60 |
| sd15@0.9/photo | 58 (60) of 60 | 53 (60) of 60 | 7 (49) of 60 |
| sdxl-turbo@0.7/oil | 7 (39) of 60 | 4 (37) of 60 | 2 (37) of 60 |
| sdxl-turbo@0.7/photo | 7 (35) of 60 | 7 (37) of 60 | 2 (37) of 60 |
| sdxl-turbo@0.9/oil | 0 (6) of 60 | 0 (6) of 60 | 0 (3) of 60 |
| sdxl-turbo@0.9/photo | 0 (5) of 60 | 0 (4) of 60 | 0 (6) of 60 |

## Setup

- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources protected with `pipeline.protect` before the AI saw them
- AI edit: SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) img2img, 25 steps, CFG 7.5, strengths 0.7, 0.9; prompts: photo = "a high quality photograph"; oil = "an oil painting, impressionist style"
- cross-model check (full phase): SDXL-Turbo (`stabilityai/sdxl-turbo`) img2img, 10 steps, CFG 0, same strengths and prompts; the inversion still uses SD 1.5, which did not make these
- shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)
- DDIM inversion: empty prompt, no guidance, 22 steps along img2img's own 25-step grid, read out at t = 481, 681, 881
- registry views for spatial methods: full, centre 90/80/70%, four 80% corners
- z-scores: each method's 500 scores standardised per query; fusions average those
- GPU time 159 min on NVIDIA L4 across 7 containers (model loading included), about $2.12 at Modal's L4 list price of $0.80/h, paid from free monthly credit (CPU download steps are extra and small)
