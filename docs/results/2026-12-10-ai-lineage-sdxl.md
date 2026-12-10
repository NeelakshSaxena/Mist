# AI lineage through SDXL inversion: full test

2026-12-10 12:59 UTC on NVIDIA L4. GitHub Actions run 48546477744, commit c930c44 on lineage/closed-models.

Mist's tracer runs every query backwards through SD 1.5 (DDIM inversion). That finds most SD 1.5 edits but few SDXL ones, because SDXL has its own VAE and UNet. SDXL's weights are open, so this test adds inversion through SDXL-Turbo's UNet (`xlt`) and through the SDXL 1.0 base UNet (`xlb`), compared with the registry photos' SDXL latents, and asks whether that closes the gap (500-photo registry, random guess 1 in 500). 60 sources (registry photos 60-119, the heavy test's full-phase sources and seeds) and 1200 unrelated photos, each shared once AI-edited and once untouched: 300 set the cut-off only, 900 count false links only.

Cells: **linked** (right photo on top *and* above the cut-off), top-1 correct in brackets. Cut-off = highest score any calibration negative reached; false links are counted on separate test negatives (unrelated photos, half AI-edited by the same two models).

## Headline (test half: sources 30-59, never used to choose anything)

| method | sd15@0.7 | sd15@0.9 | sdxl-turbo@0.7 | sdxl-turbo@0.9 | linked of 720 | false links / test queries |
|---|---|---|---|---|---|---|
| phash (Mist default) | 43 (113) | 5 (23) | 6 (20) | 0 (0) | 54 | 11 / 1800 |
| adopt (current best, SD 1.5 inversion) | 177 (180) | 121 (173) | 24 (102) | 0 (21) | 322 | 1 / 1800 |
| family_max_t (named before the run) | 171 (180) | 109 (171) | 78 (156) | 0 (23) | 358 | 0 / 1800 |
| family_max_b (named before the run) | 172 (180) | 111 (172) | 83 (157) | 0 (20) | 366 | 0 / 1800 |
| **chosen**: `lab16 + inv + inv_hp + xlb_hp`, margin | 176 (179) | 129 (164) | 88 (137) | 0 (11) | 393 | 7 / 1800 |

180 queries per column (30 sources x 2 prompts x 3 ways of sharing). The score type of a named fusion is the best on the development half.

## Every method, all sources

Score type shown is the best on the development half (pHash and `adopt` keep the heavy test's `margin`). 360 queries per column; same photos and seeds as the full heavy test.

| method | score | sd15@0.7 | sd15@0.9 | sdxl-turbo@0.7 | sdxl-turbo@0.9 | linked | false links / test queries |
|---|---|---|---|---|---|---|---|
| phash | margin | 106 (240) | 5 (42) | 6 (31) | 0 (0) | 117 | 11 / 1800 |
| clip | top | 0 (73) | 0 (8) | 0 (22) | 0 (4) | 0 | 2 / 1800 |
| dino | top | 2 (57) | 0 (11) | 0 (22) | 0 (5) | 2 | 5 / 1800 |
| lab8 | margin | 198 (351) | 30 (233) | 24 (217) | 0 (30) | 252 | 0 / 1800 |
| lab16 | margin | 193 (350) | 27 (236) | 16 (217) | 0 (27) | 236 | 1 / 1800 |
| dino_grid | top | 6 (128) | 3 (31) | 0 (58) | 0 (3) | 9 | 7 / 1800 |
| lat0 | margin | 187 (341) | 28 (234) | 19 (178) | 0 (36) | 234 | 1 / 1800 |
| lat0_hp | z | 214 (340) | 0 (211) | 0 (31) | 0 (0) | 214 | 0 / 1800 |
| inv481 | margin | 265 (355) | 27 (300) | 12 (196) | 0 (40) | 304 | 0 / 1800 |
| inv481_hp | z | 305 (357) | 170 (268) | 1 (22) | 0 (1) | 476 | 2 / 1800 |
| inv681 | z | 293 (359) | 138 (329) | 45 (214) | 2 (33) | 478 | 1 / 1800 |
| inv681_hp | margin | 327 (352) | 219 (261) | 0 (11) | 0 (1) | 546 | 5 / 1800 |
| inv881 | z | 343 (359) | 270 (340) | 90 (224) | 0 (26) | 703 | 3 / 1800 |
| inv881_hp | top | 322 (348) | 218 (250) | 0 (9) | 0 (1) | 540 | 2 / 1800 |
| edge32 | margin | 5 (106) | 0 (15) | 0 (40) | 0 (1) | 5 | 6 / 1800 |
| xl_lat0 | margin | 73 (276) | 15 (156) | 18 (261) | 0 (45) | 106 | 1 / 1800 |
| xl_lat0_hp | margin | 169 (264) | 8 (34) | 212 (234) | 0 (3) | 389 | 8 / 1800 |
| xlt499 | z | 62 (316) | 13 (190) | 63 (298) | 3 (56) | 141 | 0 / 1800 |
| xlt499_hp | z | 217 (272) | 11 (39) | 214 (230) | 0 (1) | 442 | 15 / 1800 |
| xlt699 | z | 158 (341) | 18 (216) | 123 (305) | 7 (70) | 306 | 0 / 1800 |
| xlt699_hp | z | 196 (268) | 4 (41) | 201 (227) | 0 (0) | 401 | 6 / 1800 |
| xlt899 | z | 210 (343) | 28 (234) | 187 (308) | 5 (51) | 430 | 1 / 1800 |
| xlt899_hp | z | 194 (267) | 5 (38) | 192 (223) | 0 (0) | 391 | 5 / 1800 |
| xlb499 | z | 80 (325) | 15 (203) | 71 (291) | 3 (53) | 169 | 0 / 1800 |
| xlb499_hp | z | 202 (262) | 4 (36) | 207 (228) | 0 (0) | 413 | 13 / 1800 |
| xlb699 | z | 168 (345) | 19 (227) | 136 (303) | 4 (54) | 327 | 0 / 1800 |
| xlb699_hp | top | 181 (253) | 3 (31) | 198 (224) | 0 (1) | 382 | 13 / 1800 |
| xlb899 | z | 300 (348) | 107 (247) | 245 (301) | 2 (41) | 654 | 4 / 1800 |
| xlb899_hp | top | 177 (249) | 2 (27) | 193 (222) | 0 (1) | 372 | 14 / 1800 |
| inv | margin | 346 (359) | 261 (339) | 68 (215) | 3 (33) | 678 | 2 / 1800 |
| inv_hp | z | 309 (356) | 186 (267) | 1 (20) | 0 (1) | 496 | 2 / 1800 |
| xlt | margin | 198 (346) | 23 (227) | 176 (308) | 6 (64) | 403 | 1 / 1800 |
| xlt_hp | top | 210 (272) | 6 (41) | 211 (229) | 0 (0) | 427 | 12 / 1800 |
| xlb | margin | 243 (348) | 33 (232) | 201 (304) | 6 (51) | 483 | 0 / 1800 |
| xlb_hp | z | 199 (262) | 4 (36) | 206 (228) | 0 (0) | 409 | 10 / 1800 |
| adopt | margin | 349 (360) | 239 (338) | 31 (222) | 0 (30) | 619 | 1 / 1800 |
| xl_turbo | top | 260 (330) | 26 (160) | 227 (275) | 0 (28) | 513 | 3 / 1800 |
| xl_base | z | 260 (329) | 28 (136) | 223 (258) | 0 (24) | 511 | 4 / 1800 |
| adopt_xlt | margin | 245 (355) | 18 (262) | 173 (308) | 0 (44) | 436 | 0 / 1800 |
| adopt_xlb | margin | 237 (355) | 20 (251) | 178 (304) | 0 (33) | 435 | 0 / 1800 |
| both_xlt | margin | 339 (360) | 199 (334) | 142 (310) | 0 (44) | 680 | 1 / 1800 |
| both_xlb | margin | 339 (359) | 196 (330) | 162 (302) | 0 (36) | 697 | 0 / 1800 |
| family_max_t | margin | 338 (360) | 208 (338) | 155 (313) | 0 (41) | 701 | 0 / 1800 |
| family_max_b | margin | 339 (360) | 211 (336) | 172 (312) | 0 (31) | 722 | 0 / 1800 |

## Search on the development half (sources 0-29, calibration negatives only)

| methods | score | dev linked | dev top-1 |
|---|---|---|---|
| lab16 + inv + inv_hp + xlb_hp | margin | 395 | 490 |
| lab8 + inv + inv_hp + xlb_hp | margin | 394 | 491 |
| inv + inv_hp + xlt_hp + xlb | top | 384 | 488 |
| inv + inv_hp + xlt + xlt_hp | margin | 383 | 494 |
| inv + inv_hp + xlt + xlt_hp | top | 382 | 494 |
| inv + inv_hp + xlb + xlb_hp | top | 382 | 489 |
| inv + inv_hp + xlt + xlb_hp | top | 380 | 495 |
| lab8 + inv + inv_hp + xlb_hp | top | 380 | 491 |
| lab16 + inv + inv_hp + xlb_hp | z | 380 | 490 |
| lab8 + inv + inv_hp + xlb_hp | z | 379 | 491 |

## Setup

- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources protected with `pipeline.protect` before the AI saw them
- edits: SD 1.5 img2img (25 steps, as in the heavy test) and SDXL-Turbo img2img (10 steps, CFG 0), strengths 0.7, 0.9; prompts: photo = "a high quality photograph"; oil = "an oil painting, impressionist style"
- shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)
- SDXL inversion: SDXL VAE in fp32 at 512 x 512, empty prompt, no guidance, DDIM along t = 19, 59, ..., 899, kept at t = 499, 699, 899; UNets: SDXL-Turbo (`stabilityai/sdxl-turbo`) and SDXL 1.0 base (`stabilityai/stable-diffusion-xl-base-1.0`)
- baseline `adopt` = lab8 + lab16 + DDIM inversion through SD 1.5 (margin), fixed by the heavy test
- development half = sources 0-29 with calibration negatives; test half = the rest with test negatives; the search tried every combination of 1-4 methods from a fixed pool plus the two named family-max fusions
- GPU time 227 min on NVIDIA L4 across 10 containers (model loading included), about $3.02 at Modal's L4 list price of $0.80/h, paid from free monthly credit
