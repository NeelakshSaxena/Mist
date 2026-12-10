# AI lineage when the editing model is closed: full test

2026-12-10 11:45 UTC on NVIDIA L4. GitHub Actions run 48532750174, commit f7e157c on lineage/closed-models.

Nano Banana and ChatGPT do not publish their weights, so Mist's DDIM-inversion tracer cannot run on their edits. This test stands in for them with open models Mist never inverts (SDXL-Turbo, SD-Turbo) and tries to **rebuild a likely original** with open tools (InstructPix2Pix "undo", caption + depth ControlNet redraw), then looks the rebuilt guess up in a 500-photo registry (random guess: 1 in 500). 60 sources (registry photos 60-119, the heavy test's full-phase sources and seeds) and 1200 unrelated photos, each shared once AI-edited and once untouched: 300 set the cut-off only, 900 count false links only.

Cells: **linked** (right photo on top *and* above the cut-off), top-1 correct in brackets. Cut-off = highest score any calibration negative reached; false links are counted on separate test negatives (unrelated photos, half AI-edited by the same stand-ins, all rebuilt the same way).

## Headline (test half: sources 30-59, never used to choose anything)

Chosen on the development half: `lab16 + inv + inv_hp + edge32`, score `margin`.

| method | sd-turbo@0.7 | sd-turbo@0.9 | sdxl-turbo@0.7 | sdxl-turbo@0.9 | linked of 720 | false links / test queries |
|---|---|---|---|---|---|---|
| phash (Mist default) | 26 (90) | 1 (13) | 6 (20) | 0 (0) | 33 | 15 / 1800 |
| adopt (current best, inversion) | 174 (180) | 112 (166) | 24 (102) | 0 (21) | 310 | 1 / 1800 |
| **chosen rebuild fusion** | 175 (180) | 115 (163) | 37 (95) | 0 (14) | 327 | 3 / 1800 |

180 queries per column (30 sources x 2 prompts x 3 ways of sharing).

## Every method, all 60 sources

Named methods and fusions were fixed before the run; the score type shown is the best on the development half (pHash and `adopt` keep the heavy test's `margin`). Numbers on all 60 sources (360 queries per column) are comparable with the heavy test's SDXL-Turbo columns.

| method | score | sd-turbo@0.7 | sd-turbo@0.9 | sdxl-turbo@0.7 | sdxl-turbo@0.9 | linked | false links / test queries |
|---|---|---|---|---|---|---|---|
| phash | margin | 65 (202) | 1 (15) | 6 (31) | 0 (0) | 72 | 15 / 1800 |
| ip2p_phash | z | 80 (199) | 3 (15) | 9 (28) | 0 (0) | 92 | 5 / 1800 |
| ctrl_phash | z | 18 (89) | 0 (13) | 3 (20) | 0 (1) | 21 | 5 / 1800 |
| clip | top | 0 (60) | 0 (3) | 0 (22) | 0 (4) | 0 | 2 / 1800 |
| dino | z | 3 (62) | 0 (3) | 0 (22) | 0 (5) | 3 | 7 / 1800 |
| lab8 | margin | 188 (329) | 12 (173) | 25 (217) | 0 (30) | 225 | 0 / 1800 |
| lab16 | margin | 169 (332) | 2 (185) | 16 (217) | 0 (27) | 187 | 1 / 1800 |
| dino_grid | top | 7 (140) | 0 (18) | 0 (58) | 0 (3) | 7 | 6 / 1800 |
| lat0 | margin | 150 (342) | 9 (200) | 19 (178) | 0 (36) | 178 | 1 / 1800 |
| lat0_hp | z | 202 (348) | 0 (236) | 0 (31) | 0 (0) | 202 | 0 / 1800 |
| inv481 | margin | 241 (349) | 8 (277) | 12 (196) | 0 (40) | 261 | 0 / 1800 |
| inv481_hp | z | 293 (352) | 121 (262) | 1 (22) | 0 (1) | 415 | 3 / 1800 |
| inv681 | z | 295 (359) | 144 (318) | 54 (214) | 3 (33) | 496 | 1 / 1800 |
| inv681_hp | margin | 321 (346) | 215 (258) | 0 (11) | 0 (1) | 536 | 4 / 1800 |
| inv881 | z | 334 (360) | 232 (335) | 61 (224) | 0 (26) | 627 | 1 / 1800 |
| inv881_hp | top | 314 (341) | 219 (256) | 0 (9) | 0 (1) | 533 | 3 / 1800 |
| depth16 | margin | 18 (94) | 3 (13) | 6 (47) | 0 (4) | 27 | 2 / 1800 |
| edge32 | top | 3 (88) | 0 (14) | 0 (40) | 0 (1) | 3 | 9 / 1800 |
| ip2p_clip | top | 3 (61) | 0 (4) | 0 (22) | 0 (0) | 3 | 2 / 1800 |
| ip2p_dino | z | 3 (61) | 0 (1) | 0 (23) | 0 (7) | 3 | 15 / 1800 |
| ip2p_lab8 | margin | 149 (262) | 14 (97) | 23 (152) | 0 (24) | 186 | 8 / 1800 |
| ip2p_lab16 | margin | 135 (282) | 5 (123) | 9 (167) | 0 (22) | 149 | 0 / 1800 |
| ip2p_dino_grid | z | 1 (133) | 0 (24) | 0 (58) | 0 (3) | 1 | 1 / 1800 |
| ip2p_lat0 | margin | 174 (313) | 10 (145) | 24 (146) | 0 (16) | 208 | 2 / 1800 |
| ip2p_edge32 | top | 0 (56) | 0 (11) | 0 (33) | 0 (1) | 0 | 7 / 1800 |
| ctrl_clip | top | 2 (42) | 0 (1) | 0 (24) | 0 (3) | 2 | 2 / 1800 |
| ctrl_dino | top | 0 (52) | 0 (2) | 0 (16) | 0 (5) | 0 | 3 / 1800 |
| ctrl_lab8 | margin | 86 (264) | 8 (102) | 16 (128) | 0 (22) | 110 | 1 / 1800 |
| ctrl_lab16 | margin | 136 (271) | 16 (115) | 24 (127) | 0 (17) | 176 | 2 / 1800 |
| ctrl_dino_grid | z | 1 (118) | 0 (21) | 0 (49) | 0 (3) | 1 | 2 / 1800 |
| ctrl_lat0 | margin | 34 (255) | 2 (107) | 8 (134) | 0 (21) | 44 | 0 / 1800 |
| ctrl_edge32 | top | 1 (60) | 1 (13) | 0 (26) | 0 (2) | 2 | 6 / 1800 |
| inv | margin | 337 (360) | 233 (335) | 58 (215) | 3 (33) | 631 | 1 / 1800 |
| inv_hp | z | 299 (352) | 133 (260) | 1 (20) | 0 (1) | 433 | 3 / 1800 |
| adopt | margin | 344 (360) | 215 (330) | 31 (222) | 0 (30) | 590 | 1 / 1800 |
| structure | margin | 78 (267) | 0 (97) | 25 (163) | 0 (19) | 103 | 4 / 1800 |
| undo | margin | 10 (213) | 0 (55) | 0 (107) | 0 (13) | 10 | 2 / 1800 |
| regen | top | 5 (192) | 0 (45) | 0 (97) | 0 (14) | 5 | 1 / 1800 |
| rebuild_all | margin | 22 (260) | 0 (71) | 3 (147) | 0 (18) | 25 | 2 / 1800 |
| adopt+structure | margin | 333 (360) | 153 (325) | 45 (225) | 0 (28) | 531 | 1 / 1800 |
| adopt+rebuild | margin | 328 (359) | 106 (320) | 26 (230) | 0 (33) | 460 | 1 / 1800 |

## Search on the development half (sources 0-29, calibration negatives only)

| methods | score | dev linked | dev top-1 |
|---|---|---|---|
| lab16 + inv + inv_hp + edge32 | margin | 308 | 452 |
| lat0 + inv + inv_hp + edge32 | margin | 307 | 438 |
| lab8 + inv + inv_hp + edge32 | margin | 305 | 451 |
| inv + inv_hp + edge32 + ip2p_lat0 | margin | 303 | 421 |
| lab16 + inv + inv_hp | margin | 302 | 455 |
| inv + inv_hp + depth16 + ctrl_lab16 | margin | 302 | 441 |
| phash + lab8 + inv + inv_hp | margin | 302 | 437 |
| phash + lab16 + inv + inv_hp | margin | 302 | 437 |
| inv | margin | 301 | 472 |
| lat0 + inv + inv_hp + ctrl_lab16 | margin | 301 | 466 |

## Setup

- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources protected with `pipeline.protect` before the AI saw them
- stand-in closed editors: sdxl-turbo (`stabilityai/sdxl-turbo`), sd-turbo (`stabilityai/sd-turbo`), img2img 10 steps, CFG 0, strengths 0.7, 0.9; prompts: photo = "a high quality photograph"; oil = "an oil painting, impressionist style"
- shared as: none, JPEG 75, re-share (centre crop 80%, 0.5x, JPEG 75)
- undo rebuild: InstructPix2Pix (`timbrooks/instruct-pix2pix`), "turn this into a realistic, natural photograph", 10 steps, image guidance 1.5, text guidance 7.0
- redraw rebuild: BLIP caption (`Salesforce/blip-image-captioning-base`, style words removed) + depth (`depth-anything/Depth-Anything-V2-Small-hf`) -> SD 1.5 + depth ControlNet (`lllyasviel/control_v11f1p_sd15_depth`) img2img from the edited image, strength 0.8, 15 steps, CFG 7.0
- baseline `adopt` = lab8 + lab16 + DDIM inversion through SD 1.5 (margin), fixed by the heavy test
- development half = sources 0-29 with calibration negatives; test half = the rest with test negatives; the search tried every combination of 1-4 methods from a fixed pool
- GPU time 248 min on NVIDIA L4 across 11 containers (model loading included), about $3.31 at Modal's L4 list price of $0.80/h, paid from free monthly credit
