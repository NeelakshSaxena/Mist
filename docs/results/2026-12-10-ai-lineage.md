# AI lineage test

2026-12-10 08:07 UTC on NVIDIA L4. GitHub Actions run 48496416407, commit dcf95ea on lineage/prototype.

Can Mist tell which registered photo an AI-generated image was made from? 60 Mist-protected photos were edited by AI; the registry also holds 440 unrelated photos, so a random guess is right 1 time in 500. 60 unregistered photos went through the same AI edits and 100 more were left untouched: these are the negatives.

## Route B: fingerprint match, no cooperation from the AI

**Linked** = the nearest registered photo is the true source *and* its similarity is above a threshold set so that no negative in the calibration half linked to anything. Cells show linked out of 60; top-1 (nearest is right, ignoring the threshold) in brackets.

**Shared as: none**

| AI edit | phash | clip | dino | clip+dino |
|---|---|---|---|---|
| sd15@0.3/photo | 54 (60) | 0 (57) | 22 (59) | 19 (60) |
| sd15@0.3/oil | 54 (60) | 0 (38) | 5 (49) | 0 (51) |
| sd15@0.5/photo | 31 (59) | 0 (43) | 6 (48) | 3 (49) |
| sd15@0.5/oil | 21 (58) | 0 (12) | 0 (18) | 0 (24) |
| sd15@0.7/photo | 3 (48) | 0 (17) | 1 (19) | 1 (19) |
| sd15@0.7/oil | 0 (44) | 0 (4) | 0 (2) | 0 (5) |
| sd15@0.9/photo | 1 (10) | 0 (3) | 0 (1) | 0 (3) |
| sd15@0.9/oil | 0 (3) | 0 (1) | 0 (1) | 0 (0) |
| sdxl-turbo@0.5/photo | 4 (46) | 0 (21) | 2 (34) | 2 (36) |
| sdxl-turbo@0.5/oil | 3 (48) | 0 (9) | 0 (15) | 0 (18) |

**Shared as: jpeg75**

| AI edit | phash | clip | dino | clip+dino |
|---|---|---|---|---|
| sd15@0.3/photo | 54 (60) | 0 (57) | 21 (58) | 20 (59) |
| sd15@0.3/oil | 54 (60) | 0 (43) | 5 (49) | 1 (52) |
| sd15@0.5/photo | 31 (59) | 0 (47) | 5 (48) | 3 (48) |
| sd15@0.5/oil | 22 (58) | 0 (16) | 0 (19) | 0 (26) |
| sd15@0.7/photo | 3 (48) | 0 (18) | 1 (17) | 1 (18) |
| sd15@0.7/oil | 0 (46) | 0 (4) | 0 (2) | 0 (5) |
| sd15@0.9/photo | 1 (9) | 0 (1) | 0 (1) | 0 (1) |
| sd15@0.9/oil | 0 (3) | 0 (0) | 0 (1) | 0 (0) |
| sdxl-turbo@0.5/photo | 4 (46) | 0 (22) | 3 (35) | 5 (36) |
| sdxl-turbo@0.5/oil | 3 (48) | 0 (9) | 0 (16) | 0 (17) |

**Shared as: reshare**

| AI edit | phash | clip | dino | clip+dino |
|---|---|---|---|---|
| sd15@0.3/photo | 49 (60) | 0 (56) | 12 (57) | 6 (59) |
| sd15@0.3/oil | 50 (60) | 0 (36) | 2 (47) | 1 (50) |
| sd15@0.5/photo | 19 (58) | 0 (35) | 5 (45) | 1 (46) |
| sd15@0.5/oil | 9 (56) | 0 (13) | 0 (15) | 0 (22) |
| sd15@0.7/photo | 1 (33) | 0 (12) | 1 (17) | 0 (17) |
| sd15@0.7/oil | 0 (30) | 0 (0) | 0 (1) | 0 (3) |
| sd15@0.9/photo | 1 (5) | 0 (0) | 0 (1) | 0 (2) |
| sd15@0.9/oil | 0 (1) | 0 (1) | 0 (1) | 0 (2) |
| sdxl-turbo@0.5/photo | 1 (40) | 0 (18) | 4 (35) | 4 (39) |
| sdxl-turbo@0.5/oil | 1 (37) | 0 (8) | 0 (14) | 0 (14) |

**False links on held-out negatives** (photos the threshold never saw):

| method | threshold (cosine) | false links / queries | photos with any false link |
|---|---|---|---|
| phash | 0.609 | 0 / 1050 | 0 / 80 |
| clip | 0.969 | 0 / 1050 | 0 / 80 |
| dino | 0.850 | 0 / 1050 | 0 / 80 |
| clip+dino | 0.878 | 0 / 1050 | 0 / 80 |

## Route A: stamped by the generator (cooperative)

The 60 SD 1.5 @ 0.5 "photo" outputs were recorded with `lineage.record_derivative()` (signed record pointing at the source + a lineage watermark), then traced with `lineage.trace()` (CLIP+DINOv2 index as the fallback).

| shared as | proven by stamp | linked by fingerprint | wrong source | not found |
|---|---|---|---|---|
| none | 60/60 | 0/60 | 0 | 0 |
| jpeg75 | 60/60 | 0/60 | 0 | 0 |
| reshare | 9/60 | 27/60 | 0 | 24 |
| regenerated_sd15@0.3 | 0/60 | 29/60 | 0 | 31 |

Stamp strength 4.0-5.0, PSNR vs the AI output 41.2 dB on average; registry chain verifies: True.

## Context: does the source photo's own watermark survive the AI edit?

| AI edit | source mark still verified |
|---|---|
| sd15@0.3/photo | 0/60 |
| sd15@0.3/oil | 0/60 |
| sd15@0.5/photo | 0/60 |
| sd15@0.5/oil | 0/60 |
| sd15@0.7/photo | 0/60 |
| sd15@0.7/oil | 0/60 |
| sd15@0.9/photo | 0/60 |
| sd15@0.9/oil | 0/60 |
| sdxl-turbo@0.5/photo | 0/60 |
| sdxl-turbo@0.5/oil | 0/60 |

## Setup

- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources protected with `pipeline.protect` before the AI saw them
- SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) img2img, 25 steps, CFG 7.5; SDXL-Turbo (`stabilityai/sdxl-turbo`) img2img, 2 steps, CFG 0; prompts: photo = "a high quality photograph"; oil = "an oil painting, impressionist style"
- re-share = centre crop 80%, 0.5x downscale, JPEG 75
- embeddings: CLIP `openai/clip-vit-large-patch14`, DINOv2 `facebook/dinov2-base` (CLS); clip+dino = mean of the two cosines; phash = Mist's current multi-view pHash finder
- threshold: maximum score of any negative query with an even index; false links counted on odd-index negatives only
- GPU time 32.9 min on one NVIDIA L4 (model loading excluded), about $0.44 at Modal's L4 list price of $0.80/h, paid from free monthly credit (the CPU download step is extra and small)

Sample size: 60 sources per cell, so a cell's 95% interval is roughly +/-10 points near the middle and +/-5 near the ends. The false-link check uses 80 held-out photos: zero false links there bounds the rate at about 1 in 30 photos (95%), not 1 in 100,000.
