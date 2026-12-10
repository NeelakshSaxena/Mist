# AI lineage test

2026-12-10 08:42 UTC on NVIDIA L4. GitHub Actions run 48502209966, commit 0baf9e9 on lineage/prototype.

Can Mist tell which registered photo an AI-generated image was made from? 60 Mist-protected photos were edited by AI; the registry also holds 440 unrelated photos, so a random guess is right 1 time in 500. 60 unregistered photos went through the same AI edits and 100 more were left untouched: these are the negatives.

## Route B: fingerprint match, no cooperation from the AI

**Linked** = the nearest registered photo is the true source *and* its score clears a threshold set so that no negative in the calibration half linked to anything. Two scores: *cos* = similarity to the best match; *margin* = how far the best match leads the runner-up. Cells: linked with cos / linked with margin (top-1: nearest is right, no threshold), out of 60.

**Shared as: none**

| AI edit | phash | clip | dino | clip+dino |
|---|---|---|---|---|
| sd15@0.3/photo | 55 / 59 (60) | 0 / 29 (56) | 25 / 20 (60) | 24 / 19 (60) |
| sd15@0.3/oil | 54 / 59 (60) | 0 / 9 (40) | 6 / 13 (50) | 1 / 11 (53) |
| sd15@0.5/photo | 28 / 56 (60) | 0 / 10 (45) | 5 / 7 (49) | 5 / 7 (50) |
| sd15@0.5/oil | 22 / 53 (58) | 0 / 1 (15) | 0 / 2 (20) | 0 / 1 (26) |
| sd15@0.7/photo | 2 / 25 (49) | 0 / 0 (16) | 1 / 0 (20) | 3 / 0 (20) |
| sd15@0.7/oil | 0 / 18 (42) | 0 / 0 (2) | 0 / 0 (2) | 0 / 0 (5) |
| sd15@0.9/photo | 1 / 2 (7) | 0 / 0 (2) | 0 / 0 (2) | 0 / 0 (3) |
| sd15@0.9/oil | 0 / 0 (2) | 0 / 0 (1) | 0 / 0 (1) | 0 / 0 (0) |
| sdxl-turbo@0.5/photo | 5 / 28 (46) | 0 / 3 (19) | 3 / 3 (34) | 4 / 3 (35) |
| sdxl-turbo@0.5/oil | 3 / 28 (45) | 0 / 2 (10) | 0 / 1 (14) | 0 / 1 (15) |

**Shared as: jpeg75**

| AI edit | phash | clip | dino | clip+dino |
|---|---|---|---|---|
| sd15@0.3/photo | 55 / 60 (60) | 0 / 29 (56) | 24 / 22 (58) | 21 / 17 (59) |
| sd15@0.3/oil | 54 / 59 (60) | 0 / 11 (42) | 5 / 12 (51) | 2 / 10 (53) |
| sd15@0.5/photo | 29 / 56 (60) | 0 / 12 (48) | 6 / 8 (48) | 3 / 7 (49) |
| sd15@0.5/oil | 21 / 53 (58) | 0 / 1 (17) | 0 / 2 (21) | 0 / 1 (28) |
| sd15@0.7/photo | 2 / 26 (51) | 0 / 0 (17) | 1 / 0 (18) | 1 / 0 (19) |
| sd15@0.7/oil | 0 / 18 (42) | 0 / 0 (5) | 0 / 0 (2) | 0 / 0 (4) |
| sd15@0.9/photo | 1 / 2 (7) | 0 / 0 (2) | 0 / 0 (1) | 0 / 0 (2) |
| sd15@0.9/oil | 0 / 0 (2) | 0 / 0 (1) | 0 / 0 (1) | 0 / 0 (0) |
| sdxl-turbo@0.5/photo | 5 / 28 (47) | 0 / 4 (21) | 3 / 3 (33) | 4 / 3 (33) |
| sdxl-turbo@0.5/oil | 3 / 29 (46) | 0 / 2 (10) | 0 / 1 (15) | 0 / 1 (15) |

**Shared as: reshare**

| AI edit | phash | clip | dino | clip+dino |
|---|---|---|---|---|
| sd15@0.3/photo | 49 / 57 (60) | 0 / 23 (52) | 13 / 16 (58) | 8 / 16 (58) |
| sd15@0.3/oil | 48 / 58 (59) | 0 / 10 (37) | 1 / 9 (49) | 0 / 9 (50) |
| sd15@0.5/photo | 15 / 51 (58) | 0 / 11 (39) | 6 / 7 (44) | 3 / 6 (47) |
| sd15@0.5/oil | 10 / 48 (56) | 0 / 1 (11) | 0 / 1 (13) | 0 / 1 (20) |
| sd15@0.7/photo | 0 / 14 (37) | 0 / 1 (14) | 0 / 0 (19) | 0 / 0 (20) |
| sd15@0.7/oil | 0 / 10 (32) | 0 / 0 (4) | 0 / 0 (1) | 0 / 0 (2) |
| sd15@0.9/photo | 1 / 0 (3) | 0 / 0 (2) | 0 / 0 (1) | 0 / 0 (1) |
| sd15@0.9/oil | 0 / 0 (2) | 0 / 0 (1) | 0 / 0 (1) | 0 / 0 (2) |
| sdxl-turbo@0.5/photo | 1 / 19 (38) | 0 / 3 (20) | 2 / 3 (35) | 2 / 2 (34) |
| sdxl-turbo@0.5/oil | 2 / 21 (36) | 0 / 2 (9) | 0 / 1 (15) | 0 / 1 (16) |

**False links on held-out negatives** (photos the threshold never saw):

| method | score | threshold | false links / queries | photos with any false link | linked, all cells |
|---|---|---|---|---|---|
| phash | cos | 0.609 | 0 / 1050 | 0 / 80 | 466 |
| phash | margin | 0.109 | 12 / 1050 | 4 / 80 | 937 |
| clip | cos | 0.969 | 0 / 1050 | 0 / 80 | 0 |
| clip | margin | 0.072 | 8 / 1050 | 4 / 80 | 164 |
| dino | cos | 0.850 | 0 / 1050 | 0 / 80 | 101 |
| dino | margin | 0.386 | 3 / 1050 | 1 / 80 | 131 |
| clip+dino | cos | 0.878 | 0 / 1050 | 0 / 80 | 81 |
| clip+dino | margin | 0.261 | 3 / 1050 | 1 / 80 | 116 |

## Route A: stamped by the generator (cooperative)

The 60 SD 1.5 @ 0.5 "photo" outputs were recorded with `lineage.record_derivative()` (signed record pointing at the source + a lineage watermark), then traced with `lineage.trace()`.

| shared as | proven by stamp | linked by pHash | linked by CLIP+DINOv2 | wrong source | not found |
|---|---|---|---|---|---|
| none | 60/60 | 0/60 | 0/60 | 0 | 0 |
| jpeg75 | 60/60 | 0/60 | 0/60 | 0 | 0 |
| reshare | 10/60 | 50/60 | 0/60 | 0 | 0 |
| regenerated_sd15@0.3 | 0/60 | 59/60 | 1/60 | 0 | 0 |

Fallbacks used the registry's pHash (margin score) first, then CLIP+DINOv2 (margin score), each with the threshold from Route B. The registry holds the sources, the distractors and the 60 recorded AI outputs.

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

## What this means

*Written after the run; the tables above are generated.*

- **Cooperative lineage works where it should.** When the generator records its output with
  `lineage.record_derivative()`, every copy shared as is or as JPEG 75 is *proven* to come from its
  source (60/60). A small, cropped re-share loses the stamp (10/60), and one more img2img pass
  removes it completely (0/60), but the fingerprint fallback then still finds the right source
  (50/60 and 59/60), with no wrong answers.
- **Without cooperation, the plain pHash beats CLIP and DINOv2.** img2img keeps the layout and
  low frequencies of the photo, which is what pHash measures; CLIP and DINOv2 global embeddings
  match *similar-looking* photos and lose to the 440 distractors (top-1 at SD 1.5 @ 0.5 "oil":
  pHash 58/60, CLIP+DINOv2 26/60). This goes against the roadmap's assumption that a learned
  descriptor would be stronger; for this use it is not, at least not as a global embedding.
- **The cut-off matters more than the fingerprint.** pHash ranks the right source first almost
  always up to strength 0.5, but an absolute-similarity cut-off strict enough to reject every
  negative links only 28/60 at 0.5. Scoring *how far the best original leads the runner-up*
  (margin) keeps most of them.
- **False links are not solved yet.** With the margin cut-off taken from one half of the
  negatives, the other half produced 12 false links on 4 of 80 photos (the reverse split: 0).
  Raising it by a few bits to 17 of 256 (`lineage.PHASH_MARGIN_DEFAULT`) gives 0 false links on
  all 160 negative photos (2,100 queries) and links, out of 60: SD 1.5 @ 0.3: 59 / 59;
  @ 0.5: 54 photo, 52 oil (47 / 37 after re-share); @ 0.7: 17 / 12; SDXL-Turbo @ 0.5: 24 / 21.
  That cut-off was chosen after seeing every negative, so it is not a measured false-link rate:
  it needs thousands of fresh negatives before any claim.
- **Strength 0.7 and above is mostly out of reach**, by any method here (top-1 at 0.9: 7/60 at best).
- One untouched negative photo matched a registered photo strongly on DINOv2 (margin 0.65); it is
  probably a near-duplicate scene in the Unsplash set, but the photos stay in the container, so
  this is not checked.
- The source photo's own Mist watermark was gone after every AI edit (0/60 in all ten settings),
  which is why lineage cannot rest on it.

## Setup

- photos: Unsplash Lite (research use, not redistributed), 512 x 512 centre crops; sources protected with `pipeline.protect` before the AI saw them
- SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) img2img, 25 steps, CFG 7.5; SDXL-Turbo (`stabilityai/sdxl-turbo`) img2img, 2 steps, CFG 0; prompts: photo = "a high quality photograph"; oil = "an oil painting, impressionist style"
- re-share = centre crop 80%, 0.5x downscale, JPEG 75
- embeddings: CLIP `openai/clip-vit-large-patch14`, DINOv2 `facebook/dinov2-base` (CLS); clip+dino = mean of the two cosines; phash = Mist's current multi-view pHash finder
- threshold: maximum score of any negative query with an even index; false links counted on odd-index negatives only; margin = best score minus second-best over the 500 registered photos
- GPU time 30.3 min on one NVIDIA L4 (model loading excluded), about $0.40 at Modal's L4 list price of $0.80/h, paid from free monthly credit (the CPU download step is extra and small)

Sample size: 60 sources per cell, so a cell's 95% interval is roughly +/-10 points near the middle and +/-5 near the ends. The false-link check uses 80 held-out photos: zero false links there bounds the rate at about 1 in 30 photos (95%), not 1 in 100,000.
