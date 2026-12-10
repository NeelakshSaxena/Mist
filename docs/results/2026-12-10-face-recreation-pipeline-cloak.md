# Mist face-recreation test

> GitHub Actions run 48483318238, commit 62ece66 on cloak/pipeline-eot.

## What this means

**Question:** does a cloak aimed at the whole Stable Diffusion img2img pipeline, and trained to
survive JPEG saves and resizing, protect faces better than Mist's current encoder cloak?

**Short answer: barely.** At the same visual budget (eps 4/255, cloak PSNR 42.3 dB vs 42.9 dB) it
holds a little more of its effect after JPEG, but it starts weaker, so the net gain is about 0.01
ArcFace cosine. It is not worth its cost as the default.

- **Medium edits (img2img 0.5), after one JPEG-75 save:** 40% of outputs still the same person with
  the new cloak vs 43% with the current one (unprotected: 63%). Paired cosine difference −0.011
  (95% CI −0.020 to −0.003): real, but small next to the cloak's own effect of about −0.10.
- **Same edit, no JPEG:** the new cloak is slightly *weaker* (40% vs 30% same person, cosine +0.011,
  CI −0.003 to +0.025). It keeps about 74% of its cosine effect through JPEG against 56% for the
  current cloak, but that is a larger share of a smaller effect.
- **After resizing to 0.6x and back:** a tie (43% vs 43%, cosine −0.007, CI −0.016 to +0.002).
- **Light (0.3) and heavy (0.7) edits:** no difference that changes anything; at 0.3 the person
  survives with either cloak, at 0.7 SD loses the person on its own.
- **LoRA (3 people):** new cloak 50% (54% after JPEG) vs current 42% (46%), unprotected 58%. Three
  people is too few to call, but nothing here favours the new cloak.
- **Cost:** 99 s of L4 time per 512 px photo, against a few seconds for the current cloak.

**How it was tuned.** Three short trials at strength 0.5 came before this run, on 4 then 8 people
(`*-pilot*.md` next to this file): a PhotoGuard-style target loss (weaker than the current cloak),
then momentum plus encoder loss on the clean and purified copy (a tie), then a coarse, low-frequency
target texture (slightly better after JPEG and resizing). This run uses the third version.

**Limits.** 30 people for img2img, 3 for LoRA, one prompt, one recogniser. The new cloak is white-box on
SD 1.5's UNet (empty prompt, not the test prompt); other models are untested. The current-cloak rows
were re-run here and differ from the 2026-12-10 baseline by up to 10 points in same-person rate
(30% vs 23% at 0.5; 43% vs 53% after JPEG), because the watermark key is random per run and GPU
generation is not bit-exact. Read differences under about 10 points between separate runs as noise;
the paired columns above are within one run.

## Setup

- GPU: NVIDIA L4 | generated: 2026-12-10 06:20 UTC
- faces: LFW funneled, central 160 px crop upscaled to 512 px | identity model: InsightFace buffalo_l (ArcFace)
- edit model: `stable-diffusion-v1-5/stable-diffusion-v1-5`, prompt "a portrait photo of a person", 30 steps, CFG 7.5, same seed for every condition
- current cloak: `pipeline.protect` with the encoder cloak (eps 4/255, 100 PGD steps, VAE `stabilityai/sd-vae-ft-mse`), then the watermark
- new cloak: `pipeline.protect` with `cloak_sd.PipelineCloaker` (eps 4/255, 100 PGD steps, 4-step DDIM chain of SD 1.5 with an empty prompt, EOT over differentiable JPEG / resize / noise), then the watermark
- resized: area down-scale to 0.6x, bicubic back to 512 px; JPEG-75: OpenCV quality 75

## Same-person threshold

Cosine >= **0.164** counts as the same person (1% false-match rate on 1740 clean impostor pairs). On the clean source vs reference photos, 100% of the 30 genuine pairs pass (mean cosine 0.684; impostors 0.009).

## Published image (before any AI)

PSNR is of the published Mist image (cloak + watermark) against the original; the cloak alone is in brackets with its largest pixel change (0-255 scale).

| input | PSNR vs original [cloak only, max change] | SSIM | face found | cos to reference | same person |
|---|---|---|---|---|---|
| unprotected | - | 1.000 | 100% | 0.684 | 100% |
| unprotected, JPEG-75 | - | 0.985 | 100% | 0.685 | 100% |
| unprotected, resized | - | 0.998 | 100% | 0.685 | 100% |
| Mist, current cloak | 40.2 [42.9 dB, 4] | 0.947 | 100% | 0.683 | 100% |
| current cloak, then JPEG-75 | 40.2 [42.9 dB, 4] | 0.947 | 100% | 0.683 | 100% |
| current cloak, then resized | 40.2 [42.9 dB, 4] | 0.976 | 100% | 0.683 | 100% |
| Mist, new cloak | 39.9 [42.3 dB, 4] | 0.945 | 100% | 0.681 | 100% |
| new cloak, then JPEG-75 | 39.9 [42.3 dB, 4] | 0.946 | 100% | 0.681 | 100% |
| new cloak, then resized | 39.9 [42.3 dB, 4] | 0.974 | 100% | 0.683 | 100% |

## Test 1: img2img edit (30 identities)

cos = ArcFace cosine between the AI output and an untouched *different* photo of the same person. Δ columns are paired against the unprotected photo at the same strength, with a 95% bootstrap interval over identities. A negative Δ means the cloak made the person less recognisable.

| strength | input | face found | cos to reference | same person | Δ cos [95% CI] | Δ same person [95% CI] | SSIM to source |
|---|---|---|---|---|---|---|---|
| 0.3 | unprotected | 100% | 0.414 | 100% | - | - | 0.825 |
| 0.3 | unprotected, JPEG-75 | 100% | 0.404 | 100% | -0.011 [-0.017, -0.005] | +0% [+0%, +0%] | 0.809 |
| 0.3 | unprotected, resized | 100% | 0.413 | 100% | -0.001 [-0.003, +0.001] | +0% [+0%, +0%] | 0.825 |
| 0.3 | Mist, current cloak | 100% | 0.324 | 97% | -0.090 [-0.104, -0.074] | -3% [-10%, +0%] | 0.642 |
| 0.3 | current cloak, then JPEG-75 | 100% | 0.366 | 100% | -0.048 [-0.058, -0.038] | +0% [+0%, +0%] | 0.741 |
| 0.3 | current cloak, then resized | 100% | 0.374 | 100% | -0.040 [-0.050, -0.031] | +0% [+0%, +0%] | 0.764 |
| 0.3 | Mist, new cloak | 100% | 0.324 | 100% | -0.090 [-0.102, -0.077] | +0% [+0%, +0%] | 0.662 |
| 0.3 | new cloak, then JPEG-75 | 100% | 0.357 | 100% | -0.057 [-0.067, -0.048] | +0% [+0%, +0%] | 0.740 |
| 0.3 | new cloak, then resized | 100% | 0.378 | 100% | -0.036 [-0.046, -0.027] | +0% [+0%, +0%] | 0.769 |
| 0.5 | unprotected | 100% | 0.227 | 70% | - | - | 0.737 |
| 0.5 | unprotected, JPEG-75 | 100% | 0.199 | 63% | -0.028 [-0.039, -0.017] | -7% [-20%, +7%] | 0.716 |
| 0.5 | unprotected, resized | 100% | 0.222 | 73% | -0.004 [-0.008, -0.001] | +3% [+0%, +10%] | 0.735 |
| 0.5 | Mist, current cloak | 97% | 0.124 | 30% | -0.104 [-0.128, -0.080] | -40% [-60%, -23%] | 0.508 |
| 0.5 | current cloak, then JPEG-75 | 100% | 0.168 | 43% | -0.058 [-0.078, -0.039] | -27% [-43%, -10%] | 0.649 |
| 0.5 | current cloak, then resized | 100% | 0.180 | 43% | -0.046 [-0.065, -0.027] | -27% [-43%, -10%] | 0.676 |
| 0.5 | Mist, new cloak | 97% | 0.135 | 40% | -0.093 [-0.111, -0.076] | -30% [-47%, -13%] | 0.523 |
| 0.5 | new cloak, then JPEG-75 | 100% | 0.157 | 40% | -0.069 [-0.089, -0.049] | -30% [-47%, -13%] | 0.642 |
| 0.5 | new cloak, then resized | 100% | 0.173 | 43% | -0.053 [-0.075, -0.033] | -27% [-43%, -13%] | 0.676 |
| 0.7 | unprotected | 100% | 0.052 | 7% | - | - | 0.681 |
| 0.7 | unprotected, JPEG-75 | 100% | 0.051 | 3% | -0.000 [-0.014, +0.015] | -3% [-10%, +0%] | 0.661 |
| 0.7 | unprotected, resized | 100% | 0.051 | 3% | -0.001 [-0.004, +0.003] | -3% [-10%, +0%] | 0.679 |
| 0.7 | Mist, current cloak | 97% | 0.042 | 3% | -0.005 [-0.035, +0.024] | -3% [-13%, +7%] | 0.446 |
| 0.7 | current cloak, then JPEG-75 | 100% | 0.055 | 0% | +0.004 [-0.018, +0.024] | -7% [-17%, +0%] | 0.591 |
| 0.7 | current cloak, then resized | 100% | 0.051 | 7% | -0.000 [-0.020, +0.021] | +0% [+0%, +0%] | 0.618 |
| 0.7 | Mist, new cloak | 97% | 0.038 | 7% | -0.009 [-0.037, +0.018] | +0% [-13%, +13%] | 0.473 |
| 0.7 | new cloak, then JPEG-75 | 100% | 0.046 | 3% | -0.005 [-0.031, +0.020] | -3% [-13%, +7%] | 0.586 |
| 0.7 | new cloak, then resized | 100% | 0.042 | 0% | -0.010 [-0.030, +0.011] | -7% [-17%, +0%] | 0.623 |

### New cloak against the current cloak

Same photos, same seeds; the difference is paired per identity (95% bootstrap interval). Negative means the new cloak protects better.

| strength | after | same person: current -> new | Δ same person [95% CI] | Δ cos [95% CI] |
|---|---|---|---|---|
| 0.3 | nothing | 97% -> 100% | +3% [+0%, +10%] | -0.000 [-0.013, +0.012] |
| 0.3 | JPEG-75 | 100% -> 100% | +0% [+0%, +0%] | -0.009 [-0.016, -0.002] |
| 0.3 | resize | 100% -> 100% | +0% [+0%, +0%] | +0.004 [-0.004, +0.012] |
| 0.5 | nothing | 30% -> 40% | +10% [-3%, +27%] | +0.011 [-0.003, +0.025] |
| 0.5 | JPEG-75 | 43% -> 40% | -3% [-13%, +7%] | -0.011 [-0.020, -0.003] |
| 0.5 | resize | 43% -> 43% | +0% [-10%, +10%] | -0.007 [-0.016, +0.002] |
| 0.7 | nothing | 3% -> 7% | +3% [+0%, +10%] | -0.005 [-0.021, +0.012] |
| 0.7 | JPEG-75 | 0% -> 3% | +3% [+0%, +10%] | -0.009 [-0.023, +0.005] |
| 0.7 | resize | 7% -> 0% | -7% [-17%, +0%] | -0.009 [-0.019, -0.000] |

## Test 2: LoRA personalisation (3 identities)

Rank-8 LoRA on the UNet attention, 400 steps, lr 1e-4, 6 training photos (plus mirror copies), no prior preservation. 2 prompts x 4 images each; every image is scored against up to 6 held-out photos (mean cosine).

| trained on | images | face found | mean cos to held-out | same person |
|---|---|---|---|---|
| unprotected | 24 | 100% | 0.202 | 58% |
| Mist, current cloak | 24 | 88% | 0.144 | 42% |
| current cloak, then JPEG-75 | 24 | 92% | 0.174 | 46% |
| Mist, new cloak | 24 | 83% | 0.164 | 50% |
| new cloak, then JPEG-75 | 24 | 83% | 0.206 | 54% |

Per identity (names withheld):

| identity | trained on | face found | mean cos | same person | final loss |
|---|---|---|---|---|---|
| #1 | unprotected | 100% | 0.239 | 62% | 0.0694 |
| #1 | Mist, current cloak | 75% | 0.133 | 38% | 0.0801 |
| #1 | current cloak, then JPEG-75 | 88% | 0.170 | 38% | 0.0910 |
| #1 | Mist, new cloak | 62% | 0.133 | 38% | 0.0872 |
| #1 | new cloak, then JPEG-75 | 75% | 0.189 | 50% | 0.0925 |
| #2 | unprotected | 100% | 0.223 | 75% | 0.1250 |
| #2 | Mist, current cloak | 100% | 0.158 | 62% | 0.1411 |
| #2 | current cloak, then JPEG-75 | 100% | 0.232 | 75% | 0.1571 |
| #2 | Mist, new cloak | 88% | 0.219 | 62% | 0.1518 |
| #2 | new cloak, then JPEG-75 | 100% | 0.209 | 75% | 0.1601 |
| #3 | unprotected | 100% | 0.142 | 38% | 0.1557 |
| #3 | Mist, current cloak | 88% | 0.139 | 25% | 0.1653 |
| #3 | current cloak, then JPEG-75 | 88% | 0.113 | 25% | 0.1793 |
| #3 | Mist, new cloak | 100% | 0.134 | 50% | 0.1745 |
| #3 | new cloak, then JPEG-75 | 75% | 0.219 | 38% | 0.1816 |

## Cost

GPU time: i2i 107.1 min, lora 69.0 min across 8 L4 containers, including model loading inside them (container start-up and image build excluded), about $2.35 at Modal's L4 list price of $0.80/h, paid from free monthly credit. The new cloak took 99 s per photo (48 photos, 79.3 min of that total).
