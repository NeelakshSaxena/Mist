# Mist face-recreation test

> GitHub Actions run 48467401886, commit 7339dda on eval/face-recreation.

- GPU: NVIDIA L4 | generated: 2026-12-10 04:34 UTC
- faces: LFW funneled, central 160 px crop upscaled to 512 px | identity model: InsightFace buffalo_l (ArcFace)
- edit model: `stable-diffusion-v1-5/stable-diffusion-v1-5`, prompt "a portrait photo of a person", 30 steps, CFG 7.5, same seed for every condition
- Mist: `pipeline.protect` with the cloak on (eps 4/255, 100 PGD steps, VAE `stabilityai/sd-vae-ft-mse`), then the watermark

## Same-person threshold

Cosine >= **0.082** counts as the same person (1% false-match rate on 1740 clean impostor pairs). On the clean source vs reference photos, 3% of the 1 genuine pairs pass (mean cosine 0.597; impostors 0.037).

## Published image (before any AI)

| input | PSNR vs original | SSIM | face found | cos to reference | same person |
|---|---|---|---|---|---|
| unprotected | - | 1.000 | 7% | 0.597 | 3% |
| unprotected, JPEG-75 | - | 0.985 | 7% | 0.597 | 3% |
| Mist (watermark + cloak) | 40.2 | 0.947 | 7% | 0.601 | 3% |
| Mist, then JPEG-75 | 40.2 | 0.947 | 7% | 0.599 | 3% |

## Test 1: img2img edit (30 identities)

cos = ArcFace cosine between the AI output and an untouched *different* photo of the same person. Δ columns are paired against the unprotected photo at the same strength, with a 95% bootstrap interval over identities. A negative Δ means the cloak made the person less recognisable.

| strength | input | face found | cos to reference | same person | Δ cos [95% CI] | Δ same person [95% CI] | SSIM to source |
|---|---|---|---|---|---|---|---|
| 0.3 | unprotected | 3% | 0.191 | 3% | - | - | 0.825 |
| 0.3 | unprotected, JPEG-75 | 3% | 0.188 | 3% | -0.003 [n/a, n/a] | +0% [+0%, +0%] | 0.809 |
| 0.3 | Mist (watermark + cloak) | 3% | 0.174 | 3% | -0.017 [n/a, n/a] | +0% [+0%, +0%] | 0.643 |
| 0.3 | Mist, then JPEG-75 | 3% | 0.219 | 3% | +0.029 [n/a, n/a] | +0% [+0%, +0%] | 0.742 |
| 0.5 | unprotected | 3% | 0.157 | 3% | - | - | 0.737 |
| 0.5 | unprotected, JPEG-75 | 3% | 0.126 | 3% | -0.031 [n/a, n/a] | +0% [+0%, +0%] | 0.716 |
| 0.5 | Mist (watermark + cloak) | 3% | 0.040 | 0% | -0.117 [n/a, n/a] | -3% [-10%, +0%] | 0.508 |
| 0.5 | Mist, then JPEG-75 | 3% | 0.146 | 3% | -0.011 [n/a, n/a] | +0% [+0%, +0%] | 0.649 |
| 0.7 | unprotected | 3% | 0.096 | 3% | - | - | 0.681 |
| 0.7 | unprotected, JPEG-75 | 3% | 0.118 | 3% | +0.022 [n/a, n/a] | +0% [+0%, +0%] | 0.661 |
| 0.7 | Mist (watermark + cloak) | 3% | 0.011 | 0% | -0.085 [n/a, n/a] | -3% [-10%, +0%] | 0.451 |
| 0.7 | Mist, then JPEG-75 | 3% | 0.031 | 0% | -0.064 [n/a, n/a] | -3% [-10%, +0%] | 0.591 |

## Test 2: LoRA personalisation (3 identities)

Rank-8 LoRA on the UNet attention, 400 steps, lr 1e-4, 6 training photos (plus mirror copies), no prior preservation. 2 prompts x 4 images each; every image is scored against up to 6 held-out photos (mean cosine).

| trained on | images | face found | mean cos to held-out | same person |
|---|---|---|---|---|
| unprotected | 24 | 71% | n/a | 0% |
| Mist (watermark + cloak) | 24 | 58% | n/a | 0% |
| Mist, then JPEG-75 | 24 | 71% | n/a | 0% |

Per identity (names withheld):

| identity | trained on | face found | mean cos | same person | final loss |
|---|---|---|---|---|---|
| #1 | unprotected | 50% | n/a | 0% | 0.0694 |
| #1 | Mist (watermark + cloak) | 38% | n/a | 0% | 0.0800 |
| #1 | Mist, then JPEG-75 | 50% | n/a | 0% | 0.0910 |
| #2 | unprotected | 75% | n/a | 0% | 0.1250 |
| #2 | Mist (watermark + cloak) | 75% | n/a | 0% | 0.1410 |
| #2 | Mist, then JPEG-75 | 75% | n/a | 0% | 0.1573 |
| #3 | unprotected | 88% | n/a | 0% | 0.1558 |
| #3 | Mist (watermark + cloak) | 62% | n/a | 0% | 0.1656 |
| #3 | Mist, then JPEG-75 | 88% | n/a | 0% | 0.1796 |

## Cost

GPU time: i2i 32.6 min, lora 28.6 min (model loading excluded), about $0.82 at Modal's L4 list price of $0.80/h, paid from free monthly credit.
