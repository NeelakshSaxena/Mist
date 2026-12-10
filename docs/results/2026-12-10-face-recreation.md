# Mist face-recreation test

> GitHub Actions run 48473165220, commit f408453 on eval/face-recreation.

- GPU: NVIDIA L4 | generated: 2026-12-10 05:13 UTC
- faces: LFW funneled, central 160 px crop upscaled to 512 px | identity model: InsightFace buffalo_l (ArcFace)
- edit model: `stable-diffusion-v1-5/stable-diffusion-v1-5`, prompt "a portrait photo of a person", 30 steps, CFG 7.5, same seed for every condition
- Mist: `pipeline.protect` with the cloak on (eps 4/255, 100 PGD steps, VAE `stabilityai/sd-vae-ft-mse`), then the watermark

## Same-person threshold

Cosine >= **0.164** counts as the same person (1% false-match rate on 1740 clean impostor pairs). On the clean source vs reference photos, 100% of the 30 genuine pairs pass (mean cosine 0.684; impostors 0.009).

## Published image (before any AI)

| input | PSNR vs original | SSIM | face found | cos to reference | same person |
|---|---|---|---|---|---|
| unprotected | - | 1.000 | 100% | 0.684 | 100% |
| unprotected, JPEG-75 | - | 0.985 | 100% | 0.685 | 100% |
| Mist (watermark + cloak) | 40.1 | 0.947 | 100% | 0.682 | 100% |
| Mist, then JPEG-75 | 40.1 | 0.947 | 100% | 0.683 | 100% |

## Test 1: img2img edit (30 identities)

cos = ArcFace cosine between the AI output and an untouched *different* photo of the same person. Δ columns are paired against the unprotected photo at the same strength, with a 95% bootstrap interval over identities. A negative Δ means the cloak made the person less recognisable.

| strength | input | face found | cos to reference | same person | Δ cos [95% CI] | Δ same person [95% CI] | SSIM to source |
|---|---|---|---|---|---|---|---|
| 0.3 | unprotected | 100% | 0.414 | 100% | - | - | 0.825 |
| 0.3 | unprotected, JPEG-75 | 100% | 0.404 | 100% | -0.011 [-0.017, -0.005] | +0% [+0%, +0%] | 0.809 |
| 0.3 | Mist (watermark + cloak) | 100% | 0.327 | 97% | -0.087 [-0.103, -0.072] | -3% [-10%, +0%] | 0.642 |
| 0.3 | Mist, then JPEG-75 | 100% | 0.360 | 97% | -0.054 [-0.065, -0.043] | -3% [-10%, +0%] | 0.741 |
| 0.5 | unprotected | 100% | 0.227 | 70% | - | - | 0.737 |
| 0.5 | unprotected, JPEG-75 | 100% | 0.199 | 63% | -0.028 [-0.039, -0.017] | -7% [-20%, +7%] | 0.716 |
| 0.5 | Mist (watermark + cloak) | 97% | 0.120 | 23% | -0.108 [-0.131, -0.086] | -47% [-63%, -30%] | 0.508 |
| 0.5 | Mist, then JPEG-75 | 100% | 0.165 | 53% | -0.061 [-0.083, -0.040] | -17% [-33%, +0%] | 0.647 |
| 0.7 | unprotected | 100% | 0.052 | 7% | - | - | 0.681 |
| 0.7 | unprotected, JPEG-75 | 100% | 0.051 | 3% | -0.000 [-0.014, +0.014] | -3% [-10%, +0%] | 0.661 |
| 0.7 | Mist (watermark + cloak) | 97% | 0.045 | 3% | -0.002 [-0.027, +0.023] | -3% [-17%, +7%] | 0.450 |
| 0.7 | Mist, then JPEG-75 | 100% | 0.053 | 0% | +0.002 [-0.019, +0.023] | -7% [-17%, +0%] | 0.589 |

## Test 2: LoRA personalisation (3 identities)

Rank-8 LoRA on the UNet attention, 400 steps, lr 1e-4, 6 training photos (plus mirror copies), no prior preservation. 2 prompts x 4 images each; every image is scored against up to 6 held-out photos (mean cosine).

| trained on | images | face found | mean cos to held-out | same person |
|---|---|---|---|---|
| unprotected | 24 | 92% | 0.191 | 62% |
| Mist (watermark + cloak) | 24 | 79% | 0.178 | 42% |
| Mist, then JPEG-75 | 24 | 92% | 0.190 | 54% |

Per identity (names withheld):

| identity | trained on | face found | mean cos | same person | final loss |
|---|---|---|---|---|---|
| #1 | unprotected | 75% | 0.212 | 50% | 0.0694 |
| #1 | Mist (watermark + cloak) | 62% | 0.147 | 25% | 0.0802 |
| #1 | Mist, then JPEG-75 | 88% | 0.194 | 50% | 0.0909 |
| #2 | unprotected | 100% | 0.214 | 75% | 0.1251 |
| #2 | Mist (watermark + cloak) | 88% | 0.201 | 62% | 0.1406 |
| #2 | Mist, then JPEG-75 | 100% | 0.232 | 75% | 0.1576 |
| #3 | unprotected | 100% | 0.151 | 62% | 0.1558 |
| #3 | Mist (watermark + cloak) | 88% | 0.177 | 38% | 0.1657 |
| #3 | Mist, then JPEG-75 | 88% | 0.139 | 38% | 0.1802 |

## Cost

GPU time: i2i 36.4 min, lora 29.4 min (model loading excluded), about $0.88 at Modal's L4 list price of $0.80/h, paid from free monthly credit.
