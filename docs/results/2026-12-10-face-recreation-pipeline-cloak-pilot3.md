# Mist face-recreation test

> GitHub Actions run 48481693159, commit b54ec27 on cloak/pipeline-eot.

- GPU: NVIDIA L4 | generated: 2026-12-10 05:55 UTC
- faces: LFW funneled, central 160 px crop upscaled to 512 px | identity model: InsightFace buffalo_l (ArcFace)
- edit model: `stable-diffusion-v1-5/stable-diffusion-v1-5`, prompt "a portrait photo of a person", 30 steps, CFG 7.5, same seed for every condition
- current cloak: `pipeline.protect` with the encoder cloak (eps 4/255, 100 PGD steps, VAE `stabilityai/sd-vae-ft-mse`), then the watermark
- new cloak: `pipeline.protect` with `cloak_sd.PipelineCloaker` (eps 4/255, 100 PGD steps, 4-step DDIM chain of SD 1.5 with an empty prompt, EOT over differentiable JPEG / resize / noise), then the watermark
- resized: area down-scale to 0.6x, bicubic back to 512 px; JPEG-75: OpenCV quality 75

## Same-person threshold

Cosine >= **0.124** counts as the same person (1% false-match rate on 112 clean impostor pairs). On the clean source vs reference photos, 100% of the 8 genuine pairs pass (mean cosine 0.680; impostors 0.021).

## Published image (before any AI)

PSNR is of the published Mist image (cloak + watermark) against the original; the cloak alone is in brackets with its largest pixel change (0-255 scale).

| input | PSNR vs original [cloak only, max change] | SSIM | face found | cos to reference | same person |
|---|---|---|---|---|---|
| unprotected | - | 1.000 | 100% | 0.680 | 100% |
| unprotected, JPEG-75 | - | 0.986 | 100% | 0.679 | 100% |
| unprotected, resized | - | 0.998 | 100% | 0.680 | 100% |
| Mist, current cloak | 39.9 [42.6 dB, 4] | 0.947 | 100% | 0.676 | 100% |
| current cloak, then JPEG-75 | 39.9 [42.6 dB, 4] | 0.948 | 100% | 0.676 | 100% |
| current cloak, then resized | 39.9 [42.6 dB, 4] | 0.976 | 100% | 0.678 | 100% |
| Mist, new cloak | 39.6 [42.1 dB, 4] | 0.946 | 100% | 0.674 | 100% |
| new cloak, then JPEG-75 | 39.6 [42.1 dB, 4] | 0.947 | 100% | 0.671 | 100% |
| new cloak, then resized | 39.6 [42.1 dB, 4] | 0.975 | 100% | 0.677 | 100% |

## Test 1: img2img edit (8 identities)

cos = ArcFace cosine between the AI output and an untouched *different* photo of the same person. Δ columns are paired against the unprotected photo at the same strength, with a 95% bootstrap interval over identities. A negative Δ means the cloak made the person less recognisable.

| strength | input | face found | cos to reference | same person | Δ cos [95% CI] | Δ same person [95% CI] | SSIM to source |
|---|---|---|---|---|---|---|---|
| 0.5 | unprotected | 100% | 0.189 | 75% | - | - | 0.715 |
| 0.5 | unprotected, JPEG-75 | 100% | 0.166 | 75% | -0.023 [-0.040, -0.008] | +0% [+0%, +0%] | 0.702 |
| 0.5 | unprotected, resized | 100% | 0.193 | 75% | +0.004 [-0.002, +0.012] | +0% [+0%, +0%] | 0.716 |
| 0.5 | Mist, current cloak | 100% | 0.113 | 25% | -0.076 [-0.097, -0.054] | -50% [-88%, -12%] | 0.523 |
| 0.5 | current cloak, then JPEG-75 | 100% | 0.160 | 75% | -0.029 [-0.057, -0.002] | +0% [-38%, +38%] | 0.650 |
| 0.5 | current cloak, then resized | 100% | 0.162 | 75% | -0.027 [-0.055, -0.001] | +0% [+0%, +0%] | 0.677 |
| 0.5 | Mist, new cloak | 100% | 0.113 | 25% | -0.076 [-0.096, -0.058] | -50% [-88%, -12%] | 0.540 |
| 0.5 | new cloak, then JPEG-75 | 100% | 0.150 | 75% | -0.039 [-0.064, -0.014] | +0% [+0%, +0%] | 0.647 |
| 0.5 | new cloak, then resized | 100% | 0.153 | 62% | -0.036 [-0.064, -0.007] | -12% [-38%, +0%] | 0.678 |

### New cloak against the current cloak

Same photos, same seeds; the difference is paired per identity (95% bootstrap interval). Negative means the new cloak protects better.

| strength | after | same person: current -> new | Δ same person [95% CI] | Δ cos [95% CI] |
|---|---|---|---|---|
| 0.5 | nothing | 25% -> 25% | +0% [-38%, +38%] | +0.000 [-0.012, +0.011] |
| 0.5 | JPEG-75 | 75% -> 75% | +0% [-38%, +38%] | -0.010 [-0.023, +0.003] |
| 0.5 | resize | 75% -> 62% | -12% [-38%, +0%] | -0.008 [-0.028, +0.010] |

## Cost

GPU time: i2i 24.5 min across 4 L4 containers, including model loading inside them (container start-up and image build excluded), about $0.33 at Modal's L4 list price of $0.80/h, paid from free monthly credit. The new cloak took 100 s per photo (8 photos, 13.4 min of that total).
