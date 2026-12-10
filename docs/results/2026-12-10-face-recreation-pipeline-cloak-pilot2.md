# Mist face-recreation test

> GitHub Actions run 48480396092, commit bad4de9 on cloak/pipeline-eot.

- GPU: NVIDIA L4 | generated: 2026-12-10 05:40 UTC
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
| current cloak, then JPEG-75 | 39.9 [42.6 dB, 4] | 0.948 | 100% | 0.673 | 100% |
| current cloak, then resized | 39.9 [42.6 dB, 4] | 0.976 | 100% | 0.679 | 100% |
| Mist, new cloak | 39.5 [42.0 dB, 4] | 0.942 | 100% | 0.677 | 100% |
| new cloak, then JPEG-75 | 39.5 [42.0 dB, 4] | 0.944 | 100% | 0.674 | 100% |
| new cloak, then resized | 39.5 [42.0 dB, 4] | 0.974 | 100% | 0.676 | 100% |

## Test 1: img2img edit (8 identities)

cos = ArcFace cosine between the AI output and an untouched *different* photo of the same person. Δ columns are paired against the unprotected photo at the same strength, with a 95% bootstrap interval over identities. A negative Δ means the cloak made the person less recognisable.

| strength | input | face found | cos to reference | same person | Δ cos [95% CI] | Δ same person [95% CI] | SSIM to source |
|---|---|---|---|---|---|---|---|
| 0.5 | unprotected | 100% | 0.189 | 75% | - | - | 0.715 |
| 0.5 | unprotected, JPEG-75 | 100% | 0.166 | 75% | -0.023 [-0.040, -0.008] | +0% [+0%, +0%] | 0.702 |
| 0.5 | unprotected, resized | 100% | 0.193 | 75% | +0.004 [-0.002, +0.012] | +0% [+0%, +0%] | 0.716 |
| 0.5 | Mist, current cloak | 100% | 0.108 | 25% | -0.081 [-0.110, -0.053] | -50% [-88%, -12%] | 0.519 |
| 0.5 | current cloak, then JPEG-75 | 100% | 0.157 | 62% | -0.032 [-0.063, -0.003] | -12% [-38%, +0%] | 0.650 |
| 0.5 | current cloak, then resized | 100% | 0.156 | 75% | -0.033 [-0.055, -0.014] | +0% [+0%, +0%] | 0.676 |
| 0.5 | Mist, new cloak | 100% | 0.114 | 12% | -0.075 [-0.108, -0.040] | -62% [-88%, -25%] | 0.518 |
| 0.5 | new cloak, then JPEG-75 | 100% | 0.156 | 62% | -0.033 [-0.064, -0.003] | -12% [-38%, +0%] | 0.639 |
| 0.5 | new cloak, then resized | 100% | 0.157 | 62% | -0.032 [-0.052, -0.013] | -12% [-38%, +0%] | 0.670 |

### New cloak against the current cloak

Same photos, same seeds; the difference is paired per identity (95% bootstrap interval). Negative means the new cloak protects better.

| strength | after | same person: current -> new | Δ same person [95% CI] | Δ cos [95% CI] |
|---|---|---|---|---|
| 0.5 | nothing | 25% -> 12% | -12% [-38%, +0%] | +0.006 [-0.008, +0.020] |
| 0.5 | JPEG-75 | 62% -> 62% | +0% [+0%, +0%] | -0.001 [-0.012, +0.009] |
| 0.5 | resize | 75% -> 62% | -12% [-38%, +0%] | +0.001 [-0.008, +0.009] |

## Cost

GPU time: i2i 24.4 min across 4 L4 containers, including model loading inside them (container start-up and image build excluded), about $0.33 at Modal's L4 list price of $0.80/h, paid from free monthly credit. The new cloak took 99 s per photo (8 photos, 13.2 min of that total).
