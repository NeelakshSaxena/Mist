# Mist face-recreation test

> GitHub Actions run 48479051530, commit 5222496 on cloak/pipeline-eot.

- GPU: NVIDIA L4 | generated: 2026-12-10 05:29 UTC
- faces: LFW funneled, central 160 px crop upscaled to 512 px | identity model: InsightFace buffalo_l (ArcFace)
- edit model: `stable-diffusion-v1-5/stable-diffusion-v1-5`, prompt "a portrait photo of a person", 30 steps, CFG 7.5, same seed for every condition
- current cloak: `pipeline.protect` with the encoder cloak (eps 4/255, 100 PGD steps, VAE `stabilityai/sd-vae-ft-mse`), then the watermark
- new cloak: `pipeline.protect` with `cloak_sd.PipelineCloaker` (eps 4/255, 100 PGD steps, 4-step DDIM chain of SD 1.5 with an empty prompt, EOT over differentiable JPEG / resize / noise), then the watermark
- resized: area down-scale to 0.6x, bicubic back to 512 px; JPEG-75: OpenCV quality 75

## Same-person threshold

Cosine >= **0.117** counts as the same person (1% false-match rate on 24 clean impostor pairs). On the clean source vs reference photos, 100% of the 4 genuine pairs pass (mean cosine 0.633; impostors 0.045).

## Published image (before any AI)

PSNR is of the published Mist image (cloak + watermark) against the original; the cloak alone is in brackets with its largest pixel change (0-255 scale).

| input | PSNR vs original [cloak only, max change] | SSIM | face found | cos to reference | same person |
|---|---|---|---|---|---|
| unprotected | - | 1.000 | 100% | 0.633 | 100% |
| unprotected, JPEG-75 | - | 0.986 | 100% | 0.634 | 100% |
| unprotected, resized | - | 0.998 | 100% | 0.633 | 100% |
| Mist, current cloak | 40.1 [42.8 dB, 4] | 0.947 | 100% | 0.631 | 100% |
| current cloak, then JPEG-75 | 40.1 [42.8 dB, 4] | 0.948 | 100% | 0.632 | 100% |
| current cloak, then resized | 40.1 [42.8 dB, 4] | 0.976 | 100% | 0.631 | 100% |
| Mist, new cloak | 40.5 [43.6 dB, 4] | 0.953 | 100% | 0.631 | 100% |
| new cloak, then JPEG-75 | 40.5 [43.6 dB, 4] | 0.944 | 100% | 0.631 | 100% |
| new cloak, then resized | 40.5 [43.6 dB, 4] | 0.974 | 100% | 0.631 | 100% |

## Test 1: img2img edit (4 identities)

cos = ArcFace cosine between the AI output and an untouched *different* photo of the same person. Δ columns are paired against the unprotected photo at the same strength, with a 95% bootstrap interval over identities. A negative Δ means the cloak made the person less recognisable.

| strength | input | face found | cos to reference | same person | Δ cos [95% CI] | Δ same person [95% CI] | SSIM to source |
|---|---|---|---|---|---|---|---|
| 0.5 | unprotected | 100% | 0.212 | 75% | - | - | 0.730 |
| 0.5 | unprotected, JPEG-75 | 100% | 0.208 | 75% | -0.004 [-0.011, +0.004] | +0% [+0%, +0%] | 0.718 |
| 0.5 | unprotected, resized | 100% | 0.214 | 75% | +0.002 [+0.000, +0.004] | +0% [+0%, +0%] | 0.728 |
| 0.5 | Mist, current cloak | 100% | 0.134 | 75% | -0.078 [-0.132, -0.032] | +0% [+0%, +0%] | 0.534 |
| 0.5 | current cloak, then JPEG-75 | 100% | 0.144 | 75% | -0.068 [-0.098, -0.034] | +0% [+0%, +0%] | 0.659 |
| 0.5 | current cloak, then resized | 100% | 0.168 | 75% | -0.043 [-0.075, -0.003] | +0% [+0%, +0%] | 0.695 |
| 0.5 | Mist, new cloak | 100% | 0.152 | 50% | -0.059 [-0.073, -0.043] | -25% [-75%, +0%] | 0.618 |
| 0.5 | new cloak, then JPEG-75 | 100% | 0.169 | 75% | -0.043 [-0.087, +0.026] | +0% [+0%, +0%] | 0.637 |
| 0.5 | new cloak, then resized | 100% | 0.182 | 75% | -0.030 [-0.042, -0.011] | +0% [+0%, +0%] | 0.679 |

### New cloak against the current cloak

Same photos, same seeds; the difference is paired per identity (95% bootstrap interval). Negative means the new cloak protects better.

| strength | after | same person: current -> new | Δ same person [95% CI] | Δ cos [95% CI] |
|---|---|---|---|---|
| 0.5 | nothing | 75% -> 50% | -25% [-75%, +0%] | +0.019 [-0.015, +0.069] |
| 0.5 | JPEG-75 | 75% -> 75% | +0% [+0%, +0%] | +0.025 [-0.003, +0.062] |
| 0.5 | resize | 75% -> 75% | +0% [+0%, +0%] | +0.014 [-0.008, +0.033] |

## Cost

GPU time: i2i 11.3 min across 2 L4 containers, including model loading inside them (container start-up and image build excluded), about $0.15 at Modal's L4 list price of $0.80/h, paid from free monthly credit. The new cloak took 89 s per photo (4 photos, 6.0 min of that total).
