# ARENA: does the cloak transfer to other AI models? (face test)

> GitHub Actions run 50037955285, commit e556a40 on arena/v0.

**Status: experimental.** One run, one prompt, one face recogniser, LFW photos upscaled to 512 px.

Same person = ArcFace cosine ≥ **0.155** (1% false-match rate on 7080 clean impostor pairs). Clean genuine pairs pass: 100% of 60.

- people: 60 (LFW, seed 0; the first 30 of the earlier face test are among them)
- Mist: cloak eps 4/255 and 8/255, 100 steps, optimised on `stabilityai/sd-vae-ft-mse`, then watermark
- edit: img2img, prompt "a portrait photo of a person", same seed for every condition; turbo models always take 2 denoising steps, SD 1.5 takes 30 steps x strength (CFG 7.5)
- GPU: NVIDIA L4 | 2026-12-17 12:03 UTC | GPU function 58.8 min, about $0.78 at the L4 list price of $0.80/h (container start and Modal's CPU/memory charges not included)

Δ = paired difference against the unprotected photo, 95% bootstrap interval over people. Negative Δ means the cloak made the person less recognisable.

| model | role | strength | input | face found | same person | Δ same person [95% CI] | Δ cosine [95% CI] |
|---|---|---|---|---|---|---|---|
| sdxl-turbo | held out: different VAE and UNet | 0.2 | unprotected | 100% | 88% (53/60) | - | - |
| sdxl-turbo | held out: different VAE and UNet | 0.2 | unprotected, JPEG-75 | 100% | 87% (52/60) | -2 pts [-8, +3] | -0.000 [-0.006, +0.005] |
| sdxl-turbo | held out: different VAE and UNet | 0.2 | Mist (watermark + cloak) | 100% | 77% (46/60) | -12 pts [-20, -5] | -0.045 [-0.056, -0.033] |
| sdxl-turbo | held out: different VAE and UNet | 0.2 | Mist, then JPEG-75 | 100% | 77% (46/60) | -12 pts [-22, -3] | -0.039 [-0.050, -0.027] |
| sdxl-turbo | held out: different VAE and UNet | 0.2 | Mist, cloak 8/255 | 100% | 77% (46/60) | -12 pts [-22, -3] | -0.061 [-0.075, -0.048] |
| sdxl-turbo | held out: different VAE and UNet | 0.2 | Mist, cloak 8/255, then JPEG-75 | 100% | 78% (47/60) | -10 pts [-18, -2] | -0.049 [-0.062, -0.036] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.3 | unprotected | 100% | 98% (59/60) | - | - |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.3 | unprotected, JPEG-75 | 100% | 98% (59/60) | +0 pts [+0, +0] | -0.004 [-0.008, +0.000] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.3 | Mist (watermark + cloak) | 100% | 85% (51/60) | -13 pts [-22, -5] | -0.113 [-0.126, -0.100] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.3 | Mist, then JPEG-75 | 100% | 98% (59/60) | +0 pts [+0, +0] | -0.045 [-0.053, -0.038] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.3 | Mist, cloak 8/255 | 100% | 68% (41/60) | -30 pts [-42, -18] | -0.179 [-0.198, -0.158] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.3 | Mist, cloak 8/255, then JPEG-75 | 100% | 93% (56/60) | -5 pts [-12, +0] | -0.076 [-0.087, -0.065] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.4 | unprotected | 100% | 83% (50/60) | - | - |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.4 | unprotected, JPEG-75 | 100% | 82% (49/60) | -2 pts [-5, +0] | -0.007 [-0.012, -0.003] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.4 | Mist (watermark + cloak) | 100% | 63% (38/60) | -20 pts [-30, -10] | -0.105 [-0.118, -0.092] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.4 | Mist, then JPEG-75 | 100% | 78% (47/60) | -5 pts [-12, +0] | -0.046 [-0.055, -0.036] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.4 | Mist, cloak 8/255 | 100% | 37% (22/60) | -47 pts [-60, -33] | -0.155 [-0.174, -0.136] |
| sd-turbo | partly held out: SD-family VAE, different UNet | 0.4 | Mist, cloak 8/255, then JPEG-75 | 100% | 70% (42/60) | -13 pts [-23, -5] | -0.074 [-0.087, -0.061] |

Published photo before any AI: unprotected same person 100%; unprotected, JPEG-75 same person 100%; Mist (watermark + cloak) same person 100%, PSNR 40.1 dB; Mist, then JPEG-75 same person 100%, PSNR 40.1 dB; Mist, cloak 8/255 same person 100%, PSNR 36.6 dB; Mist, cloak 8/255, then JPEG-75 same person 100%, PSNR 36.6 dB.

Timing (s): protect 2767, cloaks_from_cache 60, load_sd-turbo 4, sd-turbo 396, load_sdxl-turbo 8, sdxl-turbo 316

Model licences: SD 1.5 CreativeML OpenRAIL-M; SD-Turbo and SDXL-Turbo Stability AI community licence (research use). LFW: public research set; InsightFace buffalo_l: non-commercial research. No photos or generated images are kept.
