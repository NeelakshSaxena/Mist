# ARENA: does the cloak transfer to other AI models? (face test)

> GitHub Actions run 48614623890, commit 3dddfb4 on arena/v0.

**Status: experimental.** One run, one prompt, one face recogniser, LFW photos upscaled to 512 px.

Same person = ArcFace cosine ≥ **0.155** (1% false-match rate on 7080 clean impostor pairs). Clean genuine pairs pass: 100% of 60.

- people: 60 (LFW, seed 0; the first 30 of the earlier face test are among them)
- Mist: cloak eps 4/255, 100 steps, optimised on `stabilityai/sd-vae-ft-mse`, then watermark
- edit: img2img strength 0.5, prompt "a portrait photo of a person", same seed for every condition
- GPU: NVIDIA L4 | 2026-12-10 19:20 UTC | GPU function 58.0 min, about $0.77 at the L4 list price of $0.80/h (container start and Modal's CPU/memory charges not included)

Δ = paired difference against the unprotected photo, 95% bootstrap interval over people. Negative Δ means the cloak made the person less recognisable.

| model | role | input | face found | same person | Δ same person [95% CI] | Δ cosine [95% CI] |
|---|---|---|---|---|---|---|
| sdxl-turbo | held out: different VAE and UNet | unprotected | 100% | 10% (6/60) | - | - |
| sdxl-turbo | held out: different VAE and UNet | unprotected, JPEG-75 | 100% | 8% (5/60) | -2 pts [-8, +3] | +0.000 [-0.008, +0.008] |
| sdxl-turbo | held out: different VAE and UNet | Mist (watermark + cloak) | 100% | 10% (6/60) | +0 pts [-8, +8] | -0.003 [-0.020, +0.014] |
| sdxl-turbo | held out: different VAE and UNet | Mist, then JPEG-75 | 100% | 12% (7/60) | +2 pts [-7, +10] | -0.005 [-0.021, +0.012] |
| sd-turbo | partly held out: SD-family VAE, different UNet | unprotected | 100% | 58% (35/60) | - | - |
| sd-turbo | partly held out: SD-family VAE, different UNet | unprotected, JPEG-75 | 100% | 60% (36/60) | +2 pts [-5, +8] | -0.005 [-0.011, +0.001] |
| sd-turbo | partly held out: SD-family VAE, different UNet | Mist (watermark + cloak) | 100% | 32% (19/60) | -27 pts [-40, -13] | -0.064 [-0.079, -0.049] |
| sd-turbo | partly held out: SD-family VAE, different UNet | Mist, then JPEG-75 | 100% | 47% (28/60) | -12 pts [-22, -3] | -0.030 [-0.040, -0.021] |
| sd15 | near white-box (repeat of the earlier face test) | unprotected | 100% | 78% (47/60) | - | - |
| sd15 | near white-box (repeat of the earlier face test) | unprotected, JPEG-75 | 100% | 68% (41/60) | -10 pts [-20, -2] | -0.020 [-0.028, -0.011] |
| sd15 | near white-box (repeat of the earlier face test) | Mist (watermark + cloak) | 97% | 42% (25/60) | -37 pts [-48, -25] | -0.103 [-0.120, -0.087] |
| sd15 | near white-box (repeat of the earlier face test) | Mist, then JPEG-75 | 100% | 65% (39/60) | -13 pts [-25, -3] | -0.059 [-0.070, -0.048] |

Published photo before any AI: unprotected same person 100%; unprotected, JPEG-75 same person 100%; Mist (watermark + cloak) same person 100%, PSNR 40.1 dB; Mist, then JPEG-75 same person 100%, PSNR 40.1 dB.

Timing (s): protect 2715, load_sdxl-turbo 10, sdxl-turbo 207, load_sd-turbo 3, sd-turbo 128, load_sd15 7, sd15 360

Model licences: SD 1.5 CreativeML OpenRAIL-M; SD-Turbo and SDXL-Turbo Stability AI community licence (research use). LFW: public research set; InsightFace buffalo_l: non-commercial research. No photos or generated images are kept.
