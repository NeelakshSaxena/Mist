# ARENA CPU baseline on the bundled sample photos

> Run on a 4-core x86 CPU in the research session, code = branch arena/v0 before its first commit (main b22f586 + ARENA). **Status: experimental.**

Only six independent source photos (48 crops), so every interval is wide: a 0/48 is only "at most 39%" because the crops of one photo are not independent. This run checks that the harness works; the real-photo baseline is in the `*-arena-cpu.md` file from the Modal run.

## ARENA watermark suite (experimental)

- data: `bundled-sample-crops`, 48 images in 6 groups, manifest sha256 `103eea0e28b128a6`
- config hash `4c5780cbd74b1a67`, seeds {'split': 0, 'noise': 1}
- code `b22f586aed` (uncommitted changes), python 3.13.18, numpy 2.5.3, opencv 5.1.0, x86_64 x4
- 2026-12-10T18:12:14+00:00, 15.46 s

PSNR after embedding: mean 42.2 dB, min 39.1 dB.

Intervals are 95%, resampling whole groups (source photos), so crops of one photo are not counted as independent.

| transform | correct id verified | wrong id verified | watermark present (p<1e-6) | unmarked image falsely verified |
|---|---|---|---|---|
| none | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| jpeg90 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| jpeg75 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| jpeg50 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| jpeg30 | 96% [88, 100] (46/48) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| webp60 | 75% [44, 98] (36/48) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| resize0.5 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| resize0.75 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| resize1.5 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| blur1.0 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| blur2.0 | 54% [33, 75] (26/48) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| noise8 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| bright+20% | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| contrast-20% | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| gamma1.2 | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| screenshot | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| social-reshare | 48/48 (≥61%) | 0/48 (≤39%) | 48/48 (≥61%) | 0/48 (≤39%) |
| crop5% | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) |
| crop20% | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) |
| rotate2deg | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) |
| hflip | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) | 0/48 (≤39%) |

## ARENA finder suite (experimental)

- data: `bundled-sample-crops`, 48 images in 6 groups, manifest sha256 `103eea0e28b128a6`
- config hash `5394caf6a5ffa9b8`, seeds {'split': 0}
- code `b22f586aed` (uncommitted changes), python 3.13.18, numpy 2.5.3, opencv 5.1.0, x86_64 x4
- 2026-12-10T18:13:21+00:00, 62.08 s

24 registered images, 24 unregistered images from different source photos (group-disjoint split).

| transform | registered image found | found and watermark verified | routes | unregistered flagged | unregistered falsely verified |
|---|---|---|---|---|---|
| none | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| jpeg90 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| jpeg75 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| jpeg50 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| jpeg30 | 24/24 (≥37%) | 96% [88, 100] (23/24) | fingerprint-only 1, watermark 23 | 0/24 (≤63%) | 0/24 (≤63%) |
| webp60 | 24/24 (≥37%) | 92% [75, 100] (22/24) | fingerprint-only 2, watermark 22 | 0/24 (≤63%) | 0/24 (≤63%) |
| resize0.5 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| resize0.75 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| resize1.5 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| blur1.0 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| blur2.0 | 24/24 (≥37%) | 46% [0, 75] (11/24) | fingerprint+align 1, fingerprint-only 13, watermark 10 | 0/24 (≤63%) | 0/24 (≤63%) |
| noise8 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| bright+20% | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| contrast-20% | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| gamma1.2 | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| screenshot | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| social-reshare | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| crop5% | 96% [88, 100] (23/24) | 96% [88, 100] (23/24) | fingerprint+align 23, fingerprint-only 1 | 0/24 (≤63%) | 0/24 (≤63%) |
| crop20% | 24/24 (≥37%) | 24/24 (≥37%) | fingerprint+align 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| rotate2deg | 24/24 (≥37%) | 24/24 (≥37%) | fingerprint+align 24 | 0/24 (≤63%) | 0/24 (≤63%) |
| hflip | 24/24 (≥37%) | 24/24 (≥37%) | watermark 24 | 0/24 (≤63%) | 0/24 (≤63%) |
