# Every Mist test, one page

Each row is one measured run: what was asked, how big the test was, what came out, and where the
proof is (the report and its raw JSON, the pull request and the GitHub Actions run that produced
it). All runs used Stable Diffusion-family models on rented Modal L4 GPUs, paid from free credit.

**Merged** means the code is on `main`. **Not merged** means the code stays on the pull request's
branch for review; only the report and JSON were copied here so the numbers are on `main`. To re-run
one of those, check out the branch named in the row.

Photos: unless a row says otherwise, Unsplash Lite photos (research use, never redistributed), so the
reports hold numbers only. Example figures use the freely licensed sample photos in
[`../assets/CREDITS.md`](../assets/CREDITS.md).

## Tracing (find and prove a copy)

| Date | Test | Size | Headline | Proof | Code |
|---|---|---|---|---|---|
| 3 Dec | Watermark benchmark, ordinary edits | 48 photo crops, 18 per finder edit | JPEG 50, resize, blur, noise, screenshot sim: 100%; JPEG 30: 92%; crop + rotate + resize: 1/18; 0/48 false positives | [MIST2.md](../MIST2.md#benchmark-48-real-photo-crops-strength-4-422-db-mean-psnr-048-false-positives) | [PR #1](https://github.com/NeelakshSaxena/Mist/pull/1), merged |
| 10 Dec | **End to end:** protect, share 21 ways, trace with `trace()` on main | 100 fresh photos in a 500 and a 5,000-photo registry; 2,000 unrelated photos (4,000 queries) | Sharing, filters, mirror, centre crops: 93–100%, nearly all proven. Missed every time: phone screenshot inside app bars, 25% corner crop. 5° rotation: about half. Wrong matches 1 and 2 of 4,000 (none by watermark). 5,000-photo registry: `trace()` 3.3 s vs 0.5 s | [e2e.md](2026-12-10-e2e.md), [json](2026-12-10-e2e.json), run [48533423998](https://github.com/NeelakshSaxena/Mist/actions/runs/48533423998) | [PR #10](https://github.com/NeelakshSaxena/Mist/pull/10), not merged (branch `tests/e2e`) |

## AI lineage (which registered photo did this AI image come from?)

| Date | Test | Size | Headline | Proof | Code |
|---|---|---|---|---|---|
| 10 Dec | **Lineage prototype:** stamp (route A) vs fingerprint (route B) | 60 sources among 500 registered; SD 1.5 at 0.3–0.9, SDXL-Turbo 0.5; 160 negatives | Stamped: 60/60 proven as is and after JPEG 75. No stamp, pHash: 59/60 at 0.3, 52–54 at 0.5, 12–17 at 0.7 | [ai-lineage.md](2026-12-10-ai-lineage.md), [json](2026-12-10-ai-lineage.json) | [PR #7](https://github.com/NeelakshSaxena/Mist/pull/7), merged |
| 10 Dec | **Heavy edits:** DDIM inversion through SD 1.5 + colour layout | Pilot on the same 60; test on 60 fresh sources, 2,500 fresh unrelated photos (cut-off on 500, false links on 2,000) | SD 1.5 at 0.7: 348/360 (pHash 47); at 0.9: 237/360 (pHash 1). SDXL-Turbo: 29/360 and 0/360. 4 false links in 4,000 | [pilot](2026-12-10-ai-lineage-heavy-pilot.md), [test](2026-12-10-ai-lineage-heavy-full.md) | [PR #8](https://github.com/NeelakshSaxena/Mist/pull/8), merged; **not in `trace()`** |
| 10 Dec | **pHash cut-off** for `trace()` | 60 sources, 4,000 fresh unrelated photos (2,000 set it, 2,000 test it) | 25 bits (was 17): 2 false links in 4,000 test queries (was 6). SD 1.5 at 0.5 links 230/360 (was 271) | [phash-cutoff.md](2026-12-10-phash-cutoff.md), [json](2026-12-10-phash-cutoff.json) | [PR #9](https://github.com/NeelakshSaxena/Mist/pull/9), merged (now the default) |
| 10 Dec | **Closed models:** C2PA labels and "rebuild the original" | 60 sources; SD-Turbo and SDXL-Turbo as closed stand-ins at 0.7 / 0.9; 1,200 unrelated photos | No sign that ChatGPT or Nano Banana C2PA names the uploaded photo. Rebuilding the original does not help (25 of 1,440 linked; adding it to the best method lowered it). SDXL-Turbo at 0.7: about 1 in 5 traced | [CLOSED_MODELS.md](../CLOSED_MODELS.md), [closed.md](2026-12-10-ai-lineage-closed.md) | [PR #11](https://github.com/NeelakshSaxena/Mist/pull/11), not merged (branch `lineage/closed-models`) |
| 10 Dec | **SDXL inversion** (open model with its own VAE) | Same sources and seeds as the heavy test; dev half chooses, test half (sources 30–59) reports; 1,800 test negatives | SDXL-Turbo at 0.7: 24 → 83 of 180 linked, 0 false links in 1,800. SDXL-Turbo at 0.9: still 0. SD 1.5 at 0.9: 121 → 111 | [sdxl.md](2026-12-10-ai-lineage-sdxl.md), [json](2026-12-10-ai-lineage-sdxl.json), run [48546477744](https://github.com/NeelakshSaxena/Mist/actions/runs/48546477744) | [PR #11](https://github.com/NeelakshSaxena/Mist/pull/11), not merged; **not in `trace()`** |

## The cloak ("shield": does it stop the AI?)

| Date | Test | Size | Headline | Proof | Code |
|---|---|---|---|---|---|
| 4 Dec | First real SD 1.5 run, encoder cloak | 8 photos, img2img 0.5 | Cloak lowers SSIM of the AI copy by 0.16–0.19; one JPEG-75 save leaves 46–53% of that; blur or 0.5× resize 20–30% | [baseline](2026-12-04-sd15-baseline.md), [EOT cloak](2026-12-04-sd15-eot.md) | [PR #2](https://github.com/NeelakshSaxena/Mist/pull/2), merged |
| 10 Dec | **Face recreation:** does the cloak stop SD recreating a person? | 30 LFW people (img2img 0.3 / 0.5 / 0.7), 3 people for LoRA | Same person after 0.5: unprotected 70%, cloaked 23% (−47 points, CI −63 to −30), cloaked then JPEG 53% (−17, CI −33 to 0). 0.3: 100 / 97 / 97. 0.7: 7 / 3 / 0. LoRA 62 / 42 / 54 (too small to call) | [face-recreation.md](2026-12-10-face-recreation.md), [json](2026-12-10-face-recreation.json) | [PR #5](https://github.com/NeelakshSaxena/Mist/pull/5), not merged (branch `eval/face-recreation`) |
| 10 Dec | **Stronger cloak** (whole SD pipeline, trained through JPEG and resize) | Same 30 people; 3 tuning trials on 4–8 | After JPEG at 0.5: 40% vs 43% for the current cloak (cosine −0.011, CI −0.020 to −0.003). Without JPEG it is weaker (40% vs 30%). About 30× slower (99 s per photo) | [pipeline-cloak.md](2026-12-10-face-recreation-pipeline-cloak.md), trials [1](2026-12-10-face-recreation-pipeline-cloak-pilot.md) [2](2026-12-10-face-recreation-pipeline-cloak-pilot2.md) [3](2026-12-10-face-recreation-pipeline-cloak-pilot3.md) | [PR #6](https://github.com/NeelakshSaxena/Mist/pull/6), not merged (branch `cloak/pipeline-eot`) |

## Two tests that seem to disagree

The heavy-edit test traced 348 of 360 SD 1.5 edits at strength 0.7, but the end-to-end test lost 89
of 100 at the same strength. Both are right; they measure different tracers:

- The **end-to-end test** calls `lineage.trace()` on `main`, which only has the stamp and the
  perceptual hash (pHash, 25-bit cut-off). The DDIM inversion tracer from PR #8 is a separate
  evaluation script and is **not wired into `trace()`**.
- **pHash alone agrees across all three tests** at SD 1.5 strength 0.7: 47 of 360 (13%) in the heavy
  test, 54 of 360 (15%) in the pHash cut-off test, 11 of 100 (11%) end to end.
- So the gap is the missing inversion route in `trace()`, not a bug. It also costs: about 0.6 s of
  GPU per query, the SD 1.5 weights on the tracer, and a false-link rate (about 1 in 1,000) that is
  still above the goal of 1 in 100,000.

Smaller differences in setup (prompt: the end-to-end test used only "a high quality photograph",
the heavy test also an oil-painting prompt; shared as JPEG 75 only vs three ways) move numbers by a
few points, not by this much.

## Example figures

Pictures of each route on freely licensed photos (illustrations, not measurements):
[lineage figures](../assets/lineage/) with every score in
[`lineage_examples.json`](../assets/lineage/lineage_examples.json) (stamp, pHash and inversion on
three photos among 500 registered, 10 Dec, $0.15 of GPU), the
[cloak on landscape photos](../assets/examples/ai_coffee.jpg), the
[closed-model rebuilds](../assets/closed-model/), and two [charts](../assets/charts/) drawn from the
reports above by `scripts/make_doc_charts.py`.

## What has not been measured

- SDXL inversion at strength 0.9, and any real closed-model edit (ChatGPT, Nano Banana) checked with
  `c2patool`.
- The watermark under AI edits below strength 0.3 on 30+ images (three photos all lost it at 0.3).
- The cloak on SDXL or any model other than SD 1.5, and a LoRA test with more than 3 people.
- A registry much larger than 5,000 photos.
