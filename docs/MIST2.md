# Mist v2 — protect → watermark → register → find

> Detailed design and results for the current engine. For an overview, examples and quickstart, start with the [README](../README.md).

`src/mist2/` replaces the v1 watermark engine (kept untouched for reference).
Run `python -m pytest tests/test_mist2.py tests/test_lineage.py tests/test_cloak_eot.py` and `python -m scripts.bench_v2`.

## What v1 got wrong, and the fix

| v1 problem (measured) | v2 fix |
|---|---|
| Watermark gone after JPEG 90 on real photos; shard count at noise floor by JPEG 75 | Spread-spectrum over ~500 samples/bit, keyed ±1 chips, soft-decision RS decoding. Survives JPEG Q30–Q90 |
| 1184-bit payload (signature in pixels) | 96 coded bits: 40-bit ID + 24-bit keyed MAC + 4 RS parity bytes. Ed25519 signature lives in the registry |
| `detected` always True; null-hypothesis shard count 11–64/64 | Accept only if the keyed MAC verifies (false-accept ≤ 2.4e-6 incl. all hypotheses) + chi-square presence p-value |
| Geometry sync estimated 0°/1.0× for everything, 12–80 s/image | Scale handled by a canonical 512² frame; crop/rotate/perspective by SIFT+RANSAC registration against the registered reference. 5 ms/image direct |
| "Diffusion resistance" only tested on a blur+noise simulator | Still only simulated here (no weights offline) — see limits |
| No protection against AI, no way to find copies | `cloak.py`, `fingerprint.py`, `registry.py`, `finder.py` |

## Benchmark (48 real-photo crops, strength 4, 42.2 dB mean PSNR, 0/48 false positives)

TPR = ID verified and correct. AUC = ROC of the `score` statistic vs unmarked images.

| Attack | TPR | | Attack | TPR |
|---|---|---|---|---|
| none | 100% | | resize 0.5× / 0.75× / 1.5× | 100% |
| JPEG 90 / 75 / 50 | 100% | | brightness +20%, contrast −20%, gamma | 100% |
| JPEG 30 | 92% | | screenshot sim | 100% |
| WebP 60 | 75% | | social re-share sim (70% + JPEG70 + sharpen) | 96% |
| blur σ=1.0 / 1.5 | 100% / 96% | | noise σ=4 / 8 | 100% |
| diffusion **simulator** 0.3 | 100% | | crop / rotate (direct detector) | 0% — handled by the finder, below |

Finder (registry + fingerprint + alignment), 18 images each: JPEG 50, screenshot, mirror,
crop 20%, rotate 15°: **18/18**; social re-share 18/18; crop20+rot5+resize 0.6: 1/18 (known gap).

## Finding images on the internet — what hashes and crypto can and cannot do

* **SHA-256** finds only byte-identical files. Any re-encode changes it. Use it to bind a
  record to the exact published file, not to search.
* **Perceptual hash** (`fingerprint.py`, 256-bit DCT hash + 52 crop/rotation views per image)
  is what finds modified copies. Genuine matches ≤ ~50 bits, unrelated photos ≥ ~90.
* **Watermark** confirms authorship of a candidate in 5 ms with a quantified false-accept rate.
* **Ed25519 + hash chain + Merkle root** (`registry.py`) make the record signed and
  tamper-evident. Submit `merkle_root` to OpenTimestamps / an RFC 3161 TSA to prove *when*
  the log existed. You do not need a blockchain to store images or records.
* Candidates must come from somewhere: your crawler, Common Crawl, or a reverse-image-search
  provider you are licensed to use (`finder.iter_urls` / `iter_folder`). Mist ships no crawler.

## Protection against AI (`cloak.py`)

PhotoGuard/Mist-style encoder attack: PGD finds a perturbation (L∞ ≤ ε, texture-masked)
that drags the Stable Diffusion VAE latent toward an unrelated texture. Default ε=4/255
(~38 dB). ε=6/255 ≈ 35 dB (faint grain), ≥8 is visible.

```bash
pip install torch diffusers
python -m src.mist2.cli init --dir mistdata
python -m src.mist2.cli protect photo.jpg out.png --dir mistdata --cloak   # GPU recommended
python -m src.mist2.cli verify  repost.jpg --dir mistdata
python -m src.mist2.cli find    ./downloaded_candidates --dir mistdata
python -m src.mist2.cli audit   --dir mistdata
```

`protect` self-calibrates: it embeds, attacks the result (JPEG 75/50, resize, blur, noise)
and raises the watermark strength until all pass or the 34 dB floor is hit.

## Limits (read before relying on this)

1. **Cloak effectiveness is unverified.** The development sandbox could not download SD weights;
   only the mechanics are tested (budget respected, loss falls, latent moves, watermark
   survives). `scripts/eval_ai_protection.py` (below) is the test that settles it — run it on a GPU.
   Perturbation defences are cost-raising, not guarantees (Hönig et al. 2025, LightShed 2025).
2. **Real diffusion regeneration is untested.** Pixel-level watermarks are provably removable
   by noise-then-regenerate attacks (Zhao et al., NeurIPS 2024). Expect the watermark to
   fail against strong img2img; the fingerprint route is the fallback (still finds it, cannot prove it).
3. Combined crop + rotate + resize, heavy perspective, and re-creation (redrawing) are not found.
4. Small images (<300 px) need higher strength / lower quality.
5. Benchmark images are bundled sample photos cropped many ways — run `bench_v2 --images <COCO dir>`
   for a number you can quote.
6. Watermark needs the secret embed key to detect; the registry record is the public proof.
7. Name clash: an existing anti-style-mimicry tool is also called Mist (psyker-team).


---

# Evaluating the AI protection (`scripts/eval_ai_protection.py`)

This is the experiment that decides whether the cloak and the watermark do what the README
claims. Nothing in it was run with real diffusion weights during development — the
script's `--dry-run` mode only proves the plumbing (it uses a blur/noise simulator and a
random VAE, and says so in its output).

## What it measures

For each image it builds three kinds of input and sends every one through a real Stable
Diffusion img2img pass:

| Condition | What it is | Why |
|---|---|---|
| `original` | untouched image | control: how well does SD reproduce an unprotected image? |
| `wm_only` | watermark + registry, no cloak | control: watermark survival without any cloak |
| `cloak_eps4`, `cloak_eps6` | cloak + watermark + registry | Mist |

Each is run at several img2img **strengths** (0.3 / 0.5 / 0.7) and after several attacker
**purification** steps (none, JPEG-75, down/up-resize 0.5, blur σ=1) — because a cloak that
only works on pristine PNGs is not a defence.

| Measure | Definition |
|---|---|
| Invisibility | PSNR / SSIM of published image vs original |
| Disruption | paired drop in SSIM (and rise in LPIPS) of the AI output vs the *original*, cloaked input vs clean input |
| Watermark survival | watermark MAC verifies on the AI output |
| Linked | finder connects the AI output to your registry (watermark **or** fingerprint+alignment) |
| Proven | linked **and** watermark verified (strong evidence) |

Pass/fail thresholds (all overridable on the command line):

| Criterion | Threshold |
|---|---|
| invisibility | median PSNR ≥ 36 dB and SSIM ≥ 0.96 |
| disruption @ strength 0.5, no purification | SSIM drop ≥ 0.10 and LPIPS rise ≥ 0.10 |
| survives purification | keeps ≥ 50% of that drop after JPEG-75 |
| watermark survives AI edit @ 0.3 | ≥ 90% verified |
| findable after AI edit @ 0.5 | ≥ 90% linked to the registry |
| cloak does not hurt watermark | survival within 5 points of `wm_only` (JPEG-75 + img2img @ 0.5); reported INCONCLUSIVE if baseline < 20% |

## How to run it

Needs: an NVIDIA GPU with ≥ 8 GB (fp16 SD 1.5 plus an fp32 VAE for the cloak), internet for the
first weight download (~4 GB), and 30+ of *your own* photos or artwork — use the kind of image you
actually want to protect, not stock samples.

```bash
pip install -r requirements-mist2.txt torch diffusers transformers accelerate lpips pillow

# smoke test, ~1 min per image: strength 0.5, no purification
python -m scripts.eval_ai_protection --images my_photos --max 8 --quick --out runs/smoke

# full run, roughly 3 min per image on a mid-range GPU (estimate, not measured)
python -m scripts.eval_ai_protection --images my_photos --max 30 --out runs/eval1

# SDXL instead of SD 1.5
python -m scripts.eval_ai_protection --images my_photos --max 20 --size 1024 \
    --model stabilityai/stable-diffusion-xl-base-1.0 --vae stabilityai/sdxl-vae --out runs/sdxl
```

### On a Modal GPU (no local GPU needed)

`scripts/modal_eval.py` runs the same evaluation on a Modal L4 (the cheapest GPU that fits) with
public Unsplash Lite photos, and returns only `report.md`, `summary.json` and `results.csv`.

```bash
pip install modal && modal token new        # once
modal run scripts/modal_eval.py             # 8 photos, strength 0.5, all purifications
modal run scripts/modal_eval.py --n-images 30 --strengths "0.3 0.5 0.7"
```

From GitHub: add repository secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (Settings → Secrets and
variables → **Actions**), then run the *Mist AI-protection eval (Modal GPU)* workflow from the Actions
tab. The report appears in the run summary and as the `mist-ai-eval-report` artifact. 8 photos take
about 15–20 min on an L4 (≈ $0.20–0.30 of Modal credit).

Outputs in `--out`: `report.md` (verdict table + every cell), `results.csv` (per image/run),
`summary.json`, `grids/*.png` (input | AI output for every condition — **look at these**).

Cloak on SD 1.5 targets the SD 1.5 VAE encoder, so a pass there is a *white-box best case*.
Passing on SDXL (a different encoder, never optimised against) is the first real transfer test.
Wording of results: say "reduced SD-1.5 img2img fidelity by X under JPEG-75", not "protects images".

## What I expected — predictions (now checked: see *Measured results* below)

These come from the published literature plus the behaviour measured in development. If the
run disagrees, trust the run.

| Question | Prediction | Confidence |
|---|---|---|
| Invisibility at ε=4/255 | PSNR ≈ 36–39 dB, SSIM ≈ 0.96–0.98 (≈ 38.5 dB for the cloak alone on the test VAE; the watermark adds ≈ 1–3 dB) | medium |
| Disruption on SD 1.5, no purification | visible effect at ε=6, borderline at ε=4. The papers that show strong effects use ε = 8–16/255; Mist's invisibility budget is smaller. **This invisibility-vs-strength tension is the central trade-off.** | medium |
| Disruption after JPEG-75 / resize / blur | substantially reduced — likely keeps < 50% of the effect. This is where I expect the first FAIL; published work (Hönig et al. ICLR 2025, LightShed) reports purification defeating this class of defence | medium-high |
| Transfer to SDXL | weaker than SD 1.5, possibly near zero | medium |
| Watermark after img2img @ 0.3 | partial-to-good survival (somewhere between 50% and 95%) | low — genuinely unknown |
| Watermark after img2img @ 0.5–0.7 | mostly destroyed (provable for pixel-level marks: Zhao et al., NeurIPS 2024) | high |
| Linked after img2img @ 0.5 | most outputs still link via fingerprint + alignment, but are "linked", not "proven" | medium |
| Cloak noise hurting the watermark | small, absorbed by the strength self-calibration in `protect()` | medium |

## Measured results — SD 1.5 img2img, 4 Dec 2026

First real-weights runs: `stable-diffusion-v1-5` img2img at strength 0.5, VAE `sd-vae-ft-mse`,
8 Unsplash Lite photos, Modal L4 (`scripts/modal_eval.py`). Full reports:
[baseline](results/2026-12-04-sd15-baseline.md), [after the EOT fix](results/2026-12-04-sd15-eot.md).
8 images is a smoke test: differences of a few points are within noise.

| Criterion (threshold) | ε=4 baseline | ε=4 + EOT | ε=6 baseline | ε=6 + EOT |
|---|---|---|---|---|
| invisibility (≥ 36 dB, SSIM ≥ 0.96) | **FAIL** 38.3 dB / 0.949 | **FAIL** 38.2 / 0.947 | **FAIL** 36.2 / 0.922 | **FAIL** 36.1 / 0.920 |
| disruption, no purification (SSIM drop ≥ 0.10) | PASS 0.158 | PASS 0.156 | PASS 0.184 | PASS 0.194 |
| kept after JPEG-75 (≥ 50%) | **FAIL** 48% | PASS 53% | **FAIL** 47% | **FAIL** 46% |
| disruption left after blur σ=1 / resize 0.5 | 0.033 / 0.041 | 0.031 / 0.039 | 0.045 / 0.052 | 0.049 / 0.058 |
| watermark verified after img2img @ 0.5 | 0% | 0% | 0% | 0% |
| linked to registry after img2img @ 0.5 (`wm_only`: 62.5%) | 0% | 0% | 0% | 0% |

What this says, plainly:

* **The cloak does disrupt SD 1.5 on pristine files** (SSIM drop 0.16–0.19, LPIPS rise 0.19–0.24).
* **Purification removes most of it.** One JPEG-75 save keeps about half; a σ=1 blur or a 0.5× resize
  keeps only 20–30%. This was the predicted first failure.
* **The EOT fix (differentiable JPEG/blur/resize in the PGD loop) did not change that.** JPEG-75 retention
  moved 48→53% at ε=4 and 47→46% at ε=6; blur and resize are unchanged. ε=4 now crosses the 50% line,
  but by an amount 8 images cannot distinguish from noise. It also costs ~45% more GPU time per image.
  Conclusion: at an L∞ budget of 4–6/255 against the SD 1.5 encoder alone, robustness is limited by the
  budget and the attack objective, not by a missing augmentation.
* **Invisibility fails on SSIM** even at ε=4 (PSNR is fine). Watermark + cloak together cost too much
  structure in flat regions.
* **The cloak breaks "find it anywhere".** Watermark-only images are linked after an AI edit 62.5% of the
  time; cloaked images 0%. The cloak pushes the AI output away from the registered fingerprint, which is
  the point of the cloak and the opposite of what the finder needs. Register the fingerprint of what the
  AI is likely to produce, or keep cloaking optional per image.
* **The pixel watermark does not survive img2img @ 0.5** (0%, as predicted). Strength 0.3, the actual
  threshold point, was not measured in these runs.

*Update 5 Dec 2026, README figures (3 CC0 photos, same model, `scripts/modal_doc_examples.py`):*
the watermark was lost at strength **0.3** as well as 0.5 on all three; one JPEG-75 save removed most
of the cloak's effect; the fingerprint still linked every AI output, cloaked ones included, but only
as "similar". Three photos is an illustration, not a measurement.

What to try next (in order): measure strength 0.3 and 30+ images before tuning further; move the
cloak objective from the encoder to the UNet (PhotoGuard "diffusion attack" / Mist textural + SDS loss)
or an ensemble of VAEs; switch the budget from L∞ to LPIPS-bounded to fix invisibility; and decide
the cloak-vs-finder conflict above. Until purification passes on 30+ images, do not describe the cloak
as protection.

## How to read the result and decide

| Outcome | Meaning | Do this |
|---|---|---|
| Invisibility PASS, disruption PASS, purification PASS | The cloak is a real, measurable speed bump for SD-1.5-class pipelines | Run on SDXL; extend to LoRA/DreamBooth (below); then ship with honest wording |
| Disruption FAIL at ε=4, PASS at ε=6/8 | Budget too small for the effect | Try ε=6 only with a perceptual (LPIPS-bounded) budget instead of L∞, or accept a "light" mode and say so |
| Disruption PASS but purification FAIL | Works only on pristine files | Add real JPEG into the PGD loop (differentiable JPEG), more augmentations, ensemble of VAEs; re-run. If still failing, do not market it as protection |
| Watermark @0.3 FAIL | Pixel-domain mark too fragile for light AI edits | Add a second watermark layer (adopt TrustMark, MIT) and/or embed in lower frequencies at higher strength |
| Watermark @0.5 FAIL but Linked PASS | Expected. You can still *find* the image and show you registered it first | Rely on registry + timestamp anchor as the evidence; position the watermark as "survives normal sharing", not "survives AI regeneration" |
| Linked FAIL | Fingerprint too weak | Replace pHash with a learned descriptor (SSCD / DINOv2) + FAISS |

---

# Direction after the first results (4 Dec 2026)

The measured results above change the priority. Adversarial cloaks are an arms race the defender
usually loses: purification (re-saving, noise, upscaling) defeats published cloaks such as Glaze and
PhotoGuard, and our own runs agree (one JPEG-75 save halves the effect). The cloak also hurt tracing:
cloaked images were linked back to the registry after an AI edit far less often than watermark-only ones.
So Mist is re-centred on what can be proven.

1. **Core — tracing.** A robust watermark plus a fingerprint index and a signed registry, so a copy can
   be traced back to its registered original even after edits, re-shares and AI touch-ups. This is
   where new work goes (Steps 3 and 4 below).
2. **Optional — the anti-AI cloak.** Kept as a best-effort layer, off by default so it never costs
   tracing. In code it is already opt-in: `pipeline.protect()` only cloaks when a VAE is passed.
   Planned: make that explicit in the API and docs ("cloak=False" by default), and stop calling it
   protection unless the purification criterion passes on 30+ images.

## AI lineage (trace an AI image back to its source photo) — prototype built 10 Dec 2026

*The proposal as written on 4 Dec follows; what was built and measured is at the end of this section.*

**The idea.** You give a model such as Nano Banana a photo of yours and it generates a new image from
it. At generation time, the *source photo's* registry ID (or a hash of it) is embedded as a watermark
in the generated image, and the pair (source → generated) is stored in the registry. Later, from the
AI-generated image alone, you can go back to the original photo it was made from.

**How it would work.**

* *Stamp:* the generated image carries a short payload — the source's 40-bit registry ID plus a MAC,
  the same format `watermark.py` already uses — so a verifier can read "made from image #X".
* *Record:* the registry stores a signed lineage entry: source ID, SHA-256 and fingerprint of the
  generated file, model name, time. Chained like every other record, so it is tamper-evident.
* *Look up:* `finder` checks an image, reads the lineage stamp if present and returns the source
  record; walking the chain gives multi-step history (photo → edit → edit).

**What it honestly needs.**

* *Someone has to stamp at generation time.* Either (a) the model provider cooperates and embeds the
  ID (as Google does with SynthID, but with your payload), (b) a wrapper or proxy around the
  generation API that you control stamps every output before returning it — workable for your own
  app or for platforms that adopt it, useless against someone calling the model directly, or
  (c) a provenance manifest: C2PA already has "ingredient" records that name source assets, so Mist
  can write a C2PA manifest with the source as an ingredient alongside the watermark.
* *Stamps can be lost.* Metadata is stripped by most re-shares, and pixel watermarks do not survive
  heavy regeneration (we measured 0% at img2img strength 0.5). So lineage needs a **fallback without
  any stamp**: match the generated image against the fingerprint index of registered originals
  (a learned descriptor such as SSCD or DINOv2, see Step 4) and report "likely derived from #X" with a
  similarity score — evidence, not proof.
* *Privacy.* The stamp should carry an opaque registry ID, never the photo or personal data; whoever
  queries the registry sees only what the owner chose to publish.

**First milestone.** A wrapper script that calls an image-generation API with a registered photo,
stamps the output with the source ID, writes the lineage record, and a test showing the finder recovers
the source both from the stamp and, after JPEG + resize, from the fingerprint fallback.

**Built and measured (10 Dec 2026).** `src/mist2/lineage.py`: `record_derivative()` registers the AI
output as its own signed record with `derived_from`, model and prompt hash, and stamps it with its own
ID under a separate lineage key (a second mark under the photo key interfered with the photo's kept
mark). `trace()` reads the stamp, walks the `derived_from` chain to the original, and otherwise falls
back to the registry's perceptual hash, linking only when the best original leads the runner-up by
at least 17 of 256 bits (now 25, see below). On 60 photos among 500 registered originals: stamped outputs are proven
60/60 as is and after JPEG 75; after crop + shrink + JPEG or another img2img pass the fallback finds
all 60 with no wrong answer. Without a stamp: 59/60 at strength 0.3, 52–54/60 at 0.5, 12–17/60 at
0.7. The perceptual hash beat CLIP and DINOv2 global embeddings, so Step 4's "replace the hash" is
not obviously right for lineage. The 17-bit cut-off was chosen after seeing the 160 negative photos.
Re-measured on 4,000 fresh photos (`scripts/eval_phash_cutoff.py`, chosen on 2,000, checked on 2,000
others) the default is now 25 bits: 2 false links in 4,000 test queries (17 bits: 6), SD 1.5 at 0.5
linked 230/360 instead of 271/360 ([results/2026-12-10-phash-cutoff.md](results/2026-12-10-phash-cutoff.md)). Report:
[results/2026-12-10-ai-lineage.md](results/2026-12-10-ai-lineage.md).

**Heavy edits (10 Dec 2026, `scripts/eval_lineage_heavy.py`).** img2img at strength 0.7 / 0.9 starts
from sqrt(a_t) * source + noise with sqrt(a_t) = 0.31 / 0.13, so the source is still in the starting
latent. DDIM inversion (empty prompt, no guidance) of the AI image back to t = 481 / 681 / 881,
correlated with each registered photo's VAE latent, finds it; fused with an 8x8 and 16x16 Lab colour
layout (z-scores per query, margin score) it was chosen on a development set and then tested on fresh
sources and 2,500 fresh unrelated photos. SD 1.5 edits: 348/360 linked at 0.7, 237/360 at 0.9 (pHash
47 and 1). SDXL-Turbo edits traced with SD 1.5: 29/360 and 0/360. False links 4 of 4,000 test queries.
CLIP, DINOv2 and a DINOv2 patch grid stayed weak. So: a strong white-box route for open models whose
weights we hold, not a general answer; 0.9 without the model is out of reach. Reports:
[pilot](results/2026-12-10-ai-lineage-heavy-pilot.md), [test](results/2026-12-10-ai-lineage-heavy-full.md).

**SDXL inversion (10 Dec 2026, PR #11, not merged).** The same recipe through SDXL's own VAE and UNet
(SDXL 1.0 base and SDXL-Turbo, t = 499 / 699 / 899), taking per photo the better of SD 1.5 and SDXL
after standardising (`family_max_b`, named before the run). Held-out half, 180 queries per column:
SDXL-Turbo at 0.7 24 → 83 linked, at 0.9 still 0; SD 1.5 at 0.9 121 → 111; 0 false links in 1,800.
[Report](results/2026-12-10-ai-lineage-sdxl.md).

**Closed models (10 Dec 2026, PR #11, not merged).** No evidence that ChatGPT's or Nano Banana's C2PA
records name the uploaded photo; rebuilding the original with open tools (InstructPix2Pix "undo",
caption + depth ControlNet) linked 25 of 1,440 and made the best fusion worse. With SDXL-Turbo as the
closed stand-in, about 1 in 5 edits at 0.7 is traced. [CLOSED_MODELS.md](CLOSED_MODELS.md).

## Other measurements on 10 Dec 2026

Every test is listed with its size, proof and pull request in [results/README.md](results/README.md).

**End to end (PR #10, not merged).** 100 fresh photos protected into 500- and 5,000-photo registries,
copied 21 ways, traced with `trace()` on main. Everyday sharing, filters, mirror and centre crops:
93–100% traced, nearly all proven. Missed every time: a phone screenshot inside app bars and a 25%
corner crop; 5° rotation about half. SD 1.5 at 0.3 / 0.5 / 0.7: 94 / 73 / 11 linked of 100. Wrong
matches on 4,000 unrelated queries: 1 (500 registered) and 2 (5,000), none by watermark. At 5,000
photos `trace()` takes 3.3 s per image. [Report](results/2026-12-10-e2e.md).

*Why it lost the heavy edits the heavy-edit test traced:* `trace()` has only the stamp and pHash; the
inversion tracer is not wired in. pHash alone gives 11–15% at SD 1.5 0.7 in all three tests, so the
results agree.

**The cloak on faces (PR #5, not merged).** 30 LFW people, SD 1.5 img2img, ArcFace against another
photo of the same person (same-person threshold at 1% false match). Still the same person at 0.3 / 0.5
/ 0.7: unprotected 100 / 70 / 7%, cloaked 97 / 23 / 3%, cloaked then JPEG-75 97 / 53 / 0%. The only
real effect is at 0.5 (−47 points, CI −63 to −30), and one JPEG save leaves about a third (−17, CI
−33 to 0). LoRA on 3 people: 62 / 42 / 54%, too small to call. [Report](results/2026-12-10-face-recreation.md).

**Stronger cloak (PR #6, not merged).** `cloak_sd.PipelineCloaker`: PhotoGuard-style attack on the
whole SD 1.5 img2img pipeline with expectation over JPEG, resize and noise, same ε = 4/255. After
JPEG at 0.5: 40% same person vs 43% for the encoder cloak (cosine −0.011, CI −0.020 to −0.003);
without JPEG weaker (40% vs 30%); 99 s per photo. Kept as an experiment.
[Report](results/2026-12-10-face-recreation-pipeline-cloak.md).

# How to proceed

Ordered by what unblocks the most. Each step has an exit criterion so you know when to move on.

**Step 1 — Run the evaluation (you, ~1 day).** *Smoke test done 4 Dec 2026 (see Measured results);
the 30+ image run at strengths 0.3/0.5/0.7 is still open.*
Smoke test, then the full run on 30+ real images. Commit `runs/<name>/report.md` and a few grids
(not the full CSV) to the repo, or send them to me.
*Exit:* a PASS/FAIL table from real weights.

**Step 2 — Tune the cloak against that table (≈ 1 week).** *Deprioritised (see Direction): the cloak is optional; do this after Steps 3–4.*
*Differentiable JPEG/blur/resize in the PGD loop: done (`cloak(..., robust=True)`, default), no measurable
gain on 8 images — see Measured results.* Follow the decision table above: budget (L∞ → LPIPS-bounded), differentiable JPEG in the PGD loop,
ensemble of encoders (SD 1.5 + SDXL VAE), then a UNet-level loss (PhotoGuard "complex", Mist textural
+ SDS) if the encoder-only attack is not enough. Add a LoRA/DreamBooth test: fine-tune on 15–20
cloaked images and compare generations with a fine-tune on clean ones — the real "training protection" test.
*Exit:* disruption and purification criteria pass on SD 1.5 **and** SDXL, or you consciously
downgrade the claim. *10 Dec 2026: the face test (30 people) and the UNet-level pipeline cloak both
fail the purification criterion on SD 1.5 (about a third of the effect survives one JPEG save); the
claim stays downgraded.*

**Step 3 — Harden the watermark against AI edits (≈ 1–2 weeks).**
Benchmark `mist2.watermark` against img2img strengths 0.1–0.5 with the same script. If it falls below
target, layer TrustMark (or a learned encoder/decoder trained with a diffusion-regeneration noise layer)
under the same payload/MAC/registry interface.
*Exit:* ≥ 90% verified @ strength 0.3, and a documented, measured ceiling.

**Step 4 — Make "find it anywhere" real (≈ 2–3 weeks).**
(a) add SSCD or DINOv2 embeddings + a FAISS index beside pHash (for AI-edited images pHash beat
DINOv2 and CLIP, see AI lineage above); (b) wire `finder.iter_urls` to a real
candidate source (reverse-image-search provider you are licensed for, or Common Crawl); (c) automate
daily Merkle-root anchoring with OpenTimestamps and store the proofs; (d) measure precision/recall
on a few thousand distractor images.
*Exit:* ≥ 90% recall at < 1 false link per 100k candidates, with the numbers in this doc.

**Step 4b — AI lineage.** *Prototype done 10 Dec 2026 (see AI lineage above):* `lineage.py`,
15 tests, and a 60-photo Modal evaluation. False-link rate on 2,000 fresh photos measured with the
heavy-edit test (about 1 in 1,000 queries), and for the pHash default in `trace()` on its own (25 bits,
2 false links in 4,000 queries).
Still open: (a) optionally an inversion route in `trace()` per open model (SD 1.5 and SDXL measured,
neither wired in); (b) write a C2PA
manifest with the source as an ingredient beside the stamp; (c) a lineage CLI command.
*Exit:* a false-link rate measured on unseen negatives, with the numbers in this doc.

**Step 5 — Product shell (when 1–4 hold).**
Key management (HSM/KMS instead of key files), a small HTTP API (`protect`, `verify`, `find`),
a public verification page that shows owner key + timestamp proof, optional C2PA manifest for
platforms that read it, rate limits, and a threat-model page that states exactly what is and is not claimed.

**What I'd keep out of the claims until measured:** "protects against AI", "survives diffusion",
"court-grade". What the evidence will support is: *a signed, timestamped, findable record of your
image that survives normal sharing, plus a measured reduction in how well specific diffusion
pipelines can edit or imitate it.*

## What I'm expecting from you

1. Run Step 1 and send back `report.md` plus 3–5 grids (including at least one failure).
2. Tell me which images matter (photos, illustration, faces?) — it changes the cloak budget and the test set.
3. Tell me the threat you care about most: *style/identity mimicry via fine-tuning*, *img2img edits*,
   or *just proving ownership of scraped copies*. The roadmap order changes (the LoRA test is first for the
   first, the watermark work for the third).
4. Confirm whether the K: drive checkout has changes that are not on GitHub; the `src/mist2/` work lives on
   branch `claude/funny-darwin-kqkomq`.
