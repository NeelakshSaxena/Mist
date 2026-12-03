# Mist v2 — protect → watermark → register → find

`src/mist2/` replaces the v1 watermark engine (kept untouched for reference).
Run `python -m pytest tests/test_mist2.py` and `python -m scripts.bench_v2`.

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

1. **Cloak effectiveness is unverified here.** The sandbox could not download SD weights;
   only the mechanics are tested (budget respected, loss falls, latent moves, watermark
   survives). Evaluate with `cloak.latent_shift` and a real img2img/LoRA run on your GPU, and tune ε.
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
