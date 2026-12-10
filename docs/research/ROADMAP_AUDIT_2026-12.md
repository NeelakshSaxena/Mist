# Mist: repository audit and research roadmap

*10 December 2026. Audit of `main` at commit `b22f586` (PR #12) and of every open branch. No code was changed and no GPU was used for this report.*

## 0. Summary

**Where Mist really is.** Mist is a working *tracing and provenance* prototype with an experimental, weak *protection* feature. The watermark, signed registry, copy finder and AI-lineage stamp are implemented, unit-tested (121 tests pass on CPU) and measured on real photos. The anti-AI cloak works only against the model it was optimised on (Stable Diffusion 1.5), only at medium edit strengths, and one JPEG save removes about two thirds of its effect.

**Top findings.**

1. **The evidence base is honest but narrow.** Every protection number comes from one generator family (SD 1.5, white-box) and one face recogniser (ArcFace), on 30 identities. Nothing yet shows that any Mist perturbation transfers to a model it was not optimised against. That transfer question decides whether Workstreams A and B are worth their cost, and it is cheap to answer.
2. **Provenance is Mist's strongest asset and its cryptography has fixable gaps.** The registry is signed and hash-chained, but the Merkle tree is non-standard (no domain separation, no inclusion or consistency proofs), timestamp anchoring is a text instruction rather than code, there is no key rotation or revocation, and the watermark's MAC uses one symmetric key, so no third party can verify a mark without that secret. All of this is CPU-only work with high certainty of success.
3. **Post-quantum migration is straightforward and should be hybrid.** ML-DSA and ML-KEM ship in the default `cryptography` wheels since version 48 (May 2026). Ed25519 should stay alongside ML-DSA (both must verify), and old records are protected best by anchoring their Merkle roots now, because hash-based timestamps stay sound after a quantum computer arrives. ML-KEM has no job in Mist today.
4. **Tracing has measured, specific gaps.** Phone screenshots and 25% corner crops are missed every time end to end, a 5° rotation half the time, and heavy AI edits are traced only by DDIM inversion, which is not yet in `trace()` on `main` (PR #13 adds it) and cannot work for closed models.
5. **No reproducible benchmark exists yet.** Each test has its own script, sample, split and threshold; four of the eleven result reports have their code only on unmerged branches. A shared benchmark (MIST-ARENA) is the foundation for everything else in this brief.
6. **Workstream E (images with hidden extra structure) has no evidence it would beat a learned watermark.** I recommend parking it behind a gate.

**Recommendation.** Build in this order: the benchmark (ARENA), then provenance hardening (VEIL v2, including post-quantum signatures), then a transfer study of the existing cloaks on held-out model families. Only if that study shows real transfer should new perturbation research (AEGIS) get serious GPU money.

---

## 1. Current-state architecture

### 1.1 What is on `main`

| Layer | Files | What it does |
|---|---|---|
| Watermark | `src/mist2/watermark.py` | 96 coded bits (40-bit image ID, 24-bit HMAC-SHA256 tag, 4 Reed–Solomon parity bytes), spread over 12 mid/low DCT coefficients of every 8×8 block on a 512×512 luminance frame with keyed ±1 chips. Detection by correlation; accepted only if the tag verifies. Chi-square presence p-value reported when the ID cannot be read. |
| Protect pipeline | `src/mist2/pipeline.py` | Optional cloak, then embed at strength 4 and step up (4 → 8.5) until JPEG 75/50, 0.6× resize, blur σ1 and noise all still read, stopping at a 34 dB floor. Registers the published bytes. |
| Registry | `src/mist2/registry.py` | SQLite log. Each record body (ID, owner public key, time, SHA-256 of published and optionally original bytes, pHash, note, optional lineage fields) is Ed25519-signed over sorted-key JSON and chained: `entry = SHA256(prev ‖ body ‖ sig)`. `merkle_root()` hashes entry hashes pairwise. Stores a JPEG-92 reference thumbnail and 52 pHash views per image. |
| Fingerprint | `src/mist2/fingerprint.py` | 256-bit DCT perceptual hash; 52 views per image (full, 45 crops, 6 rotations); 8 dihedral variants at query time; brute-force Hamming index in memory. |
| Finder | `src/mist2/finder.py`, `align.py` | Route 1: read the mark directly (8 dihedral variants). Route 2: pHash lookup, SIFT + RANSAC alignment to the stored reference, read again. Candidates from a folder or a URL list; no crawler. |
| AI lineage | `src/mist2/lineage.py` | Route A: `record_derivative()` registers an AI output with signed `derived_from`, model and prompt hash, and stamps it with its own ID under a derived lineage key. Route B: `trace()` falls back to the registry pHash with a 25-of-256-bit margin over the runner-up; optional CLIP/DINOv2 index. |
| Cloak | `src/mist2/cloak.py` | PGD (L∞ ≤ 4/255, 35% in flat areas) pulling the `sd-vae-ft-mse` latent toward a texture, with differentiable JPEG, blur, resize and noise in the loop (EOT). Off by default. |
| CLI | `src/mist2/cli.py` | `init`, `protect`, `verify`, `find`, `audit`. Keys are raw 32-byte files with mode 0600. |
| Evaluation | `scripts/eval_*.py`, `scripts/modal_*.py`, 6 GitHub Actions workflows | GPU evaluations on Modal, triggered by pushes to specific branches; each commits its report back. |
| v1 engine (archived) | `src/core/` (≈10,000 lines), many `scripts/validate_phase*.py` | QIM/RS watermark with Fourier–Mellin sync. Not used by mist2; its 73 geometry tests still pass. |

Data flow on `main`: photo → (cloak) → watermark with self-test → published bytes → signed, chained registry record. Suspect image → direct read → else pHash + alignment + read → else (lineage) pHash margin → "proven", "likely derived", or "not found".

### 1.2 What exists only on unmerged branches

| PR | Branch | Adds | State of evidence |
|---|---|---|---|
| #5 | `eval/face-recreation` | Face-recreation test harness (ArcFace, LFW, SD 1.5 img2img, small LoRA test) | Measured on 30 identities; results copied to `main`, code not |
| #6 | `cloak/pipeline-eot` (base #5) | `cloak_sd.py`: PhotoGuard-style attack on the whole SD 1.5 pipeline | Measured: no useful gain at 30× the cost |
| #10 | `tests/e2e` | End-to-end protect → share 21 ways → `trace()` test, 500 and 5,000-photo registries | Measured on 100 photos, 4,000 negative queries |
| #11 | `lineage/closed-models` | C2PA reading, "rebuild the original" test, SDXL inversion evaluation | Rebuild approach failed; SDXL inversion measured on 180 held-out queries per column |
| #13 | `lineage/sdxl-trace` | `src/mist2/inversion.py`: DDIM inversion route C inside `trace()` | Code check on 12 queries per row; 6 unit tests with a fake model; two small changes made after the GPU check were not re-run |

---

## 2. Feature inventory with evidence

Classification used: **Tested** = implemented and tested; **Under-tested** = implemented but insufficiently tested; **Experimental**; **Proposed** = not implemented; **Failed/Deprecated**.

### 2.1 Main branch

| Feature | Status | Evidence (source and test) |
|---|---|---|
| Spread-spectrum DCT watermark, keyed MAC, RS | **Tested** | `tests/test_mist2.py` roundtrip, attacks, no false positives; `scripts/bench_v2.py` 48 crops: JPEG 50–90 100%, JPEG 30 92%, WebP 60 75%, 0/48 false positives; e2e (PR #10) 93–100% on shared copies |
| Self-calibrating strength | **Tested** | `pipeline.protect`, `test_pipeline_protect_verify`; PSNR 41–44 dB reported |
| Watermark under AI regeneration | **Failed** (as theory predicts) | 0% after SD 1.5 img2img 0.5; lost at 0.3 on 3 README photos; a 30-image test at ≤0.3 has never been run |
| Signed, hash-chained registry | **Tested** | `test_registry_chain_and_tamper`, `test_extra_fields_are_signed_and_chained` |
| Merkle root | **Under-tested** | One assertion; no inclusion or consistency proofs; no domain separation (see 2.3) |
| Public timestamp anchoring | **Proposed** | `anchor_statement()` only returns the text "submit merkle_root to OpenTimestamps / an RFC 3161 TSA" |
| Key rotation, revocation, key IDs | **Proposed** (not even proposed in docs) | No code |
| pHash + 52 views + Hamming index | **Tested**, with a performance defect | Finder tests; e2e 500 vs 5,000 registry: `trace()` 0.5 → 3.3 s, registry open 1 → 47 s. I measured the index load locally: 10k/20k/40k hashes take 0.06/0.71/2.99 s, i.e. quadratic (`np.vstack` per insert) |
| Finder with SIFT alignment | **Tested**, with known gaps | 18/18 for JPEG 50, screenshot sim, mirror, crop 20%, rotate 15°; crop+rotate+resize 1/18; e2e: phone screenshot 0/100, 25% corner crop 0/100, rotate 5° 45/100 |
| URL candidate fetching | **Under-tested** | `iter_urls` has no test |
| CLI | **Under-tested** | No CLI tests |
| Lineage route A (stamp + signed `derived_from`) | **Tested** | 13 unit tests; GPU eval 60/60 proven as is and after JPEG 75; 10/60 proven after crop + shrink + JPEG (50 more by fingerprint); 0/60 proven after a second img2img at 0.3 |
| Lineage route B (pHash margin in `trace()`) | **Tested** | Cut-off 25 bits chosen on 2,000 fresh photos, 2 false links in 4,000 test queries; SD 1.5 at 0.5 links 230/360 |
| Learned embeddings (CLIP, DINOv2) for lineage | **Experimental** | Lost to pHash in the lineage test; CLIP at its calibrated threshold linked 0 |
| DDIM inversion + colour layout tracer (SD 1.5) | **Experimental** | Scripts only on `main`: SD 1.5 at 0.7/0.9 → 348/237 of 360 linked, 4 false links in 4,000; white-box (tracer = generator) |
| Cloak (VAE encoder PGD + EOT) | **Experimental**, not protection | 30 LFW faces, SD 1.5 at 0.5: same person 70% → 23% (CI −63 to −30 points); after JPEG 75: 53%; 0.3: 100/97/97%; 0.7: 7/3/0%; protected photo itself still recognised 100% |
| Cloak vs LoRA personalisation | **Experimental**, inconclusive | 3 identities, 62/42/54% |
| AI-protection evaluation on Modal | **Tested** as tooling | Workflows and reports; GPU non-determinism up to 10 points between repeat runs |
| C2PA manifest export | **Proposed** | README roadmap item 3 |
| Learned watermark layer (e.g. TrustMark) | **Proposed** | README roadmap item 1 |
| SSCD/DINOv2 + FAISS index, crawler feed | **Proposed** | README roadmap item 2 |
| v1 engine (QIM, sync templates, Fourier–Mellin) | **Deprecated** | Archived; replaced because of measured failures listed in `docs/MIST2.md` |

### 2.2 Unmerged branches

| Feature | Status | Evidence |
|---|---|---|
| Face-recreation harness (#5) | **Experimental**, measured | Actions run 48473165220; void first run documented |
| Pipeline cloak `cloak_sd.py` (#6) | **Failed** (not adopted) | After JPEG at 0.5: 40% vs 43% for the current cloak (cosine −0.011); weaker without JPEG; 99 s/photo |
| End-to-end test (#10) | **Tested** (code unmerged) | Run 48533423998 |
| "Rebuild the original" for closed models (#11) | **Failed** | 25 of 1,440 linked; adding it to the best tracer lowered results |
| SDXL inversion (#11) | **Experimental**, measured | SDXL-Turbo 0.7: 24 → 83 of 180 held-out, 0 false links in 1,800; 0.9: 0 |
| Inversion route in `trace()` (#13) | **Under-tested** | 12 queries per row (12/12, 9–11/12, 7/12, 0/12 unrelated); its docstring quotes 172/360 for SDXL-Turbo 0.7, which includes the half used for choosing; the held-out figure is 83/180 |

### 2.3 Claims checked, and problems found in the code

Claims that hold up when checked against code: the false-accept bounds (5 × 2⁻²⁴ ≈ 3 × 10⁻⁷ per direct read; × 8 dihedral variants ≈ 2.4 × 10⁻⁶; `trace()` tries two keys, so 4.8 × 10⁻⁶, which its own note states), the 96-bit payload, the strength ladder, the 25-bit pHash default, and the "not in `trace()`" caveats.

Problems the README does not mention:

1. **Quadratic fingerprint index load.** `HashIndex.add` copies the whole matrix on every insert. With 52 views per photo this explains most of the 47 s registry open at 5,000 photos. A preallocated or batched load fixes it.
2. **Merkle tree construction.** No leaf/interior prefix (RFC 6962 uses 0x00/0x01) and the odd last node is duplicated, the pattern behind Bitcoin's CVE-2012-2459. Low severity here because entry hashes are unique, but it is non-standard and gives no inclusion or consistency proofs, so a third party cannot check one record against a published root without the whole log.
3. **Watermark verification is private.** The tag is an HMAC under one global embed key. Only the key holder can verify, so "proof" means showing the key to an arbiter. If the key leaks, anyone can forge marks for any ID or subtract the known chip pattern. The key sits unencrypted on disk.
4. **Registration is not authorship.** Anyone can protect and register someone else's photo first. Only an external timestamp plus capture-time credentials (for example C2PA from a camera) can strengthen a "made it first" claim. The README's word "prove" should be scoped to "this record existed and was signed by this key at time T, once anchored".
5. **Finder route 2 checks only the best pHash hit** and returns "fingerprint-only" without the margin test that `trace()` uses, so `find` can report a look-alike that `trace()` would reject.
6. **Canonical JSON for signatures** is `json.dumps(sort_keys=True)`; fine for the current field types, fragile for floats and Unicode. RFC 8785 (JCS) or CBOR/COSE would be standard.
7. **The face report calls the cloak a transfer test** between `sd-vae-ft-mse` and the SD 1.5 VAE. Those two share the same encoder (only the decoder was fine-tuned), so the cloak is effectively white-box on the encoder. The 70% → 23% result is a white-box result.
8. **Repository hygiene.** No CI runs `pytest`; `requirements` are unpinned; no licence; the archived v1 code and phase scripts make up most of the source tree; `_png_bytes` writes JPEG.

---

## 3. Research literature review

Each entry: what it shows, and what it means for Mist. Links were checked by search on 10 December where it mattered; arXiv IDs are given so each can be found directly.

### 3.1 Workstream A: perception resistance

| Work | Finding | For Mist |
|---|---|---|
| PhotoGuard, Salman et al., ICML 2023 ([arXiv 2302.06588](https://arxiv.org/abs/2302.06588)) | Encoder and diffusion attacks on SD raise the cost of editing | Mist's cloak is this encoder attack; PR #6 was the diffusion attack |
| Glaze, Shan et al., USENIX Sec 2023 ([2302.04222](https://arxiv.org/abs/2302.04222)) | Style cloaks against mimicry | Style, not identity; same purification weakness |
| Nightshade, Shan et al., IEEE S&P 2024 ([2310.13828](https://arxiv.org/abs/2310.13828)) | Poisons training data for prompt concepts | A training-time attack; not what Mist protects against |
| Mist (Liang et al.), ICML 2023 ([2302.04578](https://arxiv.org/abs/2302.04578)) | Textural loss + semantic loss against SD | Same name as this project; the texture target in `cloak.py` follows it |
| Fawkes, Shan et al., USENIX Sec 2020 ([2002.08327](https://arxiv.org/abs/2002.08327)); LowKey, Cherepanova et al., ICLR 2021 ([2101.07922](https://arxiv.org/abs/2101.07922)) | Cloaks against face recognisers, ensembles of surrogate models | The closest prior work to "face-recognition embedding disruption" |
| Radiya-Dixit and Tramèr, ICLR 2022 ([2106.14851](https://arxiv.org/abs/2106.14851)) | Face cloaks fail against adaptive training and against later models | The defender commits once, the attacker adapts later. This is the central risk for A and B |
| Hönig et al., ICLR 2025 ([2406.12027](https://arxiv.org/abs/2406.12027)) | Simple noisy upscaling and fine-tuning defeat Glaze, Mist, Anti-DreamBooth | Already cited in the README; add noisy upscaling to Mist's purification set |
| LightShed, Foerster et al., USENIX Sec 2025 ([paper page](https://www.usenix.org/conference/usenixsecurity25/presentation/foerster)) | Learns to detect and strip Glaze/Nightshade-style perturbations | A learned remover is the realistic adversary; benchmark against it |
| DiffPure, Nie et al., ICML 2022 ([2205.07460](https://arxiv.org/abs/2205.07460)); IMPRESS, Cao et al., NeurIPS 2023 ([2310.19248](https://arxiv.org/abs/2310.19248)); GrIDPure, Zhao et al., CVPR 2024 ([2312.00084](https://arxiv.org/abs/2312.00084)) | Diffusion and consistency purification remove protective perturbations | Required purification baselines in ARENA |
| EOT, Athalye et al., ICML 2018 ([1707.07397](https://arxiv.org/abs/1707.07397)); ensemble transfer, Liu et al., ICLR 2017 ([1611.02770](https://arxiv.org/abs/1611.02770)); universal perturbations, Moosavi-Dezfooli et al., CVPR 2017 ([1610.08401](https://arxiv.org/abs/1610.08401)) | Robustness through transformations; transfer through ensembles; image-agnostic perturbations | The three standard tools for transformation-robust, multi-model optimisation |
| Hu et al., 2025 ([2505.01050](https://arxiv.org/abs/2505.01050)); M-Attack, Li et al., 2025 ([2503.10635](https://arxiv.org/abs/2503.10635)) | Perturbations crafted on open encoders transfer to GPT-4o, Claude and Gemini | Transfer to closed VLMs is achievable today, so a VLM-resistance experiment is not hopeless; durability against model updates is untested |
| LPIPS, Zhang et al., CVPR 2018 ([1801.03924](https://arxiv.org/abs/1801.03924)) | Learned perceptual distance | Budget and report perceptual change with it, separately from machine metrics |

### 3.2 Workstream B: generation resistance

| Work | Finding | For Mist |
|---|---|---|
| Anti-DreamBooth, Van Le et al., ICCV 2023 ([2303.15433](https://arxiv.org/abs/2303.15433)) | Perturbations that spoil DreamBooth fine-tuning | Baseline for the LoRA/personalisation test |
| MetaCloak, Liu et al., CVPR 2024 ([2311.13127](https://arxiv.org/abs/2311.13127)) | Meta-learned, transformation-robust anti-personalisation | Strongest published baseline for robust anti-LoRA |
| Xue et al., ICLR 2024 ([2311.12832](https://arxiv.org/abs/2311.12832)) | The encoder is the vulnerable part; score distillation makes protection cheaper | Supports keeping an encoder-level attack, and offers a cheaper optimiser than PR #6 |
| IDProtector, Song et al., CVPR 2025 ([2412.11638](https://arxiv.org/abs/2412.11638)) | Adversarial encoder against ID-preserving generators (InstantID, IP-Adapter, PhotoMaker) | Zero-shot identity generators read faces through recognition encoders, not the SD VAE. Mist's VAE cloak does not target them at all |
| InstantID ([2401.07519](https://arxiv.org/abs/2401.07519)), IP-Adapter ([2308.06721](https://arxiv.org/abs/2308.06721)), PhotoMaker ([2312.04461](https://arxiv.org/abs/2312.04461)), DreamBooth ([2208.12242](https://arxiv.org/abs/2208.12242)), LoRA ([2106.09685](https://arxiv.org/abs/2106.09685)) | The identity-recreation workflows | The threat models the benchmark must include |
| ArcFace ([1801.07698](https://arxiv.org/abs/1801.07698)), AdaFace ([2204.00964](https://arxiv.org/abs/2204.00964)) | Face recognisers | Use several, and keep one out of any optimisation as a held-out judge |

### 3.3 Workstream C: persistent watermarking and provenance

| Work | Finding | For Mist |
|---|---|---|
| Zhao et al., NeurIPS 2024 ([2306.01953](https://arxiv.org/abs/2306.01953)) | Pixel watermarks are provably removable by regeneration | Matches Mist's own result; no pixel watermark will survive uncooperative regeneration |
| Saberi et al., ICLR 2024 ([2310.00076](https://arxiv.org/abs/2310.00076)); WAVES, An et al., ICML 2024 ([2401.08573](https://arxiv.org/abs/2401.08573)) | Robustness/imperceptibility trade-off; standard watermark stress benchmark | Use WAVES attacks in ARENA |
| HiDDeN ([1807.09937](https://arxiv.org/abs/1807.09937)), StegaStamp ([1904.05343](https://arxiv.org/abs/1904.05343)), TrustMark, Bui et al. ([2311.18297](https://arxiv.org/abs/2311.18297)), Watermark Anything, Sander et al., ICLR 2025 ([2411.07231](https://arxiv.org/abs/2411.07231)) | Learned post-hoc watermarks; WAM localises marks and survives splicing | Candidate learned layer under Mist's ID, MAC and registry |
| VINE, Lu et al., ICLR 2025 ([2410.18775](https://arxiv.org/abs/2410.18775)) | Watermark built on a generative prior, robust to many image-editing models; W-Bench benchmark | The most directly relevant candidate for "survives AI edits"; measure it on Mist's img2img settings |
| Soft-binding benchmark, Kazempourradi et al., Oct 2026 ([2610.04151](https://arxiv.org/abs/2610.04151)) | 12 watermarks and 21 fingerprints compared as C2PA soft bindings; PixelSeal strongest; TrustMark blind detectors fired on 5.9–15.3% of unmarked images; watermark + fingerprint together covered 69% of copies; embedding a mark moved 62% of ISCC codes past threshold | Confirms Mist's dual design (mark + fingerprint); warns to check that the mark does not disturb the fingerprint, and to verify the payload, never a blind "mark present" bit |
| Tree-Ring, Wen et al., NeurIPS 2023 ([2305.20030](https://arxiv.org/abs/2305.20030)); Gaussian Shading, Yang et al., CVPR 2024 ([2404.04956](https://arxiv.org/abs/2404.04956)); Stable Signature, Fernandez et al., ICCV 2023 ([2303.15435](https://arxiv.org/abs/2303.15435)) | Watermarks inserted *during* generation (initial noise, or a fine-tuned decoder) | Only usable in Route 1 (cooperative generation): Mist's wrapper could mark its outputs this way instead of post-hoc |
| Müller et al., CVPR 2025 ([2412.03283](https://arxiv.org/abs/2412.03283)) | Semantic watermarks like Tree-Ring can be forged and removed black-box | Never treat a semantic mark as proof without a signed record behind it |
| SynthID-Image, Google DeepMind, 2025 ([2510.09263](https://arxiv.org/abs/2510.09263)) | Provider-side watermark deployed on over ten billion images | A closed system; Mist cannot read it, but its existence confirms Route 1 is how industry does provenance |
| C2PA specifications ([2.2 guidance](https://c2pa.org/specifications/specifications/2.2/guidance/Guidance.html), [soft-binding API](https://c2pa.org/specifications/specifications/2.2/softbinding/Decoupled.html)); [Durable Content Credentials](https://contentauthenticity.org/blog/durable-content-credentials) | Signed manifests with ingredients, plus "soft bindings" (watermark or fingerprint) that recover a stripped manifest | The standard Mist should export to: manifest + Mist watermark ID + pHash as soft bindings. PR #11 found no evidence that ChatGPT or Gemini record the uploaded photo as an ingredient |
| LatentTracer, Wang et al., ICML 2024 ([2405.13360](https://arxiv.org/abs/2405.13360)); data attribution, Wang et al., ICCV 2023 ([2306.09345](https://arxiv.org/abs/2306.09345)); DDIM ([2010.02502](https://arxiv.org/abs/2010.02502)) | Tracing generated images by inversion without a watermark; attributing outputs to training images | Prior art for Mist's Route 2 inversion tracer; LatentTracer is a baseline to compare with |
| SSCD, Pizzi et al., CVPR 2022 ([2202.10261](https://arxiv.org/abs/2202.10261)); DINOv2 ([2304.07193](https://arxiv.org/abs/2304.07193)) | Copy-detection descriptors | For the "find it anywhere" index; the benchmark above found DINOv2 the best permissively licensed one |

### 3.4 Workstream D: post-quantum cryptography

| Source | Content | For Mist |
|---|---|---|
| FIPS 204 ML-DSA, FIPS 203 ML-KEM, FIPS 205 SLH-DSA ([NIST, Aug 2024](https://csrc.nist.gov/projects/post-quantum-cryptography)) | Standardised lattice signatures, lattice KEM and hash-based signatures | ML-DSA-65 for record signatures; SLH-DSA as a conservative option for long-lived root keys |
| NIST IR 8547 final ([PDF](https://nvlpubs.nist.gov/nistpubs/ir/2026/NIST.IR.8547.pdf); [summary](https://www.helpnetsecurity.com/2026/10/28/nist-post-quantum-cryptography-migration-roadmap/)) | Quantum-vulnerable public-key crypto deprecated after 2030, disallowed after 2035 | Ed25519-only records become non-compliant evidence in that window |
| IETF composite ML-DSA ([draft-ietf-lamps-pq-composite-sigs](https://datatracker.ietf.org/doc/draft-ietf-lamps-pq-composite-sigs/)) | Composite Ed25519 + ML-DSA signatures where both must verify | The pattern to follow for hybrid records |
| pyca/cryptography 47–48 ([changelog](https://cryptography.io/en/latest/changelog)); [Trail of Bits, Jun 2026](https://blog.trailofbits.com/2026/06/30/shipping-post-quantum-cryptography-to-python/) | ML-DSA and ML-KEM in the default PyPI wheels from 48.0.0 (May 2026) | No new dependency needed; pin `cryptography>=48` |
| RFC 6962 / 9162 (Certificate Transparency), RFC 3161, OpenTimestamps | Standard Merkle logs with inclusion/consistency proofs; trusted and Bitcoin-anchored timestamps | Replace Mist's ad-hoc Merkle root; anchoring makes old Ed25519 records durable evidence of time |

Key point: lattice cryptography secures who signed what and when. It does nothing against image recognition and must never be described as protection.

### 3.5 Workstream E: advanced representations

There is no published evidence that hiding depth, extra latent channels or "multi-dimensional" structure inside an ordinary 2D image is more robust than a learned watermark. Any such data lives either in pixels (where it is a watermark or steganography and obeys the same capacity–robustness–invisibility trade-off, and the same regeneration removal result) or in metadata (which screenshots and uploads strip). Multi-scale redundancy and feature-space marks are worth one comparison against WAM, VINE and PixelSeal inside ARENA; nothing more until that comparison shows a gain.

---

## 4. Gap analysis

| Objective | What Mist has | Gap | Size |
|---|---|---|---|
| 1. Perception resistance | Nothing aimed at recognisers or VLMs; the cloak leaves faces 100% recognisable | Whole workstream; no evidence of transfer; purification and adaptive-attacker risk | Large, uncertain |
| 2. Generation resistance | VAE cloak: helps SD 1.5 img2img at 0.5 on clean files only (white-box) | Held-out generators (SDXL, SD 3.5, FLUX), zero-shot identity generators (InstantID, PhotoMaker, PuLID), LoRA with ≥30 identities, robustness to JPEG and purification | Large, uncertain |
| 3. Persistent provenance, cooperative | Route A stamp + signed `derived_from`, 60/60 proven | No C2PA manifest; post-hoc stamp dies under a second edit; no in-generation (Tree-Ring-style) mark option; wrapper only for open models | Medium, well understood |
| 3. Persistent provenance, uncooperative | pHash margin in `trace()`; inversion (SD 1.5, SDXL) on branches | Inversion not in `trace()` on main; SDXL at 0.9 and closed models untraceable; false links ≈1 in 1,000 vs a 1 in 100,000 goal; screenshots and corner crops missed; thresholds measured only at 500 registered photos | Medium–large |
| 4. Cryptographic verification | Ed25519 records, hash chain, Merkle root | Standard log with proofs; real anchoring; key IDs, rotation, revocation; hybrid ML-DSA; publicly verifiable claims; protected key storage; signed export format (C2PA / COSE) | Medium, high certainty |
| Cross-cutting: evaluation | 11 good single-purpose reports | One benchmark, frozen splits, held-out models, CIs everywhere, configs and model hashes recorded, CI for unit tests | Medium, prerequisite for all |

---

## 5. Prioritised technical roadmap

Each phase ends at a gate; a failed gate is written up as a negative result, as the repo already does well.

| Phase | Work | Depends on | Gate to pass |
|---|---|---|---|
| **0. Audit and hygiene** (this report) | Decide PRs #5, #6, #10, #11, #13; add pytest CI; pin dependencies; licence decision; fix quadratic index load | — | You review this report |
| **1. ARENA benchmark** | Shared datasets, splits, model zoo, metric library, configs, report generator; re-run current `main` as baseline | 0 | Baseline reproduces earlier published numbers within their CIs |
| **2. VEIL v2 provenance** (CPU only) | Versioned signed manifest; RFC 6962-style log with proofs; OpenTimestamps/RFC 3161 anchoring; key IDs, rotation, revocation; hybrid Ed25519 + ML-DSA-65; C2PA export with soft bindings | 0 | All v1 registries still verify; proofs verify; tamper tests fail as expected |
| **3. Transfer study** (cheap GPU) | Existing cloaks scored on held-out generators, recognisers, VLMs and purifiers | 1 | Go/no-go for AEGIS: does any effect survive on a model it was not optimised against? |
| **4. TRACE integration** | Merge-ready inversion route; screenshot and corner-crop fixes; SSCD/DINOv2 + FAISS; learned watermark layer compared (TrustMark, WAM, VINE, PixelSeal); thresholds at 5k–50k registered | 1 | False links ≤1 in 10,000 measured on ≥30,000 negatives before raising the goal further |
| **5. AEGIS research** (only on a "go") | Multi-model ensemble perturbations with LPIPS budget and EOT; face, VLM and generator targets; adaptive attacker tests | 3 | Keeps ≥50% of effect after JPEG + one learned purifier on held-out families, LPIPS ≤ 0.05 |
| **6. Generation resistance** | Identity benchmark across img2img, LoRA, zero-shot ID generators | 1, 5 | Reduced identity reproduction (not just worse images) with CIs that exclude zero, on held-out generators |
| **7. Integration** | Stable parts into the library with regression tests and documented limits | each gate | — |
| **Parked: Workstream E** | One comparison inside Phase 4 | 4 | Beats the best learned watermark on ARENA |

Phases 2 and 3 can run in parallel once Phase 1's dataset and model loaders exist.

---

## 6. Benchmark design: MIST-ARENA

**Datasets (versioned manifests with SHA-256 and licence per file; images never redistributed).**

| Set | Source | Size (start) | Splits |
|---|---|---|---|
| Faces with identities | CelebA identity labels with CelebA-HQ crops (research use), plus LFW for continuity | 300 identities × 4 photos | Identity-disjoint: 100 dev, 50 val, 150 test |
| Non-face photos | Unsplash Lite (already used), COCO val2017 | 600 | 200 dev / 100 val / 300 test |
| Registry distractors | Unsplash Lite, Open Images | 5,000 → 50,000 | Disjoint from sources |
| Negatives for false links | Fresh photos never registered, each once AI-edited and once untouched | ≥30,000 queries | Half sets thresholds, half measures them |

The test split is run once per release and never used for tuning. Thresholds are fixed on val before the test run and written into the config.

**Model zoo, split into "optimise-against" and "held-out" families** (held-out models never see the optimiser):

| Role | Optimise against | Held out |
|---|---|---|
| Face recognition | ArcFace (insightface), FaceNet | AdaFace, a second insightface pack |
| Face detection | RetinaFace | SCRFD, YuNet (OpenCV) |
| Classification | ResNet-50, ViT-B | ConvNeXt, EVA |
| Vision–language | CLIP ViT-L/14, SigLIP | OpenCLIP ViT-H, DINOv2, an open VLM (e.g. Qwen2.5-VL) for captions and questions |
| Generators | SD 1.5 VAE/UNet | SDXL, SD 3.5, FLUX.1-schnell |
| Identity generators | — | IP-Adapter-FaceID, InstantID, PhotoMaker, LoRA/DreamBooth on SD 1.5 and SDXL |
| Watermarks (comparison) | — | TrustMark, WAM, VINE, PixelSeal, Mist |

**Transformations and attacks.** JPEG 95/75/50, WebP, resize 0.5/0.75, centre and corner crops, rotation, blur, phone screenshot inside app bars, social re-share chain, noise; purifiers: DiffPure-style, GrIDPure, noisy upscaling (Hönig), a learned remover in the LightShed style; img2img strengths 0.1–0.9; WAVES attack set for watermarks.

**Metrics (reported separately per family, never blended):**

| Metric | Purpose |
|---|---|
| PSNR, SSIM, LPIPS, DISTS; a small 2-alternative human test (20 raters) for any method that claims "invisible" | Human-visible quality |
| Face verification rate at a fixed 1% FAR threshold; cosine to a *different* photo of the person | Identity protection |
| Face detection rate | Face perception resistance |
| Top-1 accuracy | Classification resistance |
| Image–text and image–image retrieval similarity; caption and VQA accuracy | Semantic perception resistance |
| Proven / linked / missed per transformation | Watermark and tracing persistence |
| False links per query, with registry size stated | Forensic reliability |
| Seconds per image, peak GPU memory, hardware | Cost and deployment |

**Statistics.** Wilson or Clopper–Pearson intervals for rates; paired bootstrap for differences against the unprotected condition; for false-link rates, the rule of three (0 in N means < 3/N at 95%), so a 1 in 100,000 claim needs about 300,000 negative queries; run-to-run seeds varied and reported, since repeat runs already differed by up to 10 points.

**Reproducibility.** One YAML config per run, hashed into the report; model weights pinned to Hugging Face commit SHAs; seeds, library versions, GPU type and cost written into every JSON; a CPU "tiny" mode that runs in pytest CI with random weights, as the lineage tests already do.

---

## 7. Proposed module structure

These are proposed modules, not existing features. The aim is to move files, not rewrite them; `src/mist2` keeps working through re-exports.

```
src/mist/
  veil/      provenance and verification
    watermark.py      (from mist2/watermark.py, unchanged pixels)
    registry.py       (v1 reader kept; v2 manifest + log)
    manifest.py       versioned payload: mist.manifest/2 (JSON-JCS or CBOR)
    tlog.py           RFC 6962-style tree, inclusion/consistency proofs, checkpoints
    anchor.py         OpenTimestamps / RFC 3161
    keys.py           key IDs, rotation and revocation records, hybrid signer
    c2pa_export.py    manifest + soft bindings
  trace/     forensic source identification
    fingerprint.py, finder.py, align.py, lineage.py, inversion.py (from #13)
    index.py          FAISS / binary index, batched loading
  aegis/     research only; nothing imported by protect() unless asked
    cloak_vae.py      (today's cloak.py), cloak_sd.py (#6), ensemble.py (new)
  arena/     benchmark
    datasets.py, models.py, transforms.py, metrics.py, stats.py, report.py
experiments/ one folder per study with config, script, report (replaces scattered scripts/)
legacy/      v1 engine and phase scripts, moved out of src/
```

**API sketch.**

- `veil.protect(img, keys, registry, *, cloak=None) -> Protected` (same behaviour as today's `pipeline.protect`).
- `veil.verify(img, keys, registry) -> Verification` with `proof_level` ∈ {`cryptographic`, `fingerprint`, `none`}.
- `trace.trace(img, keys, registry, routes=("stamp","phash","inversion")) -> Trace` with `evidence` ∈ {`proof`, `likely`, `none`} and a calibrated false-link rate attached to every "likely".
- `arena.run(config_path) -> ReportJSON`.

**Payload versions.** Pixel payload stays the 96-bit v1 format so every existing mark still reads. Registry records gain `"v": 2` with `key_id`, an `algs` list and a `sigs` object (`ed25519`, `ml-dsa-65`); v1 records remain valid and become leaves of the new log in their original order, so they get inclusion proofs too.

---

## 8. Compute and hardware estimate

Prices are Modal list prices as used in earlier runs (L4 about $0.80 per GPU-hour; A100 40 GB about $2.10; H100 about $4.00). Check the price page before each run; the "ask first above $5 per run" rule stays.

| Phase | Hardware | Estimate | Basis |
|---|---|---|---|
| 0, 2 (hygiene, VEIL v2) | CPU, laptop | $0 | No models |
| 1 (ARENA baseline) | L4 | 10–20 GPU-h, about $8–16 | Earlier face test about $0.90 per run, heavy lineage $2.12 |
| 3 (transfer study) | L4 for SD 1.5/SDXL; A100 for FLUX and SD 3.5 | 15–30 GPU-h, about $20–45 | 150 identities × 4 conditions × 4 generators |
| 4 (TRACE) | L4 | 15–25 GPU-h, about $12–20 | Inversion 1.3 s per photo to index, 5 s per query with SDXL |
| 5 (AEGIS ensemble) | A100 40 GB | 25–50 GPU-h, about $55–105 | Ensemble of 6–9 encoders, ~1–3 min per image per config |
| 6 (generation resistance) | L4 + A100 | 40–70 GPU-h, about $50–110 | LoRA ~15 min per identity per condition; zero-shot ID generators on SDXL/FLUX |
| **Total** | | **about $150–300** | Plus about 20% for re-runs |

Local hardware: a 24 GB GPU covers everything except FLUX ensembles; 16 GB of RAM is enough for CPU-only VEIL and unit tests. Storage: ~30 GB of model weights; datasets stay outside the repo.

This audit used no GPU and no Modal credit.

---

## 9. Risks and likely failure modes

1. **Adaptive attackers win against perturbations.** Purification, noisy upscaling, learned removers and newer models undo cloaks (Hönig, LightShed, Radiya-Dixit and Tramèr). Likely outcome for A and B; plan for a well-documented negative result.
2. **White-box optimism.** Every current protection number is white-box on SD 1.5. Without held-out models, results will overstate protection.
3. **Benchmark leakage.** Tuning on test data inflates numbers; the first lineage cut-off already had to be re-measured for this reason.
4. **Features fighting each other.** The cloak measurably hurts tracing; watermarks can move fingerprints. Every new layer needs an interaction test.
5. **False attribution.** At about 1 in 1,000, "likely derived from" can wrongly accuse someone. Keep it labelled as evidence and keep the 1 in 100,000 goal before any public-facing use.
6. **Registry scale.** Margin thresholds were measured at 500 registered photos; they drift as the registry grows.
7. **Key compromise.** One symmetric embed key stored in plain files controls every mark.
8. **Overclaiming "proof of ownership".** Registration proves who registered when, not who took the photo.
9. **Dual use.** Perturbations that make images unreadable to classifiers could also evade content-moderation and safety classifiers. Exclude safety classifiers as optimisation targets and do not release a universal perturbation generator.
10. **Licences and ethics.** insightface weights and FLUX.1-dev are non-commercial; CelebA and LFW are research-only; faces must never be redistributed; the repo has no licence; another project is also called Mist.
11. **Non-determinism and budget.** GPU runs varied by up to 10 points; free credit is finite, so pilots first.
12. **Scope.** Five workstreams is a lab's agenda. Sequencing with gates is what keeps it finishable.
13. **Closed models are out of reach** for uncooperative tracing; only cooperative provenance (C2PA, provider watermarks) covers them.

---

## 10. First three implementation tasks

### Task 1. MIST-ARENA v0 and a baseline of current `main`

Build the shared benchmark and re-measure what exists.

Acceptance criteria:
- `python -m mist.arena run configs/baseline.yaml` runs end to end; a `--tiny` mode runs on CPU in under 5 minutes inside a new pytest CI workflow.
- Dataset manifests list every file with SHA-256, source and licence; face splits are identity-disjoint and the test split is frozen (its hash is in the repo).
- Model weights pinned by Hugging Face commit SHA; seeds, versions, GPU, runtime and cost recorded in every result JSON, with a versioned schema.
- Baseline report for `main`: watermark under ordinary edits, finder, `trace()` on SD 1.5 at 0.3/0.5/0.7, cloak on SD 1.5 at 0.5, each with 95% intervals; numbers agree with the earlier reports within those intervals, or the difference is explained.
- Fingerprint index loads without quadratic cost (5,000-photo registry opens in under 5 s), with a regression test.
- Estimated cost under $16; nothing merged to `main` without your word.

### Task 2. VEIL v2: versioned manifest, verifiable log and hybrid post-quantum signatures

CPU only.

Acceptance criteria:
- `mist.manifest/2` defined and documented; canonical encoding by RFC 8785 or CBOR; records carry `key_id`.
- RFC 6962-style tree (0x00 leaf / 0x01 node prefixes) with inclusion and consistency proofs and a signed checkpoint; existing v1 entry hashes become leaves in order, so every existing record gets an inclusion proof.
- Hybrid signatures: Ed25519 and ML-DSA-65 (pyca `cryptography>=48`), both required to verify; known-answer tests; clear failure if the ML-DSA backend is missing.
- Key rotation record signed by old and new keys; revocation record; verification honours them, with tests.
- Anchoring: OpenTimestamps (or RFC 3161) proof created and verified for a checkpoint, with an offline test using a stored proof.
- Every existing registry and test passes unchanged; tamper tests (edit, delete, reorder, swap key) all fail verification.
- Measured overhead per record (bytes and milliseconds) written in the docs.

### Task 3. Transfer study of the existing cloaks

No new method yet. Answers whether perturbation work deserves more money.

Acceptance criteria:
- Uses ARENA's face test split (≥150 identities) and non-face split.
- Conditions: unprotected, current cloak, PR #6 cloak; each also after JPEG 75, resize 0.5 and noisy upscaling.
- Scored on held-out families only: SDXL, SD 3.5 and FLUX img2img at 0.3/0.5/0.7; AdaFace and a second recogniser; SigLIP/OpenCLIP retrieval; face detection; LPIPS and PSNR for quality.
- Paired differences with 95% bootstrap intervals; thresholds fixed on val before the test run.
- A written go/no-go: "go" only if some effect with an interval excluding zero survives JPEG on at least two held-out generator families.
- Estimated cost $20–45, pilot first; failed results documented as carefully as positive ones.

---

## Decisions for you

- Which open PRs to merge, close or keep as records: #5, #6 (I suggest closing it as a documented negative result), #10, #11, #13. Nothing goes into `main` until you say so.
- Whether to add a licence, and which.
- Whether to start Task 1 and Task 2 in parallel.

## How this audit was done

Read on 10 December 2026: README, `docs/` (MIST2, results index, every result report's headline, CLOSED_MODELS), all of `src/mist2/`, the tests, the workflows, and the diffs of the five unmerged branches. Ran `pytest` on CPU (121 passed, 2 skipped for lack of torch). Timed the fingerprint index load locally. Literature found by web search and from the papers' arXiv IDs. No code changed, nothing pushed to `main`, no GPU used.
