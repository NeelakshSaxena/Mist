# Mist

**Invisible ownership marks for photos, and a way to find and prove copies later.**

Mist hides a short, keyed ID inside an image, records the image in a signed, tamper-evident
registry, and checks suspect copies against that registry. A copy that has been re-compressed,
resized, screenshotted, mirrored, cropped or rotated can still be traced back to the original
and, in most of those cases, *proven* to be yours with a quantified false-accept rate.

It can also trace an AI-made image back to the registered photo it came from (*AI lineage*):
proven when the tool that made the image stamped it, and as a likely match from the image itself
when it did not.

An optional anti-AI "cloak" is included as a research feature. It is off by default, because
our own tests show it is easy to strip (see [Results](#results)).

> **Status: research prototype (December 2026).** The watermark, registry and finder work: in an
> end-to-end test, shared, filtered, mirrored and cropped copies of 100 photos were traced 93–100% of
> the time, almost all with proof. Real AI edits (Stable Diffusion img2img at strength 0.5) erase the
> watermark. AI lineage is a measured prototype: proven 60/60 when the generator stamps its output;
> without a stamp, light edits are traced about 9 times in 10 and heavy ones only with tools not yet
> in `trace()`. **The cloak ("shield") is not protection:** on 30 faces it cut AI recreation at medium
> edits only (70% → 23% still recognisable), and one JPEG save brought most of it back (53%). Every
> number below comes from a run in this repository; [every test is listed on one page](docs/results/README.md)
> with its report, sample size and pull request, and the limits are in [What works today](#what-works-today).

![Original, protected and amplified difference for three photos](docs/assets/examples/how_it_looks.jpg)

*Left: original. Middle: protected with Mist (watermark + registry, no cloak). Right: the
change Mist made, amplified 30×. PSNR 41–44 dB, SSIM 0.98. Freely licensed sample photos,
see [Credits](#licence-and-credits).*

---

## Contents

- [What Mist does](#what-mist-does)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [Examples](#examples)
- [Results](#results) ([every test on one page](docs/results/README.md))
- [What works today](#what-works-today)
- [Timeline](#timeline)
- [Roadmap](#roadmap)
- [Repository layout](#repository-layout)
- [Licence and credits](#licence-and-credits)

---

## What Mist does

| Step | What happens | Command |
|---|---|---|
| **Protect** | Embeds a 40-bit image ID (plus a keyed tag) into the photo's luminance, then tests the result against JPEG, resize, blur and noise, raising strength only as far as needed. | `protect` |
| **Register** | Stores a signed record of the published file: SHA-256, perceptual fingerprints, a small reference copy, owner key and time, chained to the previous record. | (part of `protect`) |
| **Find** | Checks candidate images (a folder or a list of URLs) against the registry. | `find` |
| **Prove** | Reads the ID back with the secret key. A match means the keyed tag verified: about 3 × 10⁻⁷ chance of a false accept for a direct read, at most 2.4 × 10⁻⁶ across all the variants the finder tries. | `verify` |
| **Trace AI images** | For an AI image made from a registered photo, names that photo. Proven if the generator recorded and stamped its output with `lineage.record_derivative()`; otherwise a likely match from the fingerprint, given only when one original clearly stands out. | Python: `lineage.trace()` |
| **Audit** | Re-checks the whole hash chain and prints a Merkle root you can timestamp publicly. | `audit` |

Mist is aimed at photographers and artists who want to show, later, that a copy circulating
online came from a file they registered first.

---

## How it works

```mermaid
flowchart LR
    A[Your photo] --> C{Cloak?<br/>optional, off by default}
    C -- no --> W[Watermark<br/>40-bit ID + 24-bit MAC<br/>+ Reed-Solomon parity]
    C -- yes --> K[Anti-AI cloak<br/>PGD against the SD VAE] --> W
    W --> T[Self-test<br/>JPEG 75/50, resize, blur, noise<br/>raise strength until all pass]
    T --> P[Published file]
    P --> R[(Registry<br/>Ed25519-signed, hash-chained<br/>fingerprints + reference copy)]

    S[Suspect image] --> F{Finder}
    F -- route 1 --> D[Read the watermark directly]
    F -- route 2 --> G[Fingerprint lookup<br/>then SIFT alignment<br/>then read the watermark]
    R -.-> G
    D --> V[Proven / similar only / not found]
    G --> V
```

**Watermark** ([`src/mist2/watermark.py`](src/mist2/watermark.py)). The payload is only 96 coded
bits: a 40-bit image ID, a 24-bit keyed MAC and 4 Reed-Solomon parity bytes. Each bit is spread
over hundreds of mid- and low-frequency DCT coefficients with a key-derived ±1 chip sequence
(spread spectrum), and embedded more strongly in textured blocks than in flat ones. The pattern
is defined on a 512 × 512 canonical frame, so a resized copy is simply resized back before
reading. A result counts only if the keyed MAC verifies; a chi-square p-value also reports
whether *some* mark is present when the ID cannot be read.

**Self-calibration** ([`src/mist2/pipeline.py`](src/mist2/pipeline.py)). `protect` embeds at
strength 4, attacks its own output (JPEG 75 and 50, 0.6× resize, blur σ = 1, noise) and steps the
strength up (4 → 8.5) until every attack still reads back, stopping at a 34 dB quality floor.

**Registry** ([`src/mist2/registry.py`](src/mist2/registry.py)). A SQLite log where every record
is signed with the owner's Ed25519 key and hashed together with the previous record. Changing
any old entry breaks the chain. `audit` prints a Merkle root: submit it to OpenTimestamps or an
RFC 3161 timestamp authority to prove *when* the log existed. No blockchain needed.

**Fingerprint and finder** ([`fingerprint.py`](src/mist2/fingerprint.py),
[`finder.py`](src/mist2/finder.py), [`align.py`](src/mist2/align.py)). Each registered image gets a
256-bit perceptual hash plus 52 crop and rotation views. The finder first tries to read the
watermark directly (also on mirrored and 90° variants). If that fails, it looks the image up by
fingerprint, aligns it to the stored reference with SIFT + RANSAC, and reads the watermark
again. That second route is what recovers cropped and rotated copies.

**Cloak, optional** ([`src/mist2/cloak.py`](src/mist2/cloak.py)). A PhotoGuard-style encoder
attack: projected gradient descent finds a perturbation (L∞ ≤ 4/255 by default, weaker in flat
areas) that pulls Stable Diffusion's VAE latent towards an unrelated texture, optimised through
differentiable JPEG, blur and resize. It only runs when you pass `--cloak` and needs PyTorch, the
VAE weights and ideally a GPU.

---

## Quickstart

Python 3.10+.

```bash
git clone https://github.com/NeelakshSaxena/Mist.git && cd Mist
pip install -r requirements-mist2.txt
```

Command line:

```bash
python -m src.mist2.cli init    --dir mistdata                    # asks for a passphrase; writes embed.keyring + owner.key.enc (back them up)
python -m src.mist2.cli protect photo.jpg photo_mist.png --dir mistdata
python -m src.mist2.cli verify  repost.jpg --dir mistdata         # is this ours?
python -m src.mist2.cli find    ./downloaded_candidates --dir mistdata
python -m src.mist2.cli audit   --dir mistdata                    # chain check + Merkle root
```

`protect` prints what it did:

```json
{
  "image_id": 418983989712,
  "strength": 4.0,
  "psnr_vs_original": 41.64,
  "cloak": null,
  "self_test": {"jpeg75": true, "jpeg50": true, "resize0.6": true, "blur1.0": true, "noise6": true},
  "warnings": ["no VAE supplied: image is watermarked but NOT cloaked against AI"]
}
```

From Python:

```python
import os, cv2
from src.mist2 import pipeline, registry as R

from src.mist2.veil.keystore import Keyring

embed_key = Keyring.generate()             # keep secret: reads and writes the mark (rotatable; see docs/KEYS.md)
owner, owner_pub = R.generate_owner_keys() # keep secret: signs your registry records
reg = R.Registry("registry.db")

res = pipeline.protect(cv2.imread("photo.jpg"), embed_key, owner, reg)
open("photo_mist.png", "wb").write(res.published_bytes)   # publish exactly these bytes

print(pipeline.verify(cv2.imread("repost.jpg"), embed_key, reg))
# {'found': True, 'route': 'watermark', 'watermark_verified': True, 'image_id': ..., 'signature_valid': True, ...}
```

AI lineage, where the image is generated (your app, or a wrapper around the model API):

```python
from src.mist2 import lineage

out = lineage.record_derivative(ai_image, res.image_id, embed_key, owner, reg,
                                model="sd-1.5-img2img", prompt="oil painting")
open("ai_out.png", "wb").write(out.published_bytes)        # stamped, signed, points to photo.jpg

t = lineage.trace(cv2.imread("found_somewhere.jpg"), embed_key, reg)
# stamped:  found=True, proven=True,  route='stamp',     chain=[<AI image id>, <photo.jpg id>]
# no stamp: found=True, proven=False, route='embedding', method='phash'  (a likely match, not proof)
# unknown:  found=False
```

Real output for all three cases is in [AI lineage, step by step](#ai-lineage-step-by-step).

To use the cloak: `pip install torch diffusers` and add `--cloak`
(GPU recommended; the first run downloads the `stabilityai/sd-vae-ft-mse` VAE).

Run the tests with `python -m pytest tests/test_mist2.py tests/test_lineage.py tests/test_cloak_eot.py`
and the watermark benchmark with `python -m scripts.bench_v2`. The AI lineage evaluation needs a GPU:
`scripts/modal_lineage_eval.py` runs it on Modal (about $0.40 and 30 minutes on an L4).

---

## Examples

### What survives

One protected photo, ten edits, and an unrelated photo as a control. Every edit was traced back
to the right registry record and proven by the watermark; the control matched nothing.

![A protected photo after ten common edits, each traced back to the registry](docs/assets/examples/survives_edits.jpg)

*Green: the watermark verified and returned the correct ID. "via fingerprint + align" means the
finder first aligned the copy to the registered reference. The combined crop + rotate + resize
case passes on this photo, but only 1 of 18 benchmark images (see [Results](#results)), so treat
it as a known gap.*

### Up close

A 1:1 crop of the original and the protected file. The full protected file is
[`coffee_protected.png`](docs/assets/examples/coffee_protected.png); it carries a mark made with
the public demo key in [`scripts/make_doc_examples.py`](scripts/make_doc_examples.py), so you can
read it back yourself.

![1:1 crop, original vs protected](docs/assets/examples/zoom_crop.png)

### What AI editing does

Stable Diffusion 1.5 img2img on a Modal L4, same prompt and seed for every input. Top row: what
goes in. Middle and bottom rows: what the model returns at strength 0.3 and 0.5. SSIM is measured
against the original photo, so lower means a less faithful AI copy.

![SD 1.5 img2img on an unprotected, watermarked, cloaked and cloaked-then-JPEG photo](docs/assets/examples/ai_coffee.jpg)

More: [cat](docs/assets/examples/ai_chelsea.jpg), [rocket](docs/assets/examples/ai_rocket.jpg),
numbers in [`ai_examples.json`](docs/assets/examples/ai_examples.json). What the three photos show:

- **The cloak visibly degrades the AI copy** of a pristine file: at strength 0.5 the SSIM falls
  from 0.58 to 0.47 (coffee), 0.39 to 0.29 (cat) and 0.76 to 0.50 (rocket).
- **One JPEG-75 save undoes most of it**: 0.58, 0.39 and 0.70, close to the uncloaked result.
- **The watermark is lost in every AI output, even at strength 0.3.**
- **The fingerprint still traced all of them** to the registry, but as "similar", not proven.

Three photos is an illustration. The measured numbers are in [Results](#results).

### How much the shield (cloak) works on faces

The cloak's real job is to stop an AI recreating what is in your photo, so it was tested on 30
people's faces (LFW). After a Stable Diffusion 1.5 edit, a face recogniser (ArcFace) checked whether
the AI output was still the same person. The faces themselves are not shown or kept, so this is a
chart of the measured result rather than pictures:

![Share of AI outputs still recognised as the same person, unprotected vs cloaked vs cloaked then JPEG](docs/assets/charts/cloak_faces.png)

- **Light edits (0.3):** the person survives whether or not the photo was cloaked.
- **Medium edits (0.5):** the only place it works: 70% → 23%. One JPEG-75 save of the protected
  photo brings it back to 53%, so about a third of the effect is left.
- **Heavy edits (0.7):** Stable Diffusion loses the person on its own, cloak or not.
- A stronger cloak aimed at the whole SD pipeline and trained through JPEG and resizing
  ([PR #6](https://github.com/NeelakshSaxena/Mist/pull/6)) was 0.01 ArcFace cosine better after JPEG,
  weaker without it, and 30× slower. It stays an experiment.

### AI lineage, step by step

AI lineage answers one question about an AI image you find online: *which of my registered photos
was it made from?* `python -m scripts.lineage_walkthrough` shows the whole flow on a CPU in about
6 seconds. It registers six sample photos, makes an AI-style copy of the coffee photo, and traces
four images. The copy is a **CPU stand-in** for img2img (OpenCV stylisation plus a colour shift),
so the example runs anywhere; real Stable Diffusion copies are in the next section.

![Registered coffee photo; its AI-style copy stamped (proven), the same copy unstamped (likely), and an unregistered photo (not found)](docs/assets/lineage/walkthrough.jpg)

**1. Register the photo.** `pipeline.protect()` watermarks it and writes a signed record.

**2. Record the AI copy where it is made.** The app or model wrapper that generates the copy calls
`lineage.record_derivative()`. That writes a second signed record pointing back at the photo, and
stamps the copy with its own ID (about 39 dB PSNR, so not visible):

```text
image_id:      888609312596
derived_from:  337297372748          <- the coffee photo
model:         stand-in img2img
prompt_sha256: 23cfdd4d...6518d0f2a  <- a hash, so the prompt itself is not stored
signature:     3140fe5a2b10ce70...   (64 bytes, Ed25519)
```

**3. Trace whatever turns up.** Each copy below was resized to 80% and saved as JPEG 75 first, as a
social site would. These are the real answers from `lineage.trace()`:

| Image found online | Answer | Route | Why |
|---|---|---|---|
| A. AI copy, stamped at creation | **proven**: coffee photo, chain `888609312596 → 337297372748` | stamp | the stamp read with your key, and a signed record links it to the photo; false-accept bound 4.8 × 10⁻⁶ |
| B. Same AI copy, never recorded | **likely**: coffee photo | pHash | coffee's hash led the other five photos by 26 of 256 bits, just over the 25-bit cut-off. Evidence, not proof |
| C. A photo Mist never saw | **not found** | none | no mark, and no registered photo close enough (best lead 0.047) |
| D. The coffee photo itself | **verified** (`pipeline.verify`) | watermark | mark read, record signed, picture matches the record (fingerprint distance 4 of 256 bits) |

The full printed output is in [`walkthrough.txt`](docs/assets/lineage/walkthrough.txt). Image IDs
change on every run because the keys are new each time.

What this shows, and what it does not:

- **Proof needs the stamp.** Only route A is proof, and only because the generator recorded the copy.
  Mist cannot stamp images that other people's AI tools make.
- **Without a stamp it is a similarity guess.** Case B only just cleared the cut-off. On real Stable
  Diffusion 1.5 copies the pHash route linked 47 of 360 at strength 0.7 and 1 of 360 at 0.9 (see
  [Results](#results)).
- **A no is not proof of innocence.** "Not found" means no registered photo was close enough. The
  image could still be a heavy edit of one of yours.

### Tracing an AI copy back to the photo it came from

Each figure below takes one sample photo, registered among 500 photos, and makes AI copies of it
with img2img (prompt "an oil painting, impressionist style"), every copy shared as JPEG 75. Top row:
the copies. Bottom row: what Mist answers for each one, and which route found it:

- **stamp:** the tool that made the copy recorded and stamped it (`lineage.record_derivative`),
  so `trace()` reads the stamp and follows a signed record back to the photo. That is proof.
- **pHash:** no stamp; `trace()` links it by perceptual hash when one photo clearly leads the rest.
  Evidence, not proof.
- **inversion:** no stamp; the image is run backwards through Stable Diffusion 1.5 (DDIM inversion)
  and compared with every registered photo (the heavy-edit tracer from PR #8). Evidence, not proof,
  and **not in `trace()` yet**.

![Coffee photo: stamped and unstamped AI copies at strength 0.3 to 0.9, and what Mist traced each one to](docs/assets/lineage/lineage_coffee.jpg)

More: [cat](docs/assets/lineage/lineage_chelsea.jpg), [rocket](docs/assets/lineage/lineage_rocket.jpg),
every score in [`lineage_examples.json`](docs/assets/lineage/lineage_examples.json). Across the three photos:

| AI copy (JPEG 75) | coffee | cat | rocket |
|---|---|---|---|
| SD 1.5 0.5, stamped | proven | proven | proven |
| SD 1.5 0.3, no stamp | pHash | pHash | pHash |
| SD 1.5 0.5, no stamp | pHash | pHash | pHash |
| SD 1.5 0.7, no stamp | pHash | pHash | pHash |
| SD 1.5 0.9, no stamp | inversion only | inversion only | inversion only |
| SDXL-Turbo 0.7, no stamp | not found (ranked 1st, below cut-off) | not found (ranked 1st, below cut-off) | not found |

No copy was traced to the wrong photo. **These three photos are easier than average:** pHash traced
all three at strength 0.7, where on 360 measured copies it traces about 15% (see the lineage chart in Results). Read the
figures as a picture of how each route works, and the [Results](#results) for how often it works.
Rendered on one Modal L4 in 11 minutes (about $0.15).

### Closed models: guessing the original does not help

For models whose weights are not public (ChatGPT, Nano Banana), inversion is impossible. The test
tried to rebuild the original with open tools instead ("undo" with InstructPix2Pix, or caption +
depth redraw) and look the rebuild up. The rebuilds keep the layout but invent the content, so they
do not help tracing ([CLOSED_MODELS.md](docs/CLOSED_MODELS.md)):

![Registered photo, SDXL-Turbo edit, "undo" rebuild and caption + depth rebuild for four sample photos](docs/assets/closed-model/rebuild_sdxl-turbo_07_oil.jpg)

All figures are regenerated by `python -m scripts.make_doc_examples` (CPU, a few seconds),
`modal run scripts/modal_doc_examples.py` (GPU, AI edits), `modal run scripts/modal_lineage_examples.py`
(GPU, lineage figures) and `python scripts/make_doc_charts.py` (charts, from the reports' numbers).

---

## Results

### Watermark under ordinary edits

48 real-photo crops at strength 4, mean PSNR 42.2 dB, **0 of 48 false positives** on unmarked
images. TPR = the correct ID was read and verified.
Run: `python -m scripts.bench_v2` ([details](docs/MIST2.md)).

| Edit | TPR | Edit | TPR |
|---|---|---|---|
| none | 100% | resize 0.5× / 0.75× / 1.5× | 100% |
| JPEG 90 / 75 / 50 | 100% | brightness +20%, contrast −20%, gamma | 100% |
| JPEG 30 | 92% | screenshot simulation | 100% |
| WebP 60 | 75% | social re-share simulation (70% + JPEG 70 + sharpen) | 96% |
| blur σ 1.0 / 1.5 | 100% / 96% | noise σ 4 / 8 | 100% |
| crop or rotate, direct read | 0% | handled by the finder (below) | |

### Finder (registry + fingerprint + alignment)

18 images per edit.

| Edit | Found and proven |
|---|---|
| JPEG 50, screenshot, mirror, crop 20%, rotate 15° | 18 / 18 each |
| social re-share | 18 / 18 |
| crop 20% + rotate 5° + resize 0.6 | **1 / 18** (known gap) |

### End to end: protect, share, trace (10 Dec 2026)

The tests above check one edit at a time. This one does what a user would: protect 100 fresh photos,
copy each 21 ways, and trace every copy with `lineage.trace()` on `main` with its defaults, in a
500-photo and a 5,000-photo registry. 2,000 photos that were never registered count wrong matches.
Report: [docs/results/2026-12-10-e2e.md](docs/results/2026-12-10-e2e.md)
([PR #10](https://github.com/NeelakshSaxena/Mist/pull/10), test code not merged yet).

| Copy (100 photos each, 500-photo registry) | Proven | Linked by fingerprint | Missed |
|---|---|---|---|
| as is, social 1080 px + JPEG 80, filter, grayscale, brightness, hue, caption, mirror | 100 | 0 | 0 |
| messenger 0.75× + JPEG 60 / re-shared 3 times | 93 / 97 | 7 / 3 | 0 |
| centre crop 10% / 50% | 99 / 75 | 1 / 25 | 0 |
| mirror + crop + filter + JPEG 70 | 74 | 19 | 7 |
| rotate 5° | 45 | 3 | 52 |
| **phone screenshot** (photo scaled inside app bars) | 0 | 0 | **100** |
| **25% crop from one corner** | 0 | 0 | **100** |
| SD 1.5 img2img 0.3 / 0.5 / 0.7 | 0 | 94 / 73 / 11 | 6 / 27 / 89 |
| SDXL-Turbo img2img 0.5 / 0.7 | 0 | 12 / 0 | 88 / 100 |

- **No copy was ever traced to the wrong photo**, and no unrelated photo was ever "proven".
  Unrelated photos were linked by fingerprint 1 time in 4,000 queries (500 registered) and 2 in 4,000
  (5,000 registered).
- **A 10× larger registry** cost some AI-edit links (SD 1.5 at 0.5: 73 → 63) and made `trace()`
  6.5× slower (0.5 s → 3.3 s per image; opening the registry file 1 s → 47 s).

### Against real AI editing (Stable Diffusion 1.5 img2img, strength 0.5)

8 Unsplash photos on a Modal L4, 4 December 2026. Full reports:
[baseline](docs/results/2026-12-04-sd15-baseline.md) and
[after the purification-robust cloak](docs/results/2026-12-04-sd15-eot.md).
Eight images is a smoke test; differences of a few points are noise.

| Question | Result |
|---|---|
| Does the watermark survive img2img @ 0.5? | **No.** 0% verified, as expected for any pixel watermark. At strength 0.3 it was also lost on all 3 README photos; a 30-image run at 0.3 is still to do. |
| Can the finder still link the AI output to the registry? | **Watermark only: 62.5%** linked (by fingerprint, not proven). **Cloaked: 0–25%.** |
| Does the cloak disrupt SD on a pristine file? | Yes. SSIM drop 0.16 (ε = 4/255) to 0.19 (ε = 6/255) against the original. |
| Does that survive one JPEG-75 re-save? | Barely. About half the effect remains (46–53%). A light blur or 0.5× resize leaves 20–30%. |
| Is the cloak invisible? | Not by our bar. PSNR 38 dB is fine, but SSIM 0.95 misses the 0.96 target. |

What this means: the cloak is a speed bump on clean files, not protection, and it actively hurts
tracing because it pushes the AI output away from the registered fingerprint. That is why Mist
now puts tracing first and leaves the cloak off unless you ask for it.

### How much the shield works: faces (10 Dec 2026)

30 people from LFW (a public research set of news photos), each photo protected with the cloak
(ε = 4/255) and watermark, then edited by SD 1.5 img2img with "a portrait photo of a person".
ArcFace compares the AI output with a *different* photo of the same person; "same person" is set at a
1% false-match rate. Δ is paired against the unprotected photo, with a 95% bootstrap interval.
Report: [docs/results/2026-12-10-face-recreation.md](docs/results/2026-12-10-face-recreation.md)
([PR #5](https://github.com/NeelakshSaxena/Mist/pull/5), test code not merged yet). Chart in
[Examples](#how-much-the-shield-cloak-works-on-faces).

| img2img strength | Unprotected: still the same person | Cloaked | Δ | Cloaked, then one JPEG-75 save | Δ |
|---|---|---|---|---|---|
| 0.3 | 100% | 97% | −3 [−10, 0] | 97% | −3 [−10, 0] |
| 0.5 | 70% | **23%** | **−47 [−63, −30]** | 53% | −17 [−33, 0] |
| 0.7 | 7% | 3% | −3 [−17, +7] | 0% | −7 [−17, 0] |
| LoRA trained on 6 photos (3 people) | 62% | 42% | | 54% | |

- The protected photo itself is still recognised by face recognition (100%): the cloak does not hide
  who is in it, it only disturbs what Stable Diffusion makes from it.
- The LoRA test (teaching SD a face) used 3 people and 24 images per condition: far too small to count.
- **Stronger cloak** ([PR #6](https://github.com/NeelakshSaxena/Mist/pull/6),
  [report](docs/results/2026-12-10-face-recreation-pipeline-cloak.md)): attacking the whole SD 1.5
  pipeline and training through JPEG, resize and noise, at the same ε. At 0.5 after JPEG: 40% same
  person vs 43% for the current cloak (cosine −0.011, CI −0.020 to −0.003, real but small). Without
  JPEG it is weaker (40% vs 30%); after a 0.6× resize it ties (43% vs 43%). 99 s of GPU per photo
  against a few seconds. Kept as an experiment.
- Limits: one model (SD 1.5), one prompt, one recogniser; LFW photos are 250 px, upscaled.
  Repeat runs of the same condition differed by up to 10 points (random key, GPU non-determinism),
  so treat smaller gaps between runs as noise.

**Verdict on the shield:** it slows Stable Diffusion 1.5 down on medium edits of an untouched file.
It does not stop light edits, it is not needed against heavy ones, it has not been tested on any
other model, and an attacker who saves the photo once as JPEG removes about two thirds of it.

---

### AI lineage: which registered photo did this AI image come from? (10 Dec 2026)

60 registered photos hidden among 500 registered originals, each run through Stable Diffusion img2img,
then shared as is, as JPEG 75, or cropped, shrunk and re-saved. Full report:
[docs/results/2026-12-10-ai-lineage.md](docs/results/2026-12-10-ai-lineage.md).

| How the AI image was made | Stamped by the generator (Route A) | No stamp, fingerprint only (Route B) |
|---|---|---|
| SD 1.5 img2img, any strength, shared as is or JPEG 75 | **60/60 proven** | — |
| Same, then cropped + shrunk + JPEG | 10 proven + 50 by fingerprint, 0 wrong | — |
| Stamped output run through img2img again at 0.3 | 0 proven, 60/60 by fingerprint, 0 wrong | — |
| SD 1.5 @ 0.3, no stamp | — | 59/60 |
| SD 1.5 @ 0.5, no stamp | — | 52–54/60 (37–47 after re-share) |
| SD 1.5 @ 0.7, no stamp | — | 12–17/60 |
| SDXL-Turbo @ 0.5, no stamp | — | 21–24/60 |

Route B uses the existing perceptual hash and links only when the best original leads the runner-up
by at least 25 of 256 bits; it beat CLIP and DINOv2 embeddings here. The table above used the first
cut-off, 17 bits, which was set after seeing its 160 negatives. Re-measured on 4,000 fresh unrelated
photos (cut-off chosen on 2,000, false links counted on 2,000 others), 25 bits gave 2 false links in
4,000 test queries where 17 gave 6. The price is fewer links after medium edits: SD 1.5 at strength
0.5 links 230 of 360 instead of 271, and at 0.3 311 instead of 335; untouched re-shares still link
180 of 180. Report: [docs/results/2026-12-10-phash-cutoff.md](docs/results/2026-12-10-phash-cutoff.md).

**Heavy AI edits (10 Dec 2026, experimental).** Running the AI image backwards through Stable
Diffusion (DDIM inversion) and fusing it with colour layout traces much heavier edits, but only when
the tracer has the model that made the edit. On fresh photos, with the cut-off set on 1,000 unrelated
queries and checked on 4,000 others (4 false links, about 1 in 1,000):

| No stamp, linked out of 360 | strength 0.7 | strength 0.9 |
|---|---|---|
| SD 1.5 edit, today's pHash | 47 | 1 |
| SD 1.5 edit, inversion + colour layout | **348** | **237** |
| SDXL-Turbo edit, inversion with SD 1.5 + colour layout | 29 | 0 |

Reports: [pilot](docs/results/2026-12-10-ai-lineage-heavy-pilot.md),
[fresh test set](docs/results/2026-12-10-ai-lineage-heavy-full.md). Not wired into `trace()` yet.

What this does not do: it needs the generating model's weights (closed models cannot be inverted),
it costs about 0.6 s of GPU per query, and at 1 false link in 1,000 a match is "likely made from",
not proof (the goal is under 1 in 100,000). After a heavy edit plus crop, resize and re-save it
traced only 5–7 of 60 at strength 0.9. The same test showed the 17-bit pHash default in
`trace()` was too loose; it has since been re-measured and raised to 25 bits (Route B above).

**SDXL inversion (10 Dec 2026, experimental).** SDXL has its own VAE and UNet, so SD 1.5 inversion
barely traces its edits. Inverting through SDXL too (the SDXL 1.0 base UNet, best of both per photo,
named `family_max_b` before the run) on the held-out half of the sources, 180 queries per column:

| No stamp, linked out of 180 | SD 1.5 0.7 | SD 1.5 0.9 | SDXL-Turbo 0.7 | SDXL-Turbo 0.9 | False links |
|---|---|---|---|---|---|
| pHash (own cut-off in this test) | 43 | 5 | 6 | 0 | 11 / 1,800 |
| SD 1.5 inversion + colour layout | 177 | 121 | 24 | 0 | 1 / 1,800 |
| SD 1.5 + SDXL inversion | 172 | 111 | **83** | 0 | **0 / 1,800** |

SDXL edits at 0.7 go from about 1 in 7 to almost 1 in 2; at 0.9 they are still not traced, and the
heaviest SD 1.5 edits lose a little. Adds about 2 s of GPU and 5 GB of weights per tracer. Report:
[docs/results/2026-12-10-ai-lineage-sdxl.md](docs/results/2026-12-10-ai-lineage-sdxl.md)
([PR #11](https://github.com/NeelakshSaxena/Mist/pull/11), not merged, not in `trace()`).

**Closed models (ChatGPT, Nano Banana).** Their weights are private, so nothing can be inverted.
Their C2PA labels say which company's AI touched an image, but nothing read shows them naming the
photo that was uploaded, and a screenshot strips them. Rebuilding the original with open tools did
not help (25 of 1,440 edits linked on its own; adding it to the best tracer made it worse). Using
SDXL-Turbo as a stand-in for a closed model, about 1 in 5 edits at 0.7 is traced and almost none at
0.9. Details: [docs/CLOSED_MODELS.md](docs/CLOSED_MODELS.md).

All lineage results in one chart (stamped copies are not shown: they are proven 60/60 at every strength):

![Share of unstamped AI copies traced back, by img2img strength and tracer](docs/assets/charts/lineage_by_strength.png)

**Why the end-to-end test lost most heavy edits that the heavy-edit test traced.** They measure
different tracers. The end-to-end test calls `trace()` on `main`, which has only the stamp and the
perceptual hash; the inversion tracer is a separate evaluation and is not wired into `trace()`.
pHash alone agrees across all three tests at SD 1.5 strength 0.7: 13% (heavy test), 15% (pHash
cut-off test) and 11% (end to end). So the gap is the missing inversion route, not a bug.

## What works today

**Works and is tested**

- Invisible watermark at 41–44 dB PSNR that survives JPEG down to quality 50 (92% at 30),
  resizing, blur, noise, brightness and contrast changes, screenshots and social-media style
  re-encoding.
- Keyed verification with a stated false-accept bound and 0 false positives on the benchmark.
- Signed, hash-chained registry with a Merkle root ready for public timestamping.
- Finder that traces mirrored, cropped (20%) and rotated (15°) copies through fingerprint +
  alignment.
- End to end on 100 fresh photos: shared, recompressed, filtered, grey, captioned, mirrored and
  centre-cropped copies traced 93–100%, almost all proven; no copy traced to the wrong photo.
- CLI (`init`, `protect`, `verify`, `find`, `audit`) and a Python API.
- AI lineage prototype ([`src/mist2/lineage.py`](src/mist2/lineage.py)): a generator wrapper that
  stamps and records each output, and a fingerprint fallback when the stamp is gone.
- A reproducible AI-protection evaluation on a rented GPU
  ([`scripts/eval_ai_protection.py`](scripts/eval_ai_protection.py),
  [`scripts/modal_eval.py`](scripts/modal_eval.py), GitHub Actions workflow).

**Does not work yet**

- Surviving real AI regeneration: the watermark is gone after SD img2img at strength 0.5, and on
  the three README photos already at 0.3.
  Published work shows any pixel-level watermark can be removed this way (Zhao et al., NeurIPS 2024).
- The cloak as protection: on 30 faces it only helps at medium edits (70% → 23% recognisable),
  one JPEG save brings it back to 53%, it is untested beyond SD 1.5, and it breaks tracing. A
  stronger pipeline cloak gained 0.01 cosine at 30× the cost.
- Phone screenshots (photo scaled inside app bars) and 25% corner crops: missed every time end to
  end. A 5° rotation: missed about half the time.
- Crop + rotate + resize combined, heavy perspective, and redrawn copies.
- Small images (under about 300 px) need a higher strength and lose quality.
- Finding copies on the open web: the finder checks candidates you give it; Mist has no crawler.
- AI lineage without the generator's cooperation fades at img2img strength 0.7 and above in
  `trace()`. DDIM inversion recovers most heavy edits only when the tracer has the generating model's
  weights (SD 1.5; SDXL at 0.7 about half), it is not in `trace()` yet, nothing traces SDXL at 0.9,
  and closed models (ChatGPT, Nano Banana) cannot be inverted; rebuilding their original did not
  help. Measured false links: about 1 in 1,000 to 1 in 2,000 queries with 500 registered photos.
- A large registry: at 5,000 photos `trace()` takes 3.3 s per image and opening the registry 47 s.

Reading the mark needs the secret embed key; the registry record is the public proof.

---

## Timeline

| When | Milestone |
|---|---|
| Nov 2025 | Project starts as *Image Defender*, renamed **Mist**. |
| Mar 2026 | **v1 engine**: DCT coefficient-difference watermark with Reed-Solomon ECC and an Ed25519-signed 1184-bit payload. Phase 1 benchmark: 40.3 dB PSNR, 99% detection after JPEG 30; false-positive rate fixed after it first measured 78%. |
| Apr 2026 | Phase 4: Reed-Solomon shards with spatial synchronisation. |
| Jun 2026 | Phase 5: geometric synchronisation (Fourier–Mellin + sync template) and a validation harness. ROC AUC reached 0.92, but rotation and scale recovery missed their targets at 5–80 s per image. |
| 3 Dec 2026 | **Mist v2** ([PR #1](https://github.com/NeelakshSaxena/Mist/pull/1)): 96-bit spread-spectrum watermark, signed registry, fingerprint finder with alignment, optional cloak, and the AI-protection evaluation. |
| 4 Dec 2026 | First real Stable Diffusion results on a Modal GPU; purification-robust cloak ([PR #2](https://github.com/NeelakshSaxena/Mist/pull/2)); roadmap re-centred on tracing, AI lineage proposed ([PR #3](https://github.com/NeelakshSaxena/Mist/pull/3)). |
| 5 Dec 2026 | This README, example figures and the scripts that make them. |
| 10 Dec 2026 | AI lineage prototype with a 60-photo Stable Diffusion evaluation ([PR #7](https://github.com/NeelakshSaxena/Mist/pull/7)); heavy-edit tracing by DDIM inversion ([PR #8](https://github.com/NeelakshSaxena/Mist/pull/8)); `trace()` cut-off re-measured and raised to 25 bits ([PR #9](https://github.com/NeelakshSaxena/Mist/pull/9)). Under review: face-recreation test of the cloak ([PR #5](https://github.com/NeelakshSaxena/Mist/pull/5)), stronger pipeline cloak ([PR #6](https://github.com/NeelakshSaxena/Mist/pull/6)), end-to-end trace test ([PR #10](https://github.com/NeelakshSaxena/Mist/pull/10)), closed models and SDXL inversion ([PR #11](https://github.com/NeelakshSaxena/Mist/pull/11)). All results documented with example figures. |

---

## Roadmap

Tracing comes first; the cloak stays optional. Details and exit criteria are in
[docs/MIST2.md](docs/MIST2.md#how-to-proceed).

1. **Measure where the watermark breaks under AI edits.** Run img2img at strengths 0.1–0.5 on 30+
   images. Target: 90% verified at strength 0.3; the first three photos all failed at 0.3, so
   expect this step to need the next part. If it falls short, layer a learned watermark
   (for example TrustMark, MIT licence) under the same ID, MAC and registry.
2. **Make "find it anywhere" real.** Add SSCD or DINOv2 embeddings and a FAISS index for
   cropped and edited copies (for AI-edited images the perceptual hash beat DINOv2 and CLIP,
   so keep it alongside), feed the finder from a licensed reverse-image-search source or Common Crawl,
   anchor the Merkle root daily with OpenTimestamps, and measure recall against thousands of
   distractors. Target: 90% recall at under 1 false link per 100,000 candidates.
3. **AI lineage (prototype, 10 Dec 2026).** The first milestone below is built and measured, and the
   fallback's false-link rate is now measured on 2,000 fresh photos (heavy-edit test); next is wiring an
   inversion route per open model into `trace()` (SD 1.5 and SDXL measured), a C2PA manifest, and the
   screenshot and corner-crop gaps found end to end. When a model generates a new image from your photo, stamp the
   output with your photo's registry ID and store a signed source → output record, so an AI image
   can be traced back to the photo it came from. This needs whoever runs the generation to stamp
   it (the provider, or a wrapper around the API you control) and can be paired with a C2PA
   "ingredient" manifest. Because stamps can be stripped, fingerprint matching stays as the
   fallback ("likely derived from #X", evidence rather than proof). First milestone: a wrapper
   that generates, stamps and records, plus a test that recovers the source after JPEG + resize.
4. **Cloak, only if it earns it.** Explicit `cloak=False` default in the API, then a UNet-level or
   multi-encoder objective with a perceptual (LPIPS) budget. It will not be called protection
   until it keeps at least half its effect after purification on 30+ images, on SD 1.5 and SDXL.
   Measured 10 Dec on 30 faces: it keeps about a third after one JPEG save (fails), and the
   UNet-level pipeline cloak did not change that (PR #6).

---

## Repository layout

```
src/mist2/            current engine
  watermark.py        spread-spectrum watermark, keyed MAC, Reed-Solomon
  pipeline.py         protect() with self-calibration, verify()
  registry.py         signed, hash-chained SQLite registry, Merkle root
  lineage.py          AI lineage: stamp + record derivatives, trace() back to the source
  fingerprint.py      256-bit perceptual hash + crop/rotation views
  finder.py, align.py two-route copy finder, SIFT + RANSAC alignment
  cloak.py            optional anti-AI perturbation (needs torch + diffusers)
  cli.py              command line
scripts/
  bench_v2.py               watermark benchmark
  eval_ai_protection.py     AI-protection evaluation (real SD or a dry run)
  modal_eval.py             the same evaluation on a Modal GPU
  eval_lineage.py           AI lineage evaluation
  modal_lineage_eval.py     the same on a Modal GPU
  eval_lineage_heavy.py     lineage after heavy AI edits (inversion, colour layout, fusions)
  modal_lineage_heavy.py    the same on Modal GPUs (pilot / full phases)
  make_doc_examples.py      README figures (CPU)
  modal_doc_examples.py     README AI figure (Modal GPU)
  modal_lineage_examples.py README lineage figures (Modal GPU)
  make_doc_charts.py        README charts from the reports' numbers
tests/                test_mist2.py, test_lineage.py, test_cloak_eot.py (+ v1 tests)
docs/
  MIST2.md            design, full results, decision table, next steps
  results/            every test's report + raw JSON; results/README.md lists them all
  CLOSED_MODELS.md    C2PA and tracing edits from closed models
  assets/             example figures and charts
  V1_ENGINE.md        the archived v1 README
src/core/             v1 engine (archived, not developed)
```

More in [docs/README.md](docs/README.md).

---

## Licence and credits

**Licence.** The repository has no licence file yet, so default copyright applies: the code is
public to read but not licensed for reuse.

**Example photos** (all from the scikit-image sample data, see
[docs/assets/CREDITS.md](docs/assets/CREDITS.md)):

- *Coffee cup*: Rachel Michetti, courtesy of Pikolo Espresso Bar, CC0.
- *Chelsea the cat*: Stefan van der Walt, CC0.
- *Falcon 9 launch with DSCOVR*: SpaceX, public domain.

The SD 1.5 evaluation used Unsplash Lite photos under its research terms; those photos and their
output grids are not redistributed here.

**Prior work this builds on.** PhotoGuard (Salman et al., 2023), Mist / anti-style-mimicry
perturbations (Liang et al., 2023), work showing such perturbations can be purified (Hönig et
al., ICLR 2025; LightShed, USENIX Security 2025) and that pixel watermarks can be removed by
regeneration (Zhao et al., NeurIPS 2024).

**Name.** An unrelated anti-style-mimicry tool by psyker-team is also called Mist. This project is
not affiliated with it.
