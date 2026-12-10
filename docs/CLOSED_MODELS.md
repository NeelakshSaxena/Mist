# Tracing images edited by closed models (Nano Banana, ChatGPT)

> The scripts named below live on branch `lineage/closed-models`
> ([PR #11](https://github.com/NeelakshSaxena/Mist/pull/11), not merged yet). This page and its
> reports were copied to `main` so the results are documented; the code is still under review.

*10 Dec 2026.* Mist's strongest tracer for heavy AI edits runs the image backwards through the
model that made it (DDIM inversion). Google and OpenAI do not release their image models, so
that route is closed for Nano Banana (Gemini image) and ChatGPT images. This note covers the two
other ways in: what their provenance labels say, and a "rebuild the original" workaround.

## 1. Do their labels name the photo an edit was made from?

Short answer: **no evidence that they do, and OpenAI's own wording points against it.**

| | ChatGPT / OpenAI API | Gemini app / Nano Banana |
|---|---|---|
| C2PA (Content Credentials) | Yes, on generated images | Yes on Nano Banana Pro (Gemini app, Vertex AI, Google Ads) since 20 Nov 2025 |
| Invisible watermark | SynthID, per OpenAI's help article | SynthID |
| Who can check the watermark | Anyone, at openai.com/verify | Anyone, by asking the Gemini app "Was this created with Google AI?" |
| What a check tells you | "made or processed by OpenAI" | "made or edited by Google AI" |
| Records the uploaded input photo? | Not stated; see below | Not stated |

What was read (all on 10 Dec 2026):

- **OpenAI help article** "Provenance signals in content processed by OpenAI tools"
  (help.openai.com, article 8912793): images from ChatGPT or the API carry both C2PA and
  SynthID. It says the signals record "which tool created or processed it and when" and that they
  "do not include details about the user, organization, or prompt". It also says metadata "can be
  lost through everyday actions, such as taking a screenshot or converting a file". Nothing about
  recording input images.
- **A public c2patool dump of a ChatGPT-modified image** (an issue in the keanuapp-weblite project
  on GitLab, a third party): the GPT-4o manifest has `"ingredients": []`; the outer manifest's only
  ingredient is the earlier ChatGPT manifest (`componentOf`), not the photo the user uploaded.
- **OpenAI community forum (June 2026)**: a user reports that images uploaded into ChatGPT are
  stripped to their pixel data (PNG IHDR / IDAT / IEND chunks only), so any C2PA record on the
  input is removed on upload.
- **Google's announcement** (blog.google, 20 Nov 2025): Nano Banana Pro images carry C2PA; the
  Gemini app checks SynthID. Nothing about recording the input image. Google's Vertex AI
  "Content Credentials" page says the credentials are signed by Google LLC and indicate that the
  image was AI-generated.

What C2PA itself allows: a manifest *can* list each input as an **ingredient** with its hash and
an optional thumbnail, so a tool that wanted to could name the source photo. Mist could then
match that hash or thumbnail against its registry directly. Nothing read today shows OpenAI or
Google filling that in for user uploads.

What was **not** verified: no real Nano Banana edit or ChatGPT edit was inspected with c2patool
for this note (that needs a sample file made through their apps; their paid APIs were not used).
The C2PA reader is ready (`pip install c2pa-python`); one real edited file from each app, saved
straight from the app, would settle it in a minute.

What this means for Mist:

- The labels prove *which company's AI* touched an image, which is useful as supporting evidence
  next to a Mist match, but they do not point back to the owner's photo.
- A screenshot or re-upload strips C2PA. SynthID survives more, but only the vendor can read it.
- Item (b) in docs/MIST2.md Step 4b (Mist writing its *own* C2PA manifest with the source as an
  ingredient) still makes sense for generators that cooperate.

## 2. Rebuild the original with open tools, then look it up

If the model cannot be run backwards, guess what the photo looked like *before* the edit with
open tools of the same kind, and look that guess up in the registry:

1. **Undo:** ask an open instruction editor (InstructPix2Pix) to "turn this into a realistic,
   natural photograph".
2. **Describe and redraw:** caption the edited image (BLIP), drop style words such as "oil
   painting", estimate its depth map (Depth-Anything-V2), and redraw a photo with that caption
   and depth (Stable Diffusion 1.5 + depth ControlNet).
3. **Structure only:** compare depth and edge layouts directly, with no generation.
4. Match each rebuild with Mist's existing features and fuse the scores.

The test stands in for the closed models with open ones that Mist never inverts (SDXL-Turbo and
SD-Turbo), so it is honest about what Mist would face. Code: `scripts/eval_lineage_closed.py`,
`scripts/modal_lineage_closed.py`; results: `docs/results/*-ai-lineage-closed.md`.

## 3. Results (Modal run, 10 Dec 2026)

Setup: 60 registered photos (in a 500-photo registry), each edited by SD-Turbo and SDXL-Turbo
at strength 0.7 and 0.9 (photo and oil-painting prompts, plain / JPEG 75 / re-shared), and 1,200
unrelated photos shared once AI-edited and once untouched. The fusion was chosen on sources 0-29
and is reported on sources 30-59 only; 300 unrelated photos set the cut-off and the other 900
count false links (1,800 test queries). Full tables: `docs/results/2026-12-10-ai-lineage-closed.md`.

Linked at the cut-off (true photo ranked #1 and above the threshold), test half, 180 queries per
column, with top-1 rank in brackets:

| method | SD-Turbo 0.7 | SD-Turbo 0.9 | SDXL-Turbo 0.7 | SDXL-Turbo 0.9 | linked of 720 | false links of 1,800 |
|---|---|---|---|---|---|---|
| pHash | 26 (90) | 1 (13) | 6 (20) | 0 (0) | 33 | 15 |
| Mist's current best (`adopt`) | 174 (180) | 112 (166) | 24 (102) | 0 (21) | 310 | 1 |
| chosen fusion (lab16 + inversion + edge32) | 175 (180) | 115 (163) | 37 (95) | 0 (14) | 327 | 3 |

What the rebuilds did (all 60 sources, 360 queries per column):

- "Undo" with InstructPix2Pix alone linked 10 of 1,440; caption + depth redraw alone linked 5;
  all rebuild features together 25. The best single rebuild feature (InstructPix2Pix latent)
  linked 208, almost all on the mildest SD-Turbo edits.
- Adding the rebuild features to `adopt` made it worse (460 linked vs 590), because they add
  noise that raises the cut-off.
- The automatic search never picked a rebuild feature; its small gain over `adopt` comes from
  the edge map plus inversion.
- SD-Turbo shares Stable Diffusion's VAE, so Mist's SD 1.5 inversion still partly works on it.
  SDXL-Turbo is the fairer stand-in for a closed model, and there nothing links more than about
  1 in 5 edits at strength 0.7, and almost none at 0.9.

Examples: [SDXL-Turbo 0.7, oil](assets/closed-model/rebuild_sdxl-turbo_07_oil.jpg) and
[SD-Turbo 0.9, oil](assets/closed-model/rebuild_sd-turbo_09_oil.jpg) show the registered photo,
the edit, the "undo" and the caption + depth redraw. The redraws keep layout but invent content
(the coffee cup becomes "a bowl of lemons", the rocket "a city with a tower"), so they show what
the edit *looks like as a photo*, not what the original was.

Verdict: rebuilding the original does not help tracing and should not go into `trace()`. Keep
the scripts as an experiment and the images as an illustration only. The edge-map feature gave
a small, uncertain gain (13 more links on SDXL-Turbo 0.7, 2 more false links) and could be
re-tested later on its own. The C2PA route needs one real edited file from each app to settle.

Cost: about $3.50 of Modal credit (smoke run $0.21, full run $3.31, about 264 GPU-minutes on an L4).

## 4. Open models with their own VAE: invert through SDXL too

Rebuilding the original failed, but SDXL's weights are open, so its edits can be run backwards
through SDXL itself, the way Mist already inverts through SD 1.5. `scripts/eval_lineage_sdxl.py`
adds DDIM inversion through SDXL-Turbo's UNet and through the SDXL 1.0 base UNet, compared with
the registry photos' SDXL latents. Same photos and seeds as the heavy test; SD 1.5 edits stay in
as a control. Full tables: `docs/results/2026-12-10-ai-lineage-sdxl.md`.

Test half (sources 30-59), 180 queries per column, linked with top-1 in brackets:

| method | SD 1.5 0.7 | SD 1.5 0.9 | SDXL-Turbo 0.7 | SDXL-Turbo 0.9 | linked of 720 | false links of 1,800 |
|---|---|---|---|---|---|---|
| pHash | 43 (113) | 5 (23) | 6 (20) | 0 (0) | 54 | 11 |
| `adopt` (SD 1.5 inversion only) | 177 (180) | 121 (173) | 24 (102) | 0 (21) | 322 | 1 |
| `family_max_b` (named before the run) | 172 (180) | 111 (172) | 83 (157) | 0 (20) | 366 | 0 |
| chosen on the dev half (`lab16 + inv + inv_hp + xlb_hp`) | 176 (179) | 129 (164) | 88 (137) | 0 (11) | 393 | 7 |

`family_max_b` scores every candidate twice, once with `adopt` and once with the same recipe
through the SDXL base UNet, and keeps the better of the two after standardising each.

- SDXL inversion more than triples the SDXL-Turbo edits linked at strength 0.7 (24 to 83 of
  180) with no false links in 1,800 test queries. On all 60 sources it is 31 to 172 of 360.
- It costs a little on the heaviest SD 1.5 edits (121 to 111 of 180 at strength 0.9).
- At strength 0.9 SDXL edits are still not traced: the right photo is on top in about 1 in 10,
  never confidently enough to link.
- The search's pick links more but with 7 false links, so `family_max_b` is the safer choice.
- Single SDXL features are strong on their own (inversion to t = 899 through the base UNet puts
  the right photo on top in 301 of 360 SDXL-Turbo 0.7 edits); combining them with SD 1.5 without
  diluting either is the open problem.

Cost: about $3.24 of Modal credit (smoke $0.22, full $3.02); SDXL inversion adds about 2
GPU-seconds per query on an L4 and needs the SDXL UNet and VAE (about 5 GB) next to SD 1.5.
