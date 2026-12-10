# Tracing images edited by closed models (Nano Banana, ChatGPT)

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
