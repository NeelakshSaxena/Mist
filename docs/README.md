# Mist documentation

Start with the main [README](../README.md). This folder holds the detail behind it.

## Current engine (Mist v2, `src/mist2/`)

| Page | What it covers |
|---|---|
| [MIST2.md](MIST2.md) | Design, what v1 got wrong and how v2 fixes it, the benchmark, the AI-protection evaluation and how to run it, measured Stable Diffusion results, the direction after them (tracing first), AI lineage as built and measured, and the step-by-step plan with exit criteria. |
| [results/2026-12-04-sd15-baseline.md](results/2026-12-04-sd15-baseline.md) | First real SD 1.5 img2img run (8 photos, Modal L4). |
| [results/2026-12-04-sd15-eot.md](results/2026-12-04-sd15-eot.md) | The same run after the purification-robust cloak. |
| [results/README.md](results/README.md) | **Every test on one page:** what was asked, sample size, headline numbers, report, raw JSON and pull request for each run, and why two of them seem to disagree. |
| [CLOSED_MODELS.md](CLOSED_MODELS.md) | Whether ChatGPT and Nano Banana labels name the source photo, the "rebuild the original" test, and SDXL inversion. |
| [results/2026-12-10-ai-lineage.md](results/2026-12-10-ai-lineage.md) | AI lineage: 60 photos among 500 originals through SD 1.5 and SDXL-Turbo img2img; stamp vs pHash, CLIP and DINOv2 fallbacks, false links on 160 unrelated photos, and what the numbers mean. The `.json` beside it holds every query's top 3. |
| [results/2026-12-10-ai-lineage-heavy-full.md](results/2026-12-10-ai-lineage-heavy-full.md), [-sdxl](results/2026-12-10-ai-lineage-sdxl.md), [-closed](results/2026-12-10-ai-lineage-closed.md), [phash-cutoff](results/2026-12-10-phash-cutoff.md) | Heavy AI edits (DDIM inversion), SDXL inversion, closed-model stand-ins, and the `trace()` cut-off. |
| [results/2026-12-10-e2e.md](results/2026-12-10-e2e.md) | End to end: protect 100 photos, copy them 21 ways, trace with `trace()`; 500 vs 5,000 registered. |
| [results/2026-12-10-face-recreation.md](results/2026-12-10-face-recreation.md), [-pipeline-cloak](results/2026-12-10-face-recreation-pipeline-cloak.md) | How much the cloak stops SD 1.5 recreating a face (30 people), and the stronger pipeline cloak. |
| [assets/CREDITS.md](assets/CREDITS.md) | Sources and licences of the example photos, and how the figures are made. |

## Archived: v1 engine (`src/core/`, March to June 2026)

Kept for history; not developed any more.

| Page | What it covers |
|---|---|
| [V1_ENGINE.md](V1_ENGINE.md) | The README as it stood before v2. |
| [SPEC_v1.md](SPEC_v1.md) | v1 threat model and specification (Phase 0). |
| [PHASES.md](PHASES.md) | The original phased roadmap. |
| [PHASE1_DESIGN.md](PHASE1_DESIGN.md), [PHASE1_BENCHMARK_RESULTS.md](PHASE1_BENCHMARK_RESULTS.md) | DCT engine design and its first benchmark. |
| [PHASE4_DESIGN.md](PHASE4_DESIGN.md) | Spatial-attack resistance design. |
| [implementation_plan (phase5).md](<implementation_plan (phase5).md>), [fix_phase5.md](fix_phase5.md), [newPhase5.md](newPhase5.md), [phase5Fix/](phase5Fix/) | Phase 5 geometric-synchronisation work notes. |
