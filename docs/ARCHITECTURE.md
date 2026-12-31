# Architecture

```
                         ┌──────────────────────────── studio CLI (Typer, --json) ───────────────────────────┐
 agents / humans  ─────► │ doctor · models · comfy · run · flows · image · video · lipsync · audio · project │
                         │ benchmark · jobs · qc                                                             │
                         └──────────────┬─────────────────────────────┬──────────────────────┬──────────────┘
                                        │                             │                      │
                       ┌────────────────▼───────────┐   ┌─────────────▼──────────┐  ┌────────▼─────────────┐
                       │ jobs (SQLite WAL, durable) │   │ audio (studio venv)    │  │ edit (FFmpeg + OTIO) │
                       │ keys · cache · retries ·   │   │ BS-RoFormer stems      │  │ conform · cut/xfade  │
                       │ OOM fallbacks · recovery   │   │ beat_this · librosa    │  │ mux song · grade     │
                       └────────────────┬───────────┘   │ faster-whisper+stable-ts│  │ exports · EDL/XML   │
                                        │               └────────────────────────┘  └──────────────────────┘
                       ┌────────────────▼───────────┐
                       │ flows (versioned Python    │  wan22_i2v · infinitetalk · wan_animate2 · qwen_edit
                       │ graph builders + pydantic) │  ltx23 · seedvr2_upscale · interpolate
                       └────────────────┬───────────┘
                                        │ HTTP /prompt + WS progress, /free, /history
                       ┌────────────────▼───────────────────────────────────────────────┐
                       │ ComfyUI v0.47.0 (backends/ComfyUI/.venv: torch 2.14.1+cu130)   │
                       │ comfy-kitchen (int8/fp8/nvfp4 kernels) · comfy-aimdo DynamicVRAM│
                       │ KJNodes (SageAttention patch) · VideoHelperSuite               │
                       └────────────────┬───────────────────────────────────────────────┘
                                        │ extra_model_paths.yaml
                               models/ (shared weight store, ~165 GB, provenance in installed.json)
```

## Components → requirement map
| Requirement | Implementation |
|---|---|
| Reference image generator / editor | `qwen_edit` flow (0–3 refs) — `studio image generate|edit` |
| Main HQ video generator | `wan22_i2v` (profiles production/cinematic) |
| Fast preview generator | `wan22_i2v` profile `draft` (480p, 4 steps) — same model as finals → previews predict finals |
| Reference-conditioned video | keyframe (Qwen multi-ref) → I2V; `ltx23` with image strength; LTX IC-LoRA "ingredients" installed (template only) |
| Character animation / motion transfer | `wan_animate2` — `studio video animate` |
| Singing lip-sync | `infinitetalk` (N windows), alt `ltx23` with `audio=` — `studio lipsync generate` |
| First/last frame | `wan22_i2v` with `end_image` |
| Video extension | `studio video extend` (last frame → I2V → seamless concat) |
| Upscaling | `seedvr2_upscale` (3B / 7B, exact target res) |
| Frame interpolation | `interpolate` (RIFE 4.26 / FILM) |
| Music analysis | `studio audio analyze` → `music_analysis.json` |
| Stem separation | `studio audio separate` (BS-RoFormer SDR 12.97) |
| Automated editing | `studio project assemble|export` (studio.edit) |
| Model manager | `studio models list|install|verify` + `configs/models.yaml` |
| Job queue / checkpoints / recovery | `studio.jobs` + `studio project resume` |
| Benchmarks | `studio benchmark run <suite.yaml>` |

## Data contracts
- `configs/models.yaml` — every weight file (repo, path, dest, size, license, group).
- `configs/profiles.yaml` — DRAFT / PRODUCTION / CINEMATIC params per task.
- `<output>.json` sidecar — flow, version, params, seed, models, API graph + sha256, resources.
- `projects/<slug>/analysis/music_analysis.json` — schema `studio.music_analysis/v1`.
- `projects/<slug>/storyboard/storyboard.json` — validated by `studio.project.Storyboard` (scenes must tile the song exactly).
- `projects/<slug>/editing/selections.json` — approved/rejected takes with reasons (history kept).
- `projects/<slug>/.state/jobs.db` + `events.jsonl` — durable state and audit trail.

## Memory management between models
ComfyUI loads models on demand and keeps them in its RAM cache (96 GB); DynamicVRAM streams
weights that don't fit 16 GB. Before GPU work outside ComfyUI (separation, Whisper, beat_this) the
studio calls `POST /free` to unload ComfyUI models. On CUDA OOM the job runner frees VRAM and retries
with the flow's `oom_fallbacks` (tiled VAE decode, smaller temporal chunks, context windows).
