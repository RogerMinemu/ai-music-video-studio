# Troubleshooting

Start every diagnosis with `studio doctor` (add `--json` for agents). Logs: `logs/studio.jsonl`
(structured), `logs/comfyui.log` (backend), `projects/<slug>/.state/events.jsonl` (project audit).

| Symptom | Cause | Fix |
|---|---|---|
| `BackendUnavailable` | ComfyUI not running / crashed | `studio comfy start`; check tail of `logs/comfyui.log` |
| `WorkflowError: ComfyUI rejected graph` | invalid node input (often a model file name missing from a dropdown) | `studio models verify`; the error JSON names node + input |
| `MissingModel` | weights not installed | `studio models install <id>` (or `--group core`) |
| `OOM in node ...` (after 2 fallbacks) | resolution × frames too big for 16 GB | lower `frames` (split the shot), use 720p + SeedVR2 upscale instead of native 1080p, `tiled_decode=true` |
| Black / NaN frames | attention kernel issue | rerun with `-p sage=disabled`; report in benchmarks |
| Character drifts off-model | weak keyframe or prompt | regenerate keyframe with 1–2 strong refs (sheet + face close-up), restate identity anchors in the prompt, lower motion, shorter shot |
| 2D look turns 3D/photoreal | negative prompt / style words | keep `WAN_NEG_2D`; add "anime style, soft cel shading" to prompts |
| Lip-sync mushy | full mix used as audio, or music bleed | always pass the separated vocal stem cut to the shot (`cut_vocals`) |
| Colour drift on long lip-sync | InfiniteTalk > ~40 s | `max_windows` caps at 12 (~38 s); split the performance into shots |
| `uv sync` fails "file in use" | `studio.exe` running in another process (Windows lock) | stop the running studio process, or `uv pip install` the single package |
| Downloads fill the system drive | env not bootstrapped | always use `studio` (bootstraps) or `source scripts/env.sh` |
| Job stuck `running` after crash | process died mid-job | `studio project resume <slug>` (recovers `running` → `pending`) |
| `h3 is RESTRICTED and not enabled` | H3 is opt-in | read `docs/LICENSING.md`; set `allow_restricted_models: true` or use `wan` / `ltx` |
| A take must be regenerated | — | `studio jobs retry <key> --db projects/<slug>/.state/jobs.db` or bump the scene `seed` (new key, old take kept) |
| A singing shot does not move the mouth | stillness wording in the prompt, or a hole in `audio/vocals.wav` | `scripts/lipqc.py` (mouth vs voice), `scripts/whisper_window.py` (mix vs stem); then fix the prompt or set `vocals_at` |
| `ERROR lora ... adaln_proj ... shape is invalid` on every H3 render | turbo LoRA keys do not match the pruned H3 UNET; those layers are skipped | renders finish and look fine; not investigated (see `docs/QUALITY.md`, "Open levers") |
| H3 clips take twice as long or stall | a game is using the GPU | one game made renders about 2x slower, another stalled one: close it and retry that job |

## Restart sequence after a reboot / CUDA error
```bash
source scripts/env.sh
.venv/Scripts/studio doctor
.venv/Scripts/studio comfy start
.venv/Scripts/studio project resume <slug>
```
