# Models and when to use them

Installed weights: `studio models list` (source of truth: `configs/models.yaml`, provenance: `models/installed.json`).
Measured speed/VRAM: `benchmarks/REPORT.md`. Reasoning behind each choice: `docs/DECISIONS.md`.

## Scene type → method → flow
| Scene need | Method | Flow / command | Notes |
|---|---|---|---|
| Any shot with the character (default) | keyframe → I2V | `qwen_edit` → `h3_i2v` | Identity is decided in the keyframe; H3 keeps it best, 24 fps native (D20). Without H3: `wan22_i2v`. |
| Precise start + end composition, transitions, match cuts | FLF2V | `h3_i2v` or `wan22_i2v` + `end_image` | Generate the end keyframe with Qwen using the start keyframe as image 1 (scene continuity). |
| Character sings to camera (close-up / medium) | lipsync (H3) | `h3_i2v` with vocal guide | See [H3 shot guide](H3-GUIDE.md). |
| Alternative singing shot (Wan) | lip-sync | `infinitetalk` | Feed the **vocal stem cut to the shot**. 832×480 @25 fps → anime SR upscale. Keep shots < ~30 s. |
| Singing where motion should follow the music too, or 24 fps native | image+audio→video | `ltx23` + `audio=` | A/B against InfiniteTalk per song. |
| Choreography / specific body motion from a reference clip | motion transfer | `wan_animate2` | Driving video can be any person/3D/rotoscoped clip; reference = full-body sheet view. |
| Long continuous shot (> 7 s) | extension | `studio video extend` | ≤ 2 hops (drift compounds); prefer cutting to a new angle. |
| Hero / climax shots | CINEMATIC profile | `wan22_i2v` profile cinematic + anime SR | 20 steps, CFG 3.5. Generate 2–3 takes. |
| Previews / composition tests | DRAFT profile | any flow, profile draft | Same model as finals → previews predict finals. |
| Environment / background plates, inserts without the character | T2I | `qwen_edit` with 0 refs | |
| Upscale to 1080p (2D) | Real-ESRGAN animevideov3, per frame | job `video.upscale_anime` / `video upscale` | Default. No ghosting, keeps cel shading; 0.06 s/frame (D16). Upscale before interpolation. |
| Upscale realistic footage | SeedVR2 3B / 7B | `seedvr2_upscale` | Scene `"upscaler": "seedvr2"`. Repaints anime with photo texture and ghosts on motion — not for 2D. |
| 16 → 32 fps smoothness | RIFE 4.26 (FILM for big motion) | `interpolate` | Never across cuts (per-shot only). |

## Identity rules (2D character)
1. Keyframes from **1–2 refs** (full-body sheet view + face close-up). ≥3 refs blend features.
2. Restate the identity anchors in every keyframe prompt (hair, eyes, clips, choker, outfit).
3. Keep `WAN_NEG_2D` / `LTX_NEG_2D` (they remove the anti-illustration terms of the official negatives).
4. Prompt "Anime style, soft cel shading, consistent character design" in video prompts.
5. QC each keyframe before video (`studio qc` on clips; Read the PNG). Reject off-model frames early: video never fixes a bad keyframe.
6. A character LoRA is NOT needed so far (benchmarks show strong identity from refs); revisit only if a project shows drift (ai-toolkit supports Qwen-Image-Edit-2511 training).

## Licensing
See [LICENSING.md](LICENSING.md). MiniMax H3 is opt-in; every other default is Apache-2.0, MIT or BSD, plus LTX-2.x under its community license.
