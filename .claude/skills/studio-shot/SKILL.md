---
name: studio-shot
description: >
  Generates and quality-checks ONE shot with the local AI Music Studio: keyframe (Qwen-Image-Edit) ->
  video (MiniMax H3 by default (license-gated, see docs/LICENSING.md) or Wan 2.2 I2V / FLF2V, InfiniteTalk lip-sync, LTX-2.3,
  Wan-Animate-2) -> visual QC -> upscale (interpolate only Wan's 16 fps).
  Trigger: When asked to make, test, redo or preview a single shot, keyframe, clip, lip-sync or animation.
license: Apache-2.0
metadata:
  author: gentleman-programming
  version: "1.0"
---

## When to Use

- Generate or regenerate one keyframe / clip outside a full project render
- Pilot tests (try a prompt, model or profile before committing a whole storyboard)
- A/B comparisons between methods (InfiniteTalk vs LTX audio, draft vs production)

## Critical Patterns

- For H3 close-ups, place moving glints in the background if the eyes must stay readable. In the
  fixed-seed l01 comparison, reflections sweeping across the eyes produced a bright beam. Background
  bokeh and visible green irises preserved the gaze. For props try matte materials and steady exposure.
  Keep frame, seed, length, resolution, model and audio fixed. Compare through the actual cut point,
  record why a variant wins, and keep both files. [A/B evidence](../../../docs/H3-GUIDE.md#motion-comparisons).

- Check **who owns each prop** before H3. For duplicates in a good pose, use the candidate as the only
  Qwen reference. Name the unwanted copy by wearer, side and replacement fabric. Preserve the owner,
  camera and pose explicitly. Compare both characters again after animation.
- If a set reference duplicates actors or introduces a screen border in close-up, test a solo identity
  reference with the light and background described in words. Keep the seed for the comparison.
  [Examples and limits](../../../docs/H3-GUIDE.md#tested-examples).

H3 is license-gated: read [LICENSING](../../../docs/LICENSING.md) before enabling it.
Follow the [H3 shot guide](../../../docs/H3-GUIDE.md). Plan the musical cue, visible action
and exit pose before writing the prompt. Check the cut against the original song before scaling up.

| Need | Flow | Profile |
|---|---|---|
| character in a new scene | `studio image edit` (1–2 refs) | production |
| motion from a keyframe | `studio video generate` | draft → production |
| exact start + end frame | `studio video generate --end-image` | production |
| singing to camera | `studio lipsync generate` (vocal stem cut to the shot) | production |
| motion copied from a clip | `studio video animate` | — |
| hero shot | `video generate --profile cinematic` + `video upscale` (anime SR; SeedVR2 is for realistic footage only) | cinematic |

- ALWAYS Read the keyframe PNG before generating video; reject off-model frames (check hair clips '=' and 'X', choker M, eye colour, 2D style). Every anchor must be VISIBLE (eyes open!) or the video model invents it.
- ALWAYS run `studio qc <clip>` and Read the sheet: check identity, anatomy (hands), flicker, background stability,
  extra/missing characters vs the prompt, handheld screens facing the holder (camera sees the phone's back).
- Shot continuing another in the same set: start from / reference the previous clip's LAST frame, not its keyframe.
- Upscale 2D with `video upscale` (default `--engine anime`: Real-ESRGAN animevideov3 per frame, no ghosting).
  SeedVR2 (`--engine seedvr2`) is for realistic footage only: on anime it adds photo texture and doubled edges (D16).
- Fix identity in the keyframe, not in the video prompt. Video prompts = motion + camera only.
- New take = new seed (`-p seed=N`); outputs never overwrite (`_v2`).
- Video profiles already set `sage=auto` (measured: x2 sampling speed at 720p, no visible quality change). Never use `sageattn_qk_int8_pv_fp16_cuda` (crashes on sm_120).
- Upscale BEFORE interpolating; interpolate only within a shot.

## Commands

```bash
S=.venv/Scripts/studio
$S image edit --ref projects/P/input/character/front-neutral.png --ref projects/P/input/character/neutral-close-up.png \
  --prompt "Cinematic 16:9 ... (identity anchors) ... Anime style, soft cel shading, consistent character design." -o tmp -n kf -p seed=11
$S video generate --image tmp/kf.png --profile draft --prompt "Anime style. <motion>. <camera>." -o tmp -n s_draft -p seed=11
$S qc tmp/s_draft.mp4
$S video generate --image tmp/kf.png --profile production --prompt "..." -o tmp -n s_prod -p seed=11
$S video upscale --video tmp/s_prod.mp4 --width 1920 --height 1080 -o tmp -n s_up   # --engine anime (default)
$S video interpolate --video tmp/s_up.mp4 --source-fps 16 --multiplier 2 -o tmp -n s_final
$S lipsync generate --image tmp/kf_sing.png --audio tmp/shot_vocals.wav -o tmp -n sing -p seed=3
```

## Resources

- **Model choice**: [../../../docs/MODELS.md](../../../docs/MODELS.md)
- **Costs (measured)**: [../../../benchmarks/REPORT.md](../../../benchmarks/REPORT.md)
- **Agent guide**: [../../../CLAUDE.md](../../../CLAUDE.md)
