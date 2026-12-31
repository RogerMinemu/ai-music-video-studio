# AI Music Studio — agent guide

Local studio for ~4-minute music videos (Suno songs) starring an original 2D/anime character, on
Windows 11 (reference machine: RTX 5080 16 GB, 96 GB RAM). Everything runs locally through one CLI.
Read this file first; then `docs/MODELS.md` (which model for which scene) and `benchmarks/REPORT.md`
(measured cost). Do NOT re-research the stack: decisions and evidence are in `docs/DECISIONS.md`.

## Golden rules
1. **Always go through `studio`** (`.venv/Scripts/studio` or `.venv/Scripts/python -m studio.cli`). It
   bootstraps env vars so every cache stays inside the repository.
   In a raw shell: `source scripts/env.sh` (bash) or `. .\scripts\env.ps1` (PowerShell) first.
2. **MiniMax H3 is the default engine but opt-in (D20).** Read `docs/LICENSING.md` first. Never flip `allow_restricted_models`
   on the operator's behalf: they must confirm that they may use H3. Otherwise use Wan or LTX. Preserve `restricted` metadata.
   No paid APIs without approval.
3. **Never overwrite takes.** Flows write unique names (`_v2`...). Change a scene's `seed` to get a new take.
4. **Inspect, don't assume.** A render that finished is not a render that is good: Read keyframes, run
   `studio qc <clip>` and Read the contact sheet. For projects, `studio project qc <slug>` also builds CUT
   sheets (last|first frame at every cut) — continuity errors live in cuts, not inside clips; Read them all
   before assembling. Record verdicts with `studio project select ... --reason`.
5. Use `--json` on any command when you need to parse output.
6. GPU work outside ComfyUI (separation, Whisper) must call `studio comfy free` first (the audio
   commands do it automatically).

## Quick start
```bash
.venv/Scripts/studio doctor                 # environment health (GPU, disks, venvs, models, flows)
.venv/Scripts/studio comfy start            # headless ComfyUI on 127.0.0.1:8188 (auto-started on demand)
.venv/Scripts/studio models list            # what is installed
.venv/Scripts/studio flows list             # available pipelines; `flows show <id>` = param schema
```

## Available pipelines (flows)
| flow | does | key params |
|---|---|---|
| `qwen_edit` | keyframes / image edit from 0–3 refs (Qwen-Image-Edit-2511) | `prompt, images[], width=1664, height=928, steps, lightning` |
| `wan22_i2v` | image→video, + `end_image` = first-last-frame (Wan 2.2 A14B) | `image, prompt, frames(4n+1), width, height, steps, split, cfg, lightning, sage` |
| `infinitetalk` | singing lip-sync from keyframe + vocal stem (25 fps, chained windows) | `image, audio, prompt, width=832, height=480` |
| `ltx23` | LTX-2.3 image(+audio)→video, 24 fps, 2-stage | `image, prompt, seconds, audio?` |
| `wan_animate2` | motion transfer: reference character + driving video | `image, video, prompt, width, height` |
| *(job)* `video.upscale_anime` | **2D default upscaler**: Real-ESRGAN animevideov3 per frame, outside ComfyUI (no ghosting, keeps cel shading; ~0.06 s/frame) | `video, width, height` · CLI `video upscale --engine anime` |
| `seedvr2_upscale` | real-world video restorer (3B / 7B) — **not for anime** (photo texture + doubled edges on motion, D16) | `video, width, height, model` |
| `interpolate` | RIFE 4.26 / FILM frame interpolation (per shot) | `video, multiplier, source_fps` |
| `h3_i2v` ⚠ | RESTRICTED MiniMax H3 image→video / first-last frame, 24 fps | `image, end_image?, prompt, seconds, width=1344, height=768, turbo` |
| `h3_r2v` ⚠ | RESTRICTED MiniMax H3 reference(s)→video; cite refs as `<Picture 1>` | `refs[], prompt, seconds` |

Per-scene model switch in storyboards: `"engine": "h3" | "wan" | "ltx"` (default h3; lipsync with h3/ltx gets the vocal
as audio, with wan it uses InfiniteTalk; ltx has no flf2v). Wan renders 16 fps (+RIFE x2), H3 24 fps native.

Profiles (`configs/profiles.yaml`): **draft** (previews), **production** (bulk), **cinematic** (hero shots).

## Single-shot commands
```bash
S=.venv/Scripts/studio
$S image edit --ref char/front.png --ref char/face.png --prompt "..." -o out -n kf01 -p seed=7
$S video generate --image out/kf01.png --prompt "..." --seconds 5 -o out -n s01 -p seed=7      # H3 (default, opt-in)
$S video generate --engine wan --image out/kf01.png --prompt "..." --profile production -o out -n s01w -p seed=7
$S video generate --image a.png --end-image b.png --prompt "..." --profile production -o out -n s02
$S lipsync generate --image kf_sing.png --audio shot_vocals.wav --prompt "She sings ..." -o out -n s03
$S video ltx --image kf.png --audio shot_vocals.wav --seconds 6 --prompt "..." -o out -n s03b
$S video animate --image char/front.png --drive dance.mp4 --prompt "..." -o out -n s04
$S video extend --video out/s01.mp4 --prompt "..." -o out -n s01x
$S video upscale --video out/s01.mp4 --width 1920 --height 1080 -o out -n s01_up   # anime SR (default)
$S video interpolate --video out/s01_up.mp4 --source-fps 16 --multiplier 2 -o out -n s01_32
$S video pin-mark --video out/s01_up.mp4 --x 1269 --y 363 --radius 8.5 --face-box "1080,200,1340,500" -o out -n s01_pinned
                                               # mole/freckle glued to the tracked face in post (--measure = drift only)
$S qc out/s01.mp4                              # contact sheet -> Read it
$S gallery                                     # GALLERY.html: every clip/keyframe + metadata (for the user)
$S run <flow> -p key=value ...                 # any flow, any param
```

## Keeping the character on-model (2D)
- Identity lives in the **keyframe**. Use 1–2 refs: a full-body sheet view + the face close-up
  (`input/character/`). 3+ refs blend features.
- Restate identity anchors in every keyframe prompt. For Minemi: *pink wavy shoulder-length hair,
  rose-red eyes, black hair clips shaped '=' and 'X' on her right side, black choker with a gold M,
  black gothic dress with gold trim and puffy sleeves, black gloves with gold cuffs, thigh-high
  stockings with garters, black bow on the back*. End with "Anime style, soft cel shading, consistent character design."
- Known failure: the '=' clip can become '≡' (seen with the 40-step cinematic keyframe). Check the clips.
- **Every identity anchor must be VISIBLE in a keyframe that will be animated** — eyes OPEN (write
  "eyes open, rose-red eyes visible"). Measured failure: a singing keyframe with closed eyes →
  InfiniteTalk invented GOLDEN eyes when she opened them. Video models cannot preserve what they never saw.
- **Continuity rule:** give every scene a `location`. Same-set shots are chained through the previous clip's
  LAST frame (not its keyframe = first frame: the model re-invents the room). `"continuity": "continue"` =
  same angle, the clip starts from that frame; `"auto"` = new angle, the frame is a keyframe ref; `"none"`.
  New angle on the same moment: move the CAMERA, not the actor (pose/position/facing kept; auto-appended).
- **Handheld screens:** a phone faces whoever uses it (camera sees its back); show content only with an
  explicit over-the-shoulder / insert / POV shot. Auto-injected.
- Video prompts describe motion and camera only; keep `WAN_NEG_2D` (default).
- **Crowd rule:** scenes with many people keep ONLY the foreground subjects sharp; the background crowd is
  blurred (bokeh) so it never distorts. Automatic via `is_crowd()` (crowd/audience/onlookers... in prompts,
  or `"crowd": true` on the scene): DOF text is added to the keyframe and video prompts.

## Music analysis
```bash
$S audio separate projects/<slug>/input/song/song.wav -o projects/<slug>/audio
$S audio analyze projects/<slug>/input/song/song.wav -o projects/<slug>/analysis/music_analysis.json \
   --lyrics projects/<slug>/input/lyrics/<track>.md --vocals projects/<slug>/audio/vocals.wav
```
`music_analysis.json` (schema `studio.music_analysis/v1`): `duration, tempo{bpm,time_signature,tempo_stable},
tempo_curve, beats[], downbeats[], sections[{label,kind,cue,start,end,energy,bars,lyrics,spectral_balance}],
climax, intensity_changes[], energy_curve[], accents[], silences[], vocal_activity[],
lyrics{lines[{text,start,end,confidence,words[]}], uncertain_lines[]}`.
Sections come from Suno `[Section - cue]` tags + forced alignment, snapped to downbeats. Lines with
`confidence < 0.45` are listed in `uncertain_lines` — check them by ear. Instruments are NOT detected.

## Lip-sync
- Always the **isolated vocal stem cut to the shot** (`project render` does it via `cut_vocals`).
- InfiniteTalk: 832×480 @25 fps → anime SR to 1080p. Up to ~38 s per shot (12 windows); colour drifts beyond.
- Stem silent where the lyrics expect a line = separator hole until Whisper on the ORIGINAL MIX says otherwise. Scene
  `vocals_at` drives the mouth with the same line from another chorus (the edit still uses the song).
- Choose singing moments deliberately; cover weak sync with profiles, cutaways, wides, backs.
- **Voice ↔ character rule:** only the character whose voice sings a line may lip-sync it (songs can mix
  voices, e.g. male Hugo lines inside a Minemi song). `music_analysis.json` lyric lines carry `voice` +
  `f0_median`; project.json declares `characters.<name>.voice`; lipsync scenes need `singer` and
  `project render` rejects mismatches.

## Producing a music video (project workflow)
```bash
$S project create <slug> --song path/song.wav --lyrics path/track.md --character path/char_dir --title "..."
$S audio separate ... && $S audio analyze ...          # see above
# write projects/<slug>/storyboard/storyboard.json   (template: templates/storyboard.template.json)
$S project render <slug> --stage keyframes             # then Read every keyframe; fix prompts/seeds
$S project render <slug> --stage videos --profile draft --scene s001 --scene s002   # pilot previews
$S project render <slug>                               # all stages (keyframes -> videos -> post)
$S project status <slug>
$S project select <slug> s007 2 --reason "best face"   # or --verdict rejected --reason "hand melt"
$S project preview <slug> --until 60                   # cumulative review cut 0..60 s -> output/progress/latest.mp4
$S project assemble <slug>                             # frame-exact master.mov with the ORIGINAL song
$S project export <slug> --preset youtube_1080p --preset youtube_4k --teaser 62.5:15 --teaser 55:30
```
Storyboard rules (enforced): scenes tile the song exactly (start of each = end of previous; last end =
song duration); ids unique; `flf2v` needs `end_keyframe`; ≤3 refs. `"clip"` reuses an approved video as the shot (no generation). Scene `method`: `i2v | flf2v | lipsync | still`.
Shot length for Wan: frames derived from duration (16 fps, **capped at 81 = 5.06 s**: measured 10 s @720p is memory-bound, ×16 slower per step). Longer shots: cut, `video extend`, or let `assemble` slow the clip down ≤20% automatically.
Outputs: `output/master.mov` (ProRes 422 HQ + PCM), deliverables, `editing/<slug>.otio|.edl|.xml`,
`editing/timeline.json`, `editing/selections.json`.

## Interrupted work
```bash
$S project resume <slug>     # crash / reboot / CUDA error: running->pending, finishes pending jobs
$S jobs list --db projects/<slug>/.state/jobs.db --status failed
```
Done jobs are never redone unless their params change. Cache hits reuse identical generations.

## Diagnosing errors
`docs/TROUBLESHOOTING.md` (symptom → fix table). Logs: `logs/studio.jsonl`, `logs/comfyui.log`,
`projects/<slug>/.state/events.jsonl`. OOM is retried automatically with lighter fallbacks.

## Layout
`src/studio/` (cli, flows/, comfy/, jobs/, audio/, edit.py, project.py, bench.py, doctor.py) ·
`configs/` (studio, models, profiles) · `backends/ComfyUI` (pinned v0.47.0, own venv) · `models/` ·
`benchmarks/` (suites + runs + REPORT.md) · `templates/` · `projects/` · `docs/` · `tests/` (`pytest`).
Reinstall from scratch: `bash scripts/install_comfy.sh --models`.

## Worked example
`projects/una-peticion-especial` is a complete 57-shot storyboard with its inputs. `docs/CASE-STUDY.md` explains the film and how to
rebuild it; `docs/QUALITY.md` explains what raised the quality and what failed. QC tools: `scripts/lipqc.py`, `scripts/whisper_window.py`.
Render the example with explicit `--scene` lists: the whole film is hours of GPU time.

## Skills
`.claude/skills/studio-shot` (one shot, keyframe→video→QC) and `.claude/skills/studio-music-video`
(full production pipeline). See `AGENTS.md`.
`.claude/skills/anime-mv-craft` — Ghibli-grade craft for anime MVs: shot design, composition, acting/motion prompts, colour script, editing to music, anti-"AI look" checklist + QC rubric (read BEFORE writing a storyboard or prompts).

For H3 pilots check prop ownership and background duplicates before animation: [tested examples](docs/H3-GUIDE.md#tested-examples).
