---
name: studio-music-video
description: >
  Produces a complete music video with the local AI Music Studio: project setup, stem separation,
  music analysis, storyboard.json, keyframes, pilot, staged resumable render, take selection,
  frame-exact assembly with the original song, and exports (master, YouTube, vertical teasers, OTIO/EDL).
  Trigger: When asked to make/produce/edit a videoclip or music video, or to resume a music-video project.
license: Apache-2.0
metadata:
  author: gentleman-programming
  version: "1.0"
---

## When to Use

- A Suno song (+ lyrics, + character refs) must become a finished music video
- Resuming / repairing an existing `projects/<slug>` production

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

1. Pipeline order (each step resumable; never skip QC):

| # | Step | Command | Gate before next step |
|---|---|---|---|
| 1 | create | `project create` | inputs copied |
| 2 | stems | `audio separate` → `projects/<slug>/audio` | vocals.wav exists |
| 3 | analysis | `audio analyze --lyrics --vocals` | sections/lyrics timestamps sane; check `uncertain_lines` |
| 4 | storyboard | write `storyboard/storyboard.json` (+ `.md`) | `project status` shows storyboard valid |
| 5 | keyframes | `project render --stage keyframes` | every keyframe Read + on-model |
| 6 | pilot | `project render --stage videos --profile draft --scene ...` (20–30 s) | pilot approved |
| 7 | render | `project render` (keyframes ⇄ videos in waves → post = anime upscale to 1080p) | renders done |
| 8 | **visual QC** | `project qc` → Read EVERY `previews/qc/cuts_NN.png` + `<scene>_sheet.jpg` | checklist below passes |
| 9 | select | `project select <slug> <scene> <take> --reason` | every scene has an approved take |
| 10 | assemble | `project assemble` | master duration == song |
| 11 | export | `project export --preset ... --teaser start:len` | files play |

2. Storyboard JSON rules: scenes tile the song exactly; cut on downbeats/section changes from
   `music_analysis.json` but not mechanically; vary shot length with the music; reserve cinematic
   profile + extra takes for the climax and close-ups; `lipsync` only for chosen vocal moments.
3. Method per scene: `i2v` default · `flf2v` for planned transitions/turns · `lipsync` for singing ·
   `still` for held frames. Wan shots ≤ 5 s each (81 frames; longer = cut / extend; assemble auto-slows ≤20%).
4. **Voice ↔ character rule (enforced):** a lip-sync shot may only show the character whose voice sings
   those lines. Suno songs can mix voices (e.g. Hugo's male voice inside a Minemi song). `audio analyze`
   measures each line's sung F0 → `voice: male|female|unknown`; declare `"characters": {"minemi": {"voice":
   "female"}, "hugo": {"voice": "male"}}` in project.json and set `"singer"` on every lipsync scene —
   `project render` rejects mismatches. Lines with the other voice → that character, or a non-lip-sync cutaway.
   **Lip-sync video prompts describe the SINGING** ("she sings the line with clear, natural lip movement in
   sync with the voice") and NEVER a stillness/held-image suffix ("One small gesture only, everything else
   stays still... ends on a held image" froze Minemi's mouth in a04/a06: the viewer saw no lip-sync; the
   Scene validator now rejects it). When post-processing prompts, never drop a sentence just because it says
   "camera": "looks up to the camera and sings" is acting (that filter deleted a06/b06's only singing line).
   **Lip-sync QC = mouth crops at 8 fps over each lyric line's times** (music_analysis.json): the mouth must
   move during the whole line and rest between lines; a 3x3 sheet cannot show this.
   **The truth is the ORIGINAL MIX; the stem only drives the mouth.** Timing inside a sung line: measure the stem level
   (o03's mouth stopped at 0.75 s while the voice ran to 1.9 s). But a SILENT stem where the lyrics expect a line is a
   separator hole until proven otherwise: transcribe that window of the mix with Whisper before deciding "no voice here"
   (measured: chorus 2, 94.7-99.6 s, stem silent, the mix sings two lines; the shot was made without singing and the viewer
   caught it). Fix: `"vocals_at": <second>` drives the mouth with the same line sung in another chorus; measure the offset
   on words both choruses have.
   **Held wordless note** (stem loud, no words, no onsets): prompt "one single long held 'aah' note: her mouth stays open in
   one steady, relaxed singing shape from the first frame to the last"; "sings the line" makes it close mid-note. Cut where the
   pitch changes. **Keep the singer facing the camera**: a full spin hides the mouth (and lifts the skirt): sway, waist up.
   **Snow:** "swirling snow" draws slime-like trails and palms-up hands collect goo; write "small separate snowflakes fall
   straight down through clear air" and keep the palms down or the hands busy.
   Frame singing shots so the mouth reads: chest/waist up, head at least ~40% of the frame height.
5. **Crowd rule (automatic):** with many people in frame only the foreground subjects stay sharp; the
   background crowd is blurred (shallow depth of field / bokeh) so video models never render — and distort —
   small background faces. `is_crowd()` auto-detects crowd words (override with `"crowd": true|false`) and
   injects DOF text into keyframe + video prompts and a sharp-crowd negative. Bake the bokeh into the KEYFRAME.
6. **Continuity rule (set `location` on EVERY scene):** shots of the same set are chained through the previous
   clip's LAST frame (edit-out point, sharpest of the last 4), never through its keyframe (= its FIRST frame:
   the model re-invents the room — measured: a door appeared, v04→v05).
   - same angle / continuous action → `"continuity": "continue"`: the clip starts FROM that frame, no keyframe;
   - new angle, same set → `"auto"` (default): that frame becomes a keyframe ref (replaces a
     `keyframes/<prev>/` ref, else appended → keep ≤2 own refs) + "do not add doors/objects/people";
   - deliberate change (time jump, redecorated) → `"none"`.
   - **Move the camera, not the actor:** a new angle on the SAME moment (consecutive shots, same location) keeps
     every character's pose, seat, position and facing direction and the furniture; only the camera moves
     (behind the shoulder, closer, higher) and screen direction holds (180° rule). Render appends this
     automatically to chained keyframes whose previous scene is the immediately previous one (measured failure:
     a02→a03, Qwen turned Minemi sideways and added a lamp to keep the same background). Write the camera move
     explicitly in the keyframe prompt ("seen from behind her right shoulder, looking down at the letter").
     Observed (a03 redo, once): Qwen anchors the COMPOSITION on image 1 — with the previous frame as image 1 the
     "new angle" came back as a near-copy. For a real angle change put the character refs first and the previous
     frame LAST ("room and staging reference: image N"), lead the prompt with the viewpoint; or use an insert,
     or let H3 make the move inside one shot (strong camera adherence).
   Chained keyframes appear only after the previous clip renders (render works in waves) → inspect them in QC.
6b. **Upscale rule (2D):** the post stage upscales with **Real-ESRGAN animevideov3, one frame at a time**
   (profile `video.upscale.engine: anime`, job `video.upscale_anime`, ~0.06 s/frame, outside ComfyUI).
   NEVER SeedVR2 for anime: it is a real-world restorer — it repaints cel shading with photo texture (blotchy
   skin, heavy outlines) and its temporal processing DOUBLES edges on motion (measured: rail doubled, face
   melted, v06 frames 69–71 → D16). SeedVR2 only for realistic footage: `"upscaler": "seedvr2"` on the scene.
   Judge any upscaler on MOTION frames aligned by frame index (`select=eq(n,N)`), never only on stills.
   Model missing? `studio models install realesr_animevideov3`.
7. **Handheld screens:** a phone/tablet faces whoever uses it — while they read it, the camera sees its BACK
   (auto-injected). To show the content, write an over-the-shoulder / insert / POV shot explicitly.
8. **Visual QC gate (step 8) — Read every sheet, check:**
   - cuts (orange = same set): nothing appears/disappears (doors, windows, furniture, people), props keep
     orientation, left/right placement holds (180° rule), wardrobe/lighting match;
   - per clip: identity anchors (eyes open + colour, hair clips), hands/fingers, extra or missing characters vs
     the prompt, screens/text not mirrored, crowd faces blurred, lips move only on the `singer`,
     body PROPORTIONS (head size vs shoulders, same as the character sheet — chibi/big-head drift happens),
     no ghosting / doubled edges in the motion frames of the sheet;
     **count HANDS and THUMBS per character at 1080p** (zoom: `-vf fps=1/1,scale=960:-1,tile=2x2`), the
     3x3 sheet is too small to see an extra hand (measured: b05 had 3 hands, a03 an extra glove, o04 three
     thumbs in an interlaced clasp). Interlaced fingers fail often -> prefer palm-over-palm / a hand resting in
     the other, and write "exactly two hands" in the prompt when hands are the subject;
     **small identity marks (moles, freckles, earrings, scars) + eye colour per character on a 1080p FACE CROP
     of every shot** (measured: Dani's mole beside the mouth missing/moved to the eye in 5 shots, and green
     eyes copied from Hugo in a two-shot). Write side AND position in every prompt ("round dark mole on his
     left cheek beside the corner of his mouth, to the right of his mouth in the picture"); if the marked side
     faces away, mirror the shot (when screen direction allows) or change the angle; keep the head nearly still
     (a mole on a turning head morphed into an ink drop). Fix an approved shot without losing it: PAINT the
     mark on its approved keyframe with PIL (anti-aliased dark-brown circle ~0.8x the pupil, one finger-width
     from the lip corner, level with the mouth; erase stray dots with sampled skin), set it as the scene's
     `keyframe.image`, re-render with the same seed (+ "closed-mouth smile, lips pressed together the whole
     shot"). Measured: a Qwen edit ("only add a mole like image 2") made it twice too big and put it on the
     jaw/by the ear in 4/6 shots; painting was exact in 4/4. Qwen edit is fine for colour fixes (eye colour);
     **then PIN it in post**: the video model cannot hold a ~15 px mark even from a painted start (H3 c03:
     the mole slid like a drop of ink, 59 px slide). `studio video pin-mark --video <approved 1080p> --x
     --y --radius --face-box "<eye-nose-mouth-jaw box(es), no ear/hair/headphones>" [--motion affine]` tracks
     the face, erases the model's mark and redraws it glued; the output (unique name) becomes the scene's
     `"clip"`. QC = drift RELATIVE TO THE FACE at the native frame rate (`--measure`), never frame-0 crops
     every 0.5 s (they missed the slide). Use `--motion affine` when the head tilts/turns toward camera; on a
     yaw turn + smile the face anchor is unreliable (a08/a11 read 30 px "drift" while the mark kept its
     mouth-corner offset within 5 px): check the mouth-corner offset and do not pin those;
   - fail → new seed / fix prompt / `continuity` and re-render that scene, then `project qc` again.
   Your inspection is a first filter (sheets sample frames): the human viewing is the final gate.
9. Keep the ORIGINAL mix for the final (assembly muxes it untouched). No text/logos unless requested.
10. Interrupted? `project resume <slug>`. Failed take? new seed or `jobs retry`.
11. **Progressive review:** render in SONG ORDER and after every ~30 s block run `project preview <slug>
    --until <s>` → `output/progress/progress_000-NNNs.mp4` + `latest.mp4` (cumulative, original song).
    Approved shots from another project are reused with `"clip": "<path>"` on the scene (no regeneration;
    continuity, QC, preview and assemble use the clip as-is).

## Commands

```bash
S=.venv/Scripts/studio
$S project create my-song --song "path/Song.wav" --lyrics "path/track.md" --character path/character_dir
$S audio separate projects/my-song/input/song/Song.wav -o projects/my-song/audio
$S audio analyze projects/my-song/input/song/Song.wav -o projects/my-song/analysis/music_analysis.json \
   --lyrics projects/my-song/input/lyrics/track.md --vocals projects/my-song/audio/vocals.wav
cp templates/storyboard.template.json projects/my-song/storyboard/storyboard.json   # then write it
$S project render my-song --stage keyframes
$S project render my-song --stage videos --profile draft --scene s001 --scene s002
$S project render my-song
$S project status my-song
$S project qc my-song            # then Read previews/qc/cuts_*.png and every <scene>_sheet.jpg
$S project preview my-song --until 30   # cumulative review cut -> output/progress/latest.mp4
$S project assemble my-song
$S project export my-song --preset youtube_1080p --teaser 60:15 --teaser 55:30
$S project resume my-song
```

## Resources

- **Storyboard template**: [../../../templates/storyboard.template.json](../../../templates/storyboard.template.json)
- **Single shots / QC**: [../studio-shot/SKILL.md](../studio-shot/SKILL.md)
- **Agent guide**: [../../../CLAUDE.md](../../../CLAUDE.md)
