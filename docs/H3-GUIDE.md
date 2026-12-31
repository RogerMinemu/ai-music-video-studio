# Directing MiniMax H3 shots

For the local ComfyUI flows in this repository on 16 GB of VRAM. H3 is license-gated: read [LICENSING](LICENSING.md) first.

## From the song to the shot

1. **Direction.** For each section, note what changes emotionally. Mark where the voice enters, the accent that motivates the gesture and the cut point.
2. **Storyboard.** Put the accent, action and exit pose in `purpose`. Fix identity, clothes, light and framing in `keyframe`. Write only visible
   movement and camera in `video_prompt`. H3 receives that text, not your notes.
3. **Continuity.** Reuse `location`. `"continuity": "auto"` keeps the set for a new angle; `"continue"` starts from the last frame of the previous shot.
4. **Singing.** Use `lipsync` with the voice of the character on screen. The edit always keeps the original mix.

```json
{
  "id": "s004", "start": 12.0, "end": 17.0, "section": "chorus",
  "purpose": "Raise her eyes on the accent at 14 s and hold for the reverse shot.",
  "engine": "h3", "method": "lipsync", "singer": "minemi",
  "location": "rooftop", "continuity": "auto",
  "keyframe": {"prompt": "2D cel animation, medium close-up of the singer on a rooftop at dusk, gaze lowered, eyes visible, mouth unobstructed, open sky on the left."},
  "video_prompt": "One continuous shot. She sings softly with her gaze lowered. Two seconds in, she raises her eyes toward screen right on the vocal accent. A slow push-in settles as she holds that gaze and keeps singing.",
  "seed": 37
}
```

`singer` must be a character declared in `project.json`, and the measured voice must match. For a precise arrival without singing, use `flf2v` with an
`end_keyframe`. To explore from references only, use the standalone flow: `studio run h3_r2v` with 1–4 images, cited as `<Picture 1>`.

## Pilot before the batch

Pick a singing shot, a change of angle and an action that crosses a cut.

- Read the shot sheets and `previews/qc/cuts_*.png`, then watch with the original mix. If the mouth fails, check the vocal cut first.
- To compare two prompts, keep the frame, seed, length and profile fixed.
- H3 runs at 24 fps and rounds to 17n+5 frames, up to 15 s.
- `draft` and `production` both use the 8-step turbo LoRA, at the resolution set in the scene. At 1344×768 and 124 frames, turbo took 227 s and the 20-step
  model 503 s, with no visible gain in that take ([report](../benchmarks/REPORT.md)).

## Tested examples

Single cases, not success rates.

| Seen | What fixed it |
|---|---|
| A party photo as reference duplicated the couple behind the hero | One solo character reference, with the light and blurred background described in words |
| Two pairs of boots read as one person's feet | Two contrasting outfits and explicit toe placement in the keyframe |
| Headphones copied onto the second character | Use that image as the only reference; name the unwanted copy by wearer, side and what should replace it |

## Motion comparisons

Same start frame, seed and settings. Only the prompt changed.

- "Golden reflections sweep across his eyes" ended in a flare over the irises. "Warm bokeh stays behind him. His green irises remain clearly visible." kept the look until the cut.
- Moving reflections on a vinyl became a radial flash. A matte spindle, steady exposure and a lateral move kept the red label readable.

## Further reading

[MiniMax's prompt-writing skill](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md) ·
[ComfyUI H3 tutorial](https://github.com/Comfy-Org/docs/blob/main/tutorials/video/minimax/minimax-h3.mdx)
