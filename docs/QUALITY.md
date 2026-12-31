# What raised the quality

Lessons from *Una petición especial*: 212 seconds, 57 shots, made between 6 and 8 December 2026. **The video model never changed.** The
gains came from what we fed it, how we reviewed it and what we fixed outside it.

The film took 147 start images and 145 video takes, about 8 hours of H3 GPU time, and 46 takes rejected with a written reason
([the log](example/take-verdicts.json)).

## What helped, most important first

### 1. The right upscaler
The picture looked dirty, with blotchy skin and doubled edges in motion. We blamed H3. Comparing the same frame raw, upscaled and exported
showed the culprit was SeedVR2, which is built for real footage: it paints photo texture onto anime and blends neighbouring frames.
Real-ESRGAN's anime model works on one frame at a time, so it cannot ghost. It also took 10 seconds instead of 150.

### 2. Fixing the image before animating it
Redoing an image costs about 15 seconds. Redoing a video costs minutes.
- Design the **empty** location first, then use it as a reference next to the character's face.
- Keep the face large and lit: warm light close, cold night behind.
- Describe muscles, not just emotions. "Sings a long note" gives a shocked face. "Relaxed eyes, lids slightly lowered, mouth half open" does not.
- Compare two or three seeds side by side.

### 3. Continuity between shots
Doors appeared. A phone flipped over. Now the last frame of a shot is the reference for the next one in the same place, and for the same
moment we **move the camera, not the actor**. We review cuts, not only clips.

### 4. Lips that follow the voice

| Symptom | Cause | Fix |
|---|---|---|
| Mouth did not move | a "one small gesture, everything still" suffix on a singing prompt | the storyboard validator rejects it |
| Did not sing a line that is clearly audible | the stem separator erased it | `vocals_at`: drive the mouth with the same line from another chorus |
| Closed her mouth during a long note | "sings the line", but there were no words | "mouth stays open from the first frame to the last" |
| Moved her lips while silent | "does not sing" makes the model think of singing | "lips pressed together in a closed smile" |

### 5. Fixing in post what the model cannot hold
A small mole on Dani's cheek vanished, grew, or slid like a drop of ink: 60 pixels on a still face. New seeds did not help.
`studio video pin-mark` erases it, tracks the face and redraws it in place. Drift went from 59.5 to 0.3 pixels.

### 6. Film language
One emotion per shot, one camera move per take, deliberate stillness, a palette per section. See the `anime-mv-craft` skill.

### 7. Notes with a timestamp
Most fixes started as "at 0:47 the mole slides". A cumulative preview every 30 seconds caught mistakes before they spread to 20 shots.

## How to review

| Check | Catches | Misses |
|---|---|---|
| Contact sheet per clip | faces, clothes, deformations | errors between shots |
| Cut sheet (`project qc`) | doors, props, jumps | |
| Counting hands and thumbs at 1080p | third hands | anything, if you look at thumbnails |
| Face crop at 8 fps against the voice (`scripts/lipqc.py`) | mouths out of sync | |
| Mark drift relative to the **face** | sliding marks | it, if you measure against the frame |
| Whisper on the **original mix** (`scripts/whisper_window.py`) | lines missing from the stem | |

**A render that finished is not a render that is good.** Look at it, accept or reject it, and write down why.

## What did not work

- Asking Qwen to move a mark a few pixels wide. It came back huge or on the jaw. We painted it by hand.
- "Swirling snow" looks like slime. "Small separate flakes falling straight down" works.
- "Breath mist" looks like cigarette smoke.
- A full spin while singing: a second of back, no face. Swaying from the waist up is better.
- Three shots with the same background reference: the cut jumps.
- Writing "no phone": a phone appeared. Qwen Lightning runs at CFG 1 and H3 has no negative input, so say what you want, not what you don't.

## Open levers (not tested)

1. The H3 turbo LoRA does not load completely on the pruned model. ComfyUI logs `adaln_proj ... shape is invalid`. Results look fine, but we did not investigate.
2. Rendering H3 above 1344×768 for close-ups.
3. The full 20-step model for a few key shots. In one comparison it took twice as long with no visible gain.
