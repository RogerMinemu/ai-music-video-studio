---
name: anime-mv-craft
description: >
  Craft rules for emotionally powerful, studio-grade 2D anime music videos made with the local AI studio:
  shot design, keyframe composition, acting and motion prompts, colour script, editing to music, anti-"AI look"
  checklist and a scorable QC rubric.
  Trigger: When designing or rewriting a storyboard, writing keyframe (Qwen) or video (H3/Wan/LTX) prompts, choosing shot lengths/camera/light for a music video scene, or reviewing a scene's quality or emotion.
license: Apache-2.0
metadata:
  author: gentleman-programming
  version: "1.0"
---

## When to Use

- Before writing/revising `storyboard.md|json` for any anime music video (this skill = the WHY and the look;
  `studio-music-video` = the pipeline; `studio-shot` = one shot).
- Before writing any keyframe or video prompt; when a render is "correct but dead/cheap".
- When scoring a finished scene (rubric at the end).

Do not repeat the pipeline rules here: voice/singer, crowd bokeh, continuity/`location`, upscaler, handheld
screens, identity anchors, licences -> see [studio-music-video](../studio-music-video/SKILL.md),
[studio-shot](../studio-shot/SKILL.md), [CLAUDE.md](../../../CLAUDE.md). Evidence per rule:
[references/research.md](references/research.md). Prompt templates: [assets/prompt-patterns.md](assets/prompt-patterns.md).

## The one idea

Quality in anime is **intention per shot**: one emotion, one image that carries it, one small piece of acting,
one reason for the cut. AI makes motion and detail free, so the default output is busy and meaningless.
Your job is to SUBTRACT: fewer moves, longer holds, one light, one gesture, one focal point.

## (a) Storyboard / shot design

1. **One emotion per shot, written as a verb** ("hesitates", "relents", "hides a smile"), not a topic. If you can't
   name it, delete or merge the shot.
2. **Image is non-literal.** Do not illustrate every lyric line (a lyric about a letter does not need a letter
   each time). Carry the line with a recurring MOTIF object (window, boots, needle, mug steam, snow) and show what
   the line *feels like*: hands, feet, objects, empty rooms, the other person's reaction. Reserve literal shots for hooks.
3. **Reaction > action.** Cut to the listener, the hand, the door, the cooling tea. Insert shots of hands/feet/props
   (3-5 per minute) are the cheapest emotional beat the tools can do well (short, still-ish, low morphing risk).
4. **Build a shot-length curve, not a grid.** Per section choose a base length and break it on purpose:
   verse long/medium (4-8 s, H3 up to 8 s), pre-chorus shortening, chorus rhythmic (1.5-4 s) with ONE long hero hold,
   bridge/outro longest. Never >3 consecutive shots within +-0.5 s of each other. Cuts land on downbeats, but a
   few land a beat EARLY or LATE on purpose (anticipation / after-image).
5. **Ma (deliberate stillness).** At least one 2-4 s "nothing happens" beat per section peak: character looks out
   of a window, breath, steam, curtain moving. Place it right BEFORE the emotional release and during silences
   from `analysis.silences`. Motion ratio target: 60% of shots barely move the camera at all.
6. **Camera is a verb, used rarely.** Default LOCKED or a 2-3% push over the whole shot. A real move (push-in,
   tilt, pull-back) needs a reason: discovery, intimacy, loss, release. Same move twice in a row = cut one.
7. **Establish -> relate -> detail -> release.** Open each location with a wide that shows light and weather,
   go to mid/close for acting, insert for the detail, then a wider shot to release the feeling (character small
   in negative space = loneliness; two figures sharing one frame/focus plane = closeness).
8. **Silence and sparse moments are material.** Music-box notes, pads, breaths: hold a wide or an object. Do
   not fill instrumental gaps with action.
9. **Climax = accumulation + one rupture.** Pre-chorus: lengthen holds and narrow the frame (close, tighter);
   drop: the biggest, widest, brightest image of the film, held longer than comfortable (6-8 s H3 shot), light
   at its warmest. Spend cinematic profile + extra takes there.
10. **Bookend.** Last shot answers the first (same window/street, changed light or season of feeling).
11. **Impact frame / hold on a beat:** for punctuation (door, needle, star, hand touch) cut to a 2-4 frame
    brighter/contrast frame or hard-cut to a held still of the key image on the accent. Do it in the EDITOR
    (`still` scene or a duplicated frame), never ask the video model to "flash".

## (b) Keyframe composition (Qwen) - the keyframe IS the look

The video model preserves what the keyframe contains. Fix composition, light and mood there.

- **Three depth layers**: foreground (out-of-focus edge object: window frame, lamp, branch, shoulder), midground
  (subject, sharp), background (painted, simpler, softer, atmospheric haze). Name all three in the prompt.
  NAME the foreground object concretely (curtain edge, garland, speaker cabinet, blurred shoulder of the OTHER
  character): a generic "soft out-of-focus foreground" makes Qwen invent one from the scene's props — measured:
  a phantom phone + hand in 3 bridge shots about text messages. Never phones, hands or faces as foreground.
- **Off-centre**: subject on a third; eye-line leads INTO the empty space (look room). Pull to the far third +
  big negative space for loneliness; centre only for confrontation/address.
- **Light has a direction, a source and a temperature**: "warm lamp light from the left, cool blue night through
  the window on the right". Rim light on hair/shoulder, soft shadow shapes on the wall. Reflected colour on skin
  from nearby surfaces. A single dominant source per shot.
- **Time of day / weather = emotion** (see colour script): blue hour = longing, golden = tenderness, overcast
  = numbness, snow = hush, rain = release, night with small warm lights = shelter.
- **Lived-in painted background**: 5-7 specific everyday props placed with logic (cup with steam, scarf over
  chair, taped notes, uneven stack of books, slippers), not 40 generic ones. Worn textures, soft brush edges,
  slightly desaturated background vs. a more saturated character so the eye lands on her.
- **Eyes open and visible** (studio rule) but never wide-staring: lids slightly lowered, eyes catch ONE highlight
  that matches the light source (a window-shaped glint reads as alive).
- **Hands in frame when emotion is physical** (holding a mug, clutching a sleeve). Prefer simple readable hand
  poses (curled, holding an object) over spread fingers; hide fingers behind an object when the shot allows.
- **Simplify**: fewer, bigger shapes; clean uniform line weight; flat-ish cel with two shadow tones.
- **Say it POSITIVELY.** Negative prompts do nothing in production: Qwen Lightning runs at CFG 1.0 and the H3
  node has no negative input at all. Write the wanted quality ("flat cel shading with two shadow tones, clean
  uniform line art, matte painted background"), not the unwanted one. Negatives only act in the cinematic
  keyframe profile (40 steps, CFG 4).
- **Lightning-4-step "flat cel" fix**: (1) spend the budget on light words (source, direction, atmosphere,
  fg/bg layers); (2) generate 2-3 seeds and pick; (3) for hero frames use the 40-step profile but check '=' clip
  drift; (4) add warmth/bloom/grain/vignette in post (section "Compositing" below) instead of fighting the model.

## (c) Acting and motion in video prompts (H3 / Wan / LTX)

Video prompts = motion + camera only. Write ONE primary action and 1-2 SECONDARY actions, with timing words.

- **Acting beats, small:** breath (shoulders rise/fall), blink (slow, once), gaze shift to an object then away,
  swallow, bite lip, tuck hair behind ear, fingers tighten on paper, tiny smile that fades. Sequence them:
  "she looks at the letter, pauses, a slow breath, then the corner of her mouth lifts". Anticipation -> action ->
  settle.
- **Weight**: heavy things (cup, coat, bag) lead with the arm and trail with the wrist; steps compress the knee;
  a sit-down has a settle. Say "unhurried", "gentle".
- **Secondary motion** is the cheapest "alive" signal: hair strands moving lightly in a draught, scarf end, curtain,
  steam from a mug, snow drifting, candle/fairy-light twinkle, breath mist, paper edge trembling.
- **Deliberate stillness**: "body stays still, only the eyes and a slow breath move", "the camera does not move".
  Specifying what does NOT move lowers morphing and drift. Use it for 40-60% of shots. **Never on lip-sync
  shots**: there the primary action IS the singing ("she sings the line with clear, natural lip movement in
  sync with the voice"); stillness/held-image wording froze the mouth (measured a04/a06).
- **Set change for the singer:** when the narrator's room gets repetitive, give her ONE new location used
  across all her returning sequences (here a snowy plaza by her building, `minemi_snow`): generate a
  person-free set reference first (from an existing exterior as image 1) and pass it as image 3 of every shot,
  so all sequences read as the same place; lip-sync only on her lines, dance/react on the other voice's lines.
- **One camera instruction per shot**, from {locked, very slow push-in, slow pull-back, slow tilt, gentle drift
  of a few pixels}. H3 follows camera words strongly: do not stack "dolly + orbit + zoom".
- **Motion budget by length:** 3-4 s: one action. 6-8 s (H3): action + pause + second small action. Never
  fill 8 s with continuous motion; ask for a hold in the second half.
- **Describe the end state** ("by the end she has turned her face toward the window") so the shot ends on a
  clean image you can cut from.
- **Do NOT** use: "dynamic", "epic", "dramatic movement", "fast", "energetic", "cinematic camera movement",
  "smooth" (they trigger floaty drift and over-animation). Keep `WAN_NEG_2D`.
- Fast action, dance, crowd interaction, fine finger work = highest failure rate with these tools: cover with
  insert/silhouette/back-of-head/feet, or cut before the failure.

## (c2) Singer performance shots - the recipe that worked

These were the strongest shots in "Una petición especial" (forest, lantern, lying in the snow, waist-up dance). Start from this for every singing passage; exact prompts in `assets/prompt-patterns.md` §6.

1. **A dream-like place per passage, not her desk again.** One small magical set with its own light: lantern forest by a frozen
   lake with aurora, snowy plaza with streetlamps, candle-lit greenhouse under snow. Warm light near her face, cool night behind.
2. **Design the empty place first**: 3 seeds with no people (about 15 s each), pick one, use it as reference image 3 with face
   (1) and three-quarter (2). Image 3 also copies its camera angle: for the next shot in the same place give another angle
   (blurred crop, mirrored sibling image), otherwise consecutive shots share an identical background and the cut jumps.
3. **Face big, lit and toward the camera**: chest or waist up. One simple prop or gesture that carries the emotion (a lantern by
   her cheek, a candle in both hands, a hand reaching for a snowflake, hair fanned out on the snow).
4. **About 2-2.5 s per shot, one sung phrase each**, changing size and angle (waist up -> close-up). Cut in the silence between
   phrases or exactly where a held note changes pitch.
5. **Name the facial muscles, not only the emotion**: "relaxed gentle eyes with lowered upper lids, soft eyebrows, mouth softly
   half-open". "Singing a long note" alone gives a shocked face.
6. **Who says the line?** If the words belong to another character ("pa' mí" is Hugo's), she stays on screen SILENT: "lips
   gently pressed together in a calm closed-mouth smile from start to end". Her reaction is the shot.
7. **Dance = sway, waist up, facing us**: one hand on her heart, the other arm out to the side, palm down. Arms wrapped around
   herself reads as crossed arms; arms straight out reads as a T-pose; a full spin hides the face.
8. **Show 2-3 keyframe seeds side by side before animating.** The keyframe decides the shot and costs seconds.

## (d) Colour script per section

Write a colour script row for EVERY section before keyframes (palette 3 colours + light source + weather + time).
Emotion moves by temperature/value, not by new hues; keep one accent colour tied to the central motif (e.g. warm gold
of the lamp/star) and reuse it so the film feels designed.

| Emotion | Light and palette |
|---|---|
| Longing / loneliness | cool blue hour, low contrast, small warm window far away, lots of dark negative space |
| Tenderness / secret joy | warm amber low-key interior, soft rim light, shallow focus on hands/faces |
| Anxiety / suspense | desaturated cool, harder side light, tighter frames, tilted/partly occluded |
| Hope / wish | night sky with soft stars, cool shadows + first gold accents, upward framing |
| Release / climax | warmest and brightest of the film, bloom, particles, widest frame, longest hold |
| Calm resolution | return to opening palette but one step warmer; softer contrast; slow snow/dust |

Rules: adjacent sections differ by at least one of (temperature, brightness, contrast); the chorus 3 or finale is
the peak (never the first chorus); a cool shot cut after a warm one reads as a dip, use it deliberately.

## (e) Editing to music

- Cut on the downbeat for "yes", on the off-beat for tension, and let a shot ride over a bar line for flow.
- Lyric landing words get the image (object, face, hands) on the word, not before.
- Instrument entrances (pads, bass, riser) = new shot or push-in start; drops = cut + widest shot.
- Alternate rhythm: after 3 short cuts give a long shot ("breath"); after a long hold use a hard cut.
- Match motion direction across cuts (look left -> next shot enters from the right) and keep eyeline continuity.
- New angle on the same moment = the CAMERA travels around frozen staging (pose, seat, facing, props stay).
  A reverse/over-the-shoulder shot reveals what is in FRONT of the character, not the previous background.
- Dissolve only for time/memory/dream; cuts for everything else. Keep a fade-from/to dark at the very ends.
- Audio-visual accents: needle drop, notification, star twinkle, footstep on a beat; ask the video for the
  action, then **align in the editor** to the exact beat (frame-exact).

## Compositing ("satsuei" look) - cheap, CPU, no GPU

Anime gets its glow from post. Add in the editor/ffmpeg pass (verify what `assemble` supports; otherwise filter
the upscaled clips): gentle bloom on highlights (blur + screen on bright areas), warm halation on lights, subtle
film grain over the whole frame (hides AI banding and unifies shots), soft vignette, a shared colour grade per
section, optional slight depth-of-field already baked in the keyframe. Keep it consistent across a sequence.
Measure on motion frames, not stills.

## Anti-"AI look" checklist (fail any = fix)

| Smell | Countermeasure with our tools |
|---|---|
| Morphing hair/face/hands | shorter shot, more stillness in the prompt, simpler pose, hand hidden/insert, new seed |
| Identity marks drift (mole, freckle, earring, eye colour) | state side + position in every prompt (picture-relative too: "to the right of his mouth in the picture"); show the marked side (mirror or re-angle); head nearly still; check a 1080p face crop per shot; to fix an approved shot paint the mark on its keyframe (exact) rather than Qwen-editing it (oversized, misplaced); small marks on animated faces are pinned in post with `studio video pin-mark` (tracked), never trusted to the video model; QC = drift measured relative to the face at the native frame rate |
| Constant slow camera drift on every shot | locked camera as default; vary: locked / push / pull / none; "the camera does not move" |
| Uniform shot lengths | shot-length curve (a.4), at least 3 distinct lengths per section |
| Plastic airbrushed shading | prompt "flat cel shading, two-tone shadows, clean line art, matte" (positive wording: negatives are ignored at CFG 1 / H3) |
| Noisy over-detail | fewer props with logic; soft painted background; avoid "highly detailed, intricate, 8k" |
| Line weight changes | fixed style sentence in EVERY keyframe; same ref images; anime SR (never SeedVR2) |
| Generic faces / no acting | one specific emotion, gaze target, micro-expression per shot; hold on reaction shots |
| Symmetrical centred framing | thirds, negative space, fg occluder, eyeline into space |
| Everything moves at once | one primary + max two secondary motions; "background still" |
| Same lighting in every shot | colour script; light source named per shot |
| Over-smooth 'floaty' motion | words "unhurried, weighted"; avoid "smooth/dynamic"; more holds; do NOT interpolate shots to 60 fps |
| Literal lyric-illustration | motif objects + reaction shots (a.2) |
| Emotion unreadable in 2 s | cut anything the viewer can't read without sound; check on a muted preview |

## Professional QC rubric (score each 0-2; 0 = fails, 1 = acceptable, 2 = deliberate)

| # | Criterion | 2 means |
|---|---|---|
| 1 | Emotion | one clear emotion readable muted in <2 s |
| 2 | Composition | depth layers, thirds/negative space, eyeline, clear focal point |
| 3 | Light | one named source, direction/temperature coherent with the colour script |
| 4 | Acting | specific micro-expression/gesture, not blank staring |
| 5 | Motion | weighted, intentional, with a hold; no morph/floaty drift |
| 6 | Background | lived-in, painterly, props logical, nothing appears/disappears |
| 7 | Consistency | identity anchors, line weight, wardrobe, proportions stable |
| 8 | Rhythm | length/cut position justified by the music and its neighbours |
| 9 | Finish | bloom/grain/grade applied, no ghosting, clean edges after SR |
| 10 | Motif/story | contributes to the motif or story beat, not filler |

Totals per scene: **18-20 ship** · **14-17 one more take or patch (seed/prompt/cut)** · **<14 redo or replace by
an insert/still**. A section's average must not be below 15; the climax scenes below 17 are redone.
Always run the studio QC sheets first (identity/cuts); the rubric scores *craft*, not just correctness.

## Workflow (apply in order)

1. Read the lyrics + `music_analysis.json` (sections, silences, accents). Write per-section: emotion arc, motif,
   colour script row, shot-length plan.
2. Per shot write a **shot card**: emotion verb · shot type · composition (3 layers + light) · acting beat ·
   camera (one) · length · cut reason. Then the keyframe prompt and the video prompt from
   [assets/prompt-patterns.md](assets/prompt-patterns.md).
3. Keyframes first; Read every one; reject flat/centred/dead ones before spending GPU on video.
4. Pilot the most expressive 20-30 s (a chorus hold + a quiet beat), review at speed AND muted.
5. Score with the rubric; patch weak shots; then follow `studio-music-video` for render/QC/assemble.

## Resources

- **Prompt templates**: [assets/prompt-patterns.md](assets/prompt-patterns.md)
- **Research and sources**: [references/research.md](references/research.md)
- **Pipeline / one shot**: [../studio-music-video/SKILL.md](../studio-music-video/SKILL.md), [../studio-shot/SKILL.md](../studio-shot/SKILL.md)
