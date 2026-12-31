# Prompt patterns (qualities, not names)

Never put studio, artist or film names in prompts. Describe qualities. Placeholders in `{braces}`.
Always keep the project's identity-anchor sentence and the closing style sentence from CLAUDE.md
("Anime style, soft cel shading, consistent character design."). Eyes open and visible in every keyframe
that will be animated. Video prompts = motion + camera only.

## 0. Style block (append to every keyframe)

> 2D hand-drawn anime film look, flat cel shading with two-tone soft shadows, clean consistent line art of even
> weight, hand-painted watercolour-style background with soft brush edges and gentle atmospheric depth,
> restrained natural palette, one clear light source, lived-in everyday detail, calm composition.
> Anime style, soft cel shading, consistent character design.

Unwanted qualities: phrase their OPPOSITE positively. In production the negative prompt is ignored (Qwen
Lightning runs at CFG 1.0; the H3 node has no negative input), and writing "no 3D render" in the positive
prompt can prime exactly that. Use: "matte hand-drawn 2D", "two-tone cel shadows", "even line weight",
"simple readable hands", "few logical props", "clean painted surfaces", "no text anywhere" (text is the one
"no" that works reliably). The `negative` field only acts in the cinematic keyframe profile (CFG 4) and for Wan.

Cold scenes: do NOT write "breath fog / puff of breath" on a face: Qwen draws a swirling plume from pursed lips that reads as cigarette
smoke, and editing it out afterwards fails (it stays, or the soft mouth becomes a shout). Write "clear crisp night air" and let falling
snow carry the cold. Solo shots on a wide set: "a single girl alone in the empty plaza" (otherwise a second copy appears).

## 1. Keyframe template (Qwen-Image-Edit)

```
{shot type} of {character anchors}, {pose/gesture and eyeline}, {eyes open, rose-red eyes visible}.
Foreground: {soft out-of-focus object at the frame edge}. Midground: {subject, sharp}. Background: {painted setting,
simpler and softer}. Composition: subject on the {left|right} third, generous empty space {where she looks},
{eye-level|low|high} angle. Light: {source} from the {side}, {warm|cool} key, {cool|warm} fill, soft rim light on
{hair/shoulder}, {time of day}, {weather}. Mood: {one emotion}. {Style block}
```

### By shot type

- **Wide establishing (place + weather):** `Wide shot of {place} at {time}, {weather}, tiny {warm} lit window as the
  focal point on the {third}, layered painted depth (foreground branches/railing, midground buildings, distant
  haze), large calm negative space in the sky, soft atmospheric gradient, quiet and still.`
- **Medium (acting):** `Medium shot from the waist up, {character}, {gesture with a prop in her hands}, looking
  {toward/away}, relaxed shoulders, lived-in room behind her with {3-5 logical props}, shallow depth of field on the
  background.`
- **Close-up (face):** `Close-up of {character}'s face from the chest up, three-quarter view, eyes open and slightly
  lowered, a single soft window-shaped highlight in the eyes, {tiny expression: held-back smile / trembling lip},
  soft key light on one side, gentle shadow on the other, blurred warm background lights.`
- **Insert (hands/prop):** `Close-up of {her hands} {doing the small action} on {prop}, shallow depth of field,
  warm lamp light from the left, soft rim light on the fingers, simple readable hand shapes, tidy desk detail
  out of focus.`
- **Feet/low insert:** `Low-angle close shot of {boots/feet} {stopping/stepping} on {surface}, floor reflections
  soft, background blurred, quiet mood.`
- **Over-the-shoulder / POV:** `Over-the-shoulder shot past {character A}'s blurred shoulder in the foreground
  toward {character B} in sharp focus on the right third, A's shoulder occupies a dark edge of the frame.`
- **Silhouette / dream:** `Two soft silhouettes in warm backlight against a glowing window, no facial detail,
  faint particles in the air, gentle haze, wide calm composition, simple shapes.`
- **Empty-room / ma:** `Interior without people, {a chair by the window, a half-written letter, a steaming cup}, light
  falling in a long shape across the floor, dust or snow in the light, very quiet, wide with lots of space.`

## 2. Video template (H3 i2v/r2v, Wan, LTX)

```
{ONE primary action, unhurried}. {1-2 secondary motions}. {What stays still}. {Camera: one instruction}.
{End state}.
```

Examples:

- **Quiet close-up (hold):** `She is almost still. A slow breath lifts her shoulders; she blinks once, slowly, her gaze
  drifts from the letter to the window and stays there. A strand of hair moves slightly in a faint draught. The
  background does not move. The camera does not move. She ends looking toward the window with a very small smile.`
- **Insert hands:** `Her fingers slowly fold the page along its crease, pause, then press the edge flat with her
  thumb. Soft steam rises from the cup behind. Everything else is still. Very slow push-in. Ends with her hand
  resting on the folded page.`
- **Wide place (ma):** `Snow falls gently and evenly. The warm window light flickers very slightly. Nothing else moves. Very slow
  push-in toward the window over the whole shot.`
- **Walk / entrance:** `He walks in at an unhurried pace, weight settling on each step, coat hem swaying slightly
  behind him, then stops and looks up. Background still. The camera is locked. Ends with him standing still.`
- **Emotional release (hero hold, 6-8 s):** `The room is calm. For the first half she is still, breathing slowly, eyes
  glistening. Then she lowers her head, exhales, and a tear gathers and falls as she smiles. Fairy lights twinkle
  softly behind her. Very slow pull-back. Ends wide with her small in the warm light.`
- **Reaction shot (short):** `He reads the message, his eyebrows rise slightly, he glances away, bites his lip, looks back
  at the screen. The camera is locked. (Screen faces him, camera sees the back of the phone.)`
- **Wish / star:** `Her eyes follow a soft point of light moving up the glass; her lips part; her breath fogs the
  window slightly. Snow drifts outside. Slow tilt up following the light, ending on the sky.`

Camera vocabulary that H3 follows reliably: `the camera does not move`, `very slow push-in`, `slow pull-back`,
`slow tilt up/down`, `slight drift to the left`. Avoid stacking moves.

## 3. By emotion (modifiers to add to both prompts)

| Emotion | Keyframe adds | Video adds |
|---|---|---|
| Longing | cool blue dusk, lone figure on the far third, distant warm window, big negative space | almost still, slow breath, snow/rain drifting, very slow pull-back |
| Tenderness | warm lamp light, soft rim, shallow focus on hands/face, cosy props | small smile appears, fingers touch, slow push-in, steam/candle flicker |
| Shyness / hiding | partly occluded by coat rack/door frame, eyes looking away, tight frame | glance away, tuck hair, shoulders curl slightly, camera locked |
| Anticipation | tighter framing, light narrowing, held breath pose | stillness, tiny pulse of motion (eyes), slow push-in, end on a look |
| Joy / release | brightest warm light, sparkles/particles, open wide composition | head lifts, laugh/exhale, hair and scarf swing slightly, slow pull-back |
| Sadness | overcast soft light, desaturated, lowered eyes, window with rain/snow | tear forms, slow blink, head tilts down, locked camera, hold |
| Tension | harder side light, cool desaturated, tilted or partially blocked frame | quick glance, stillness, small hand tremor, locked camera |
| Peace / resolution | soft golden-blue dusk, gentle snow, calm symmetry broken by one warm accent | slow settle, breath, curtain/snow moving, very slow pull-back and rise |

## 4. Location/time/weather snippets

- `snowy night, soft large flakes, blue-violet sky, warm amber window glow reflected on the snow`
- `late afternoon, low golden light through a window with dust motes, long soft shadows on the wooden floor`
- `rainy dusk, wet street reflecting warm shop lights, muted palette, soft mist`
- `cosy bedroom at night, string lights, one desk lamp, cool window light behind, tidy lived-in clutter`
- `community hall with warm hanging lights, background crowd softly blurred, foreground figures sharp (crowd rule)`

## 5. Post (compositing) notes - not model prompts

Per section grade: warm sections +warmth, slight bloom on bright areas, subtle grain over everything,
light vignette; cool sections lift shadows slightly, lower contrast; keep one grade per sequence. Impact frame:
2-4 frames of a brighter, higher-contrast copy of the key frame placed on the accent in the editor.

## 6. Singer performance shots (approved)

References: image 1 = face close-up, image 2 = three-quarter sheet, image 3 = the empty place. `{anchors}` = identity sentence.

- **Empty place (no refs, 3 seeds):** `Wide night landscape, an empty peaceful place: a clearing in a snowy pine forest beside a
  small frozen lake, round warm paper lanterns hanging from the branches, their golden light mirrored on the ice, a starry
  blue-violet sky with a faint aurora. Warm amber lantern light against cool blue moonlight. 2D hand-drawn anime film background,
  hand-painted gouache with soft brush edges.`
- **Secret by lantern light:** `medium close-up from the chest up of {anchors} on the left third, holding up a round glowing paper
  lantern beside her cheek, its bright warm light falling fully on her face, leaning toward the camera as if sharing a secret,
  singing with a playful smile, her mouth open on a sung word.`
- **Lying in the snow:** `Night scene in soft blue moonlight. Top-down overhead close-up looking straight down at {anchors} lying on
  her back in powder snow, framed from her shoulders up; her hair is spread out flat on the snow in every direction like a halo;
  relaxed gentle eyes, mouth softly half-open on a sung 'ah'.`
- **Whisper-singing by candles:** `intimate close-up of {anchors} in three-quarter view, resting her cheek softly on her gloved hand,
  whisper-singing with a tender little smile: relaxed gentle eyes with lowered upper lids, soft eyebrows, small mouth half-open.`
- **Dance:** `medium shot from the waist up of {anchors}, dancing: one gloved hand resting on her heart, the other arm held out
  gracefully to the side with the palm facing down and relaxed fingers, her shoulders tilted in a gentle sway.`
- **Video, sung line:** `She sings the line with clear, natural lip movement in sync with the voice, {one small gesture}; {one
  ambient motion}. Very slow push-in.`
- **Video, held note:** `She sings one single long held 'aah' note: her mouth stays open in one steady, relaxed singing shape from the
  first frame to the last, while {slow gesture}.`
- **Video, silent:** `A silent, tender moment: {slow gesture}, her lips gently pressed together in a calm closed-mouth smile from
  start to end; {ambient motion}.`
