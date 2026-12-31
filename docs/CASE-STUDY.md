# Case study: Una petición especial

*A Special Request* is a Spanish-language Christmas ballad made with Suno, sung mostly by Minemi, an AI VTuber. The film is 3:32 long: 57 shots, 12 locations,
19 of them with lip-sync.

**[Watch the film](https://github.com/RogerMinemu/ai-music-video-studio/releases/tag/film-v1)**

**The story.** Hugo likes Dani, the DJ with the boots, and nobody can know. At home they don't talk about it, and in his phone Dani is saved as "Daniela".
Minemi asks Santa for one thing on his behalf: that Dani plays a slow song and dances it with him. If anyone asks who requested it, "it's for a friend".
Near the end we learn who has been writing the letter all along.

Hugo and Dani are fictional.

## Three shots, three techniques

**c07b, a held note.** Minemi lies in the snow with one long wordless note. "Sings the line" made her close her mouth halfway. The prompt asks for an open, relaxed mouth from the first frame
to the last, and the shot starts exactly where the note changes pitch.

**v07b, a missing voice.** The stem separator erased this line, so the first version had her standing silent. Whisper still heard it in the original mix. `"vocals_at": 43.43`
drives her mouth with the same line from the first chorus, while you hear the real second one.

**c03, a sliding mole.** The keyframe has Dani's mole painted by hand, because the image model could not place it. The video model then let it slide down his cheek, so we pinned it in post with `studio video pin-mark`.

## Rebuild it

The project folder has the song, lyrics, character and location references, the music analysis and the full storyboard with every prompt and seed. It does not include the
vocal stem or the rendered clips: those are what you generate. All 57 scenes render with H3, so [check the license](LICENSING.md) first.

```bash
S=.venv/Scripts/studio; P=una-peticion-especial
$S audio separate projects/$P/input/song/$P.mp3 -o projects/$P/audio      # makes vocals.wav for the lip-sync shots
$S project status $P

# Start with two shots, not with the whole film
$S project render $P --stage keyframes --scene a01 --scene a02
$S project render $P --scene a01 --scene a02
$S project qc $P
```

When you like them, continue in song order with a few scenes at a time. Later shots use the last frame of earlier ones in the same place, so order matters.
Then `project preview`, `project assemble` and `project export`.

**Your film will not be identical to ours.** Seeds are fixed, but GPUs and library versions change results, and some of our keyframes went through several rounds. The final
cut also used fixed clips for shots with a retouched mole. Expect to review and re-roll shots, as we did.

To try it with Wan, set `"engine": "wan"` per scene and remove the 1344×768 `params`. Wan clips are capped at about 5 seconds, so longer shots need splitting.

## Shot list

| Shot | Time | Lyric (Spanish) | What happens | Method |
|---|---|---|---|---|
| a01 | 0:00.00–0:03.68 | (two music-box notes) | establish: a snowy night, Minemi's window | image to video |
| a02 | 0:03.68–0:07.32 | Querido Santa Claus, soy Minemi, otra vez. | Minemi speaks to Santa (spoken line) | lip-sync (minemi) |
| a03 | 0:07.32–0:11.28 | Este año no pido nada. | insert: the letter begins | image to video |
| a04 | 0:11.28–0:14.60 | Bueno… para mí no. | the wink: she is asking for someone else; the phone lights up | lip-sync (minemi) |
| a05 | 0:14.60–0:18.70 | Hugo, de Minemu, me escribe metido en el guardarropa. | Hugo, hiding, writes to Minemi | image to video |
| a06 | 0:18.70–0:23.18 | Quiere un chico por Navidad: | Minemi sings what Hugo wants | lip-sync (minemi) |
| a07 | 0:23.18–0:27.20 | el DJ de las botas. | insert of the boots: recurring motif | image to video |
| a08 | 0:27.20–0:29.86 | Tiene un lunar junto a la boca. | extreme close-up of the mole | image to video |
| a09 | 0:29.86–0:33.70 | Esta noche lo ha tenido tan cerquita… | Hugo and Dani, very close | image to video |
| a10 | 0:33.70–0:38.60 | Le iba a decir «qué guapo eres» / y le ha dicho «¿esto dónde se enchufa?» | male voice = Hugo (lip-sync) | lip-sync (hugo) |
| a11 | 0:38.60–0:40.18 | (reaction) | Dani smiles | image to video |
| c01 | 0:40.18–0:43.40 | Una petición especial, | Minemi appears in the snow and sings her wish | lip-sync (minemi) |
| c02 | 0:43.40–0:45.68 | ahora que nadie le ve. | Hugo watches Dani in secret | image to video |
| c03 | 0:45.68–0:48.82 | Que Dani le ponga una lenta | the needle drops on the vinyl | image to video |
| c04 | 0:48.82–0:52.22 | y le deje bailarla con él. | Minemi sings the wish in the lantern forest | lip-sync (minemi) |
| c05 | 0:52.22–0:56.76 | Si pregunta quién la ha pedido, | Dani finds the anonymous note | image to video |
| c06 | 0:56.76–1:01.54 | tú dile bajito / que es pa' un amigo. | the secret, sung softly and mischievously | lip-sync (minemi) |
| c07a | 1:01.54–1:03.67 | (held note) | she raises a hand to the snow and holds the note | lip-sync (minemi) |
| c07b | 1:03.67–1:06.10 | (the note rises) | lying in the snow, hair fanned out, the note rises | lip-sync (minemi) |
| v01 | 1:06.10–1:08.50 | En su casa no se habla de eso. | silence at the family dinner | image to video |
| v02 | 1:08.50–1:11.70 | Su padre dice «ya se le pasará». | the father plays it down | image to video |
| v03 | 1:11.70–1:17.60 | Su madre cambia de canal / si en la tele se besan dos chavales. | the mother avoids the image that makes her uncomfortable | image to video |
| v04 | 1:17.60–1:22.40 | En su móvil, Dani se llama «Daniela». | Hugo sings his own secret (male voice = Hugo) | lip-sync (hugo) |
| v05 | 1:22.40–1:25.60 | Borra los audios antes de cenar. | deleting the evidence (continues the v04 shot: same room, same phone) | image to video |
| v06 | 1:25.60–1:31.60 | Y Dani, en la suya, se quita las botas / en el rellano, antes de llamar. | Dani hides too: the boots | image to video |
| v07a | 1:31.60–1:34.70 | Una petición especial, | arms open under the snow | lip-sync (minemi) |
| v07b | 1:34.70–1:37.24 | ahora que nadie le ve. | singing in secret in the lantern forest | lip-sync (minemi) |
| v07c | 1:37.24–1:39.64 | Que Dani le ponga una lenta | singing close-up with the lanterns behind | lip-sync (minemi) |
| v08 | 1:39.64–1:43.50 | Que Dani le ponga una lenta / y le deje bailarla con él. | what the letter asks for: Dani picks the slow song | image to video |
| v09a | 1:43.50–1:46.60 | Si pregunta quién la ha pedido, | walks to camera singing (medium shot so the lip-sync reads) | lip-sync (minemi) |
| v09b | 1:46.60–1:49.90 | tú dile bajito | close-up: sings softly under the streetlamp | lip-sync (minemi) |
| v10 | 1:49.90–1:55.52 | que es pa' un amigo. (nota sostenida) | dances from the waist up and holds the note, looking at camera | lip-sync (minemi) |
| b01 | 1:55.52–1:59.06 | Espera, que me vuelve a escribir. | stops dancing: the phone buzzes (male voice: mouth closed) | image to video |
| b02 | 1:59.06–2:02.24 | «Ha puesto una lenta». «Ha cogido el micro». | Hugo takes the mic | image to video |
| b03 | 2:02.24–2:04.70 | «Ha preguntado quién la ha pedido». | Dani asks | image to video |
| b04 | 2:04.70–2:06.30 | «Me está mirando a mí». | Dani's look (Hugo's POV) | image to video |
| b05 | 2:06.30–2:09.00 | «Minemi, ¿qué digo?» | Minemi is moved (silent reaction) | image to video |
| b06 | 2:09.00–2:10.12 | ¿Pa' un amigo? | Minemi's mischievous wink | lip-sync (minemi) |
| b07 | 2:10.12–2:12.74 | Pa' mí. Pa' mí. | Hugo answers by TYPING (the voice is female: mouth closed) | image to video |
| d01 | 2:12.74–2:18.00 | (the beat returns) | Hugo waits as the chords bloom | image to video |
| d02 | 2:18.00–2:22.00 | (no voice) | Dani leaves the stage and crosses the hall | image to video |
| d03 | 2:22.00–2:29.20 | Una petición especial, / ahora que todos les ven. | Dani holds out his hand, in front of everyone | image to video |
| d04 | 2:29.20–2:33.30 | Dani le guardaba una lenta. | the song he had been saving for him | image to video |
| d05 | 2:33.30–2:36.28 | «Ven, que la puse por ti». | hands meet | image to video |
| d06 | 2:36.28–2:40.52 | Si preguntan quién la ha pedido, | the dance, in front of everyone | image to video |
| d07a | 2:40.52–2:42.70 | lo dice bajito: | Minemi sings it softly, like a secret, among candles | lip-sync (minemi) |
| d07b | 2:42.70–2:44.40 | pa' mí. Pa' mí. (lo dice Hugo) | she goes quiet, moved: a candle between her hands | image to video |
| o01 | 2:44.40–2:46.94 | Bailaron la lenta entera. | she slow-dances alone among the candles (male voice: silent) | image to video |
| o02 | 2:46.94–2:50.16 | Se pisaron al girar. | OOPS! they step on each other's toes: both faces | image to video |
| o03 | 2:50.16–2:54.18 | Los dos dijeron «perdón». | 'sorry' (male voice = Hugo) | lip-sync (hugo) |
| o04 | 2:54.18–2:57.16 | Ninguno se soltó. | the hands do not let go | image to video |
| t01a | 2:57.16–3:02.20 | Con cariño, Minemi. | REVEAL: Hugo is the one writing the letter (Minemi's voice-over, no lip-sync) | image to video |
| t01b | 3:02.20–3:06.38 | Posdata, Santa… mi petición de verdad: | his hand signs and folds the letter | image to video |
| t02 | 3:06.38–3:10.80 | que en el móvil de Hugo, Daniela vuelva a ser Dani. | wish 1: the contact is Dani again | image to video |
| t03 | 3:10.80–3:16.50 | Y que Dani entre en casa con las botas puestas. | wish 2: he walks in with his boots on | image to video |
| t04 | 3:16.50–3:23.50 | (music box) | Minemi leaves the letter at the window | image to video |
| t05 | 3:23.50–3:32.00 | (two final notes) | closing: the window from outside | image to video |
