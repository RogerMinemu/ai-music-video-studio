# AI Music Video Studio

**Turn a song into an animated music video on your own GPU.** Bring a song, its lyrics and a few character images. The studio listens to the music, helps you plan the shots, draws and animates each one, and cuts everything back to the original track.

[![Clips from the example film: Minemi singing in the snow, a boy with his phone in bed, two boys slow dancing](docs/media/demo.gif)](https://youtu.be/LfdjOgIABbM)

**[▶ Watch the full film with sound (3:32)](https://youtu.be/LfdjOgIABbM)** · [Download it](https://github.com/RogerMinemu/ai-music-video-studio/releases/tag/film-v1) · AI-generated video, powered by MiniMax H3. Song made with Suno.

![Nine start images from the example film: Minemi singing in the snow, a lantern forest, a DJ at his turntable and two boys slow dancing](docs/media/keyframes.jpg)

*Start images from the example, **Una petición especial** (A Special Request): 3:32, 57 shots, made on one RTX 5080 with 16 GB of VRAM. Its full storyboard, prompts, seeds and references are [in this repo](docs/CASE-STUDY.md).*

[Quick start](#quick-start) · [How it works](#how-it-works) · [Make your own](#make-your-own-video) · [The example](docs/CASE-STUDY.md) · [What we learned](docs/QUALITY.md)

> [!IMPORTANT]
> The example uses **MiniMax H3**. Its community license **excludes the EU, the UK, South Korea and the USA**, for the model and for its outputs, unless MiniMax grants you a license. H3 is locked until you enable it. Wan 2.2 (Apache-2.0) works without it. [Read this first](docs/LICENSING.md).

## How it works

```mermaid
flowchart LR
    A[Song + lyrics] --> B[Listen<br/>stems, beats, word timing]
    B --> C[Storyboard<br/>one JSON file]
    R[Character images] --> D
    C --> D[Draw<br/>Qwen-Image-Edit]
    D --> E[Animate<br/>MiniMax H3 / Wan / LTX]
    B -- isolated voice --> E
    E --> F[Upscale<br/>Real-ESRGAN]
    F --> G[Review<br/>clips and cuts]
    G -- new seed --> D
    G --> H[Assemble<br/>original mix]
    E -. last frame .-> D
```

| Step | What happens | Tools |
|---|---|---|
| **Listen** | Splits the voice from the music. Finds beats, sections and the time of every word | BS-RoFormer, beat_this, Whisper + stable-ts |
| **Plan** | You, or a coding agent, write `storyboard.json`: when each shot starts and ends, who is in it, what moves | Pydantic validation |
| **Draw** | Makes the first image of each shot from your character references | Qwen-Image-Edit-2511, 4 steps |
| **Animate** | Turns that image into a clip. For singing shots, the isolated voice drives the lips | MiniMax H3, 8-step turbo, 24 fps |
| **Upscale** | 1344×768 to 1080p, one frame at a time | Real-ESRGAN animevideov3 |
| **Review** | Contact sheets for every clip, and the last and first frame of every cut side by side | `studio project qc` |
| **Assemble** | Frame-exact edit over the untouched original song, plus OTIO, EDL and XML for your editor | FFmpeg, OpenTimelineIO |

ComfyUI runs the models in the background. You only use one command, `studio`.

## Quick start

**You need** Windows 11, an NVIDIA GPU, [Git for Windows](https://git-scm.com/download/win) (for Git Bash), [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/). We only tested an RTX 5080 (16 GB) with 96 GB of RAM. Our renders peaked at about 16 GB of VRAM and 50–70 GB of system RAM, so smaller machines may need lower resolutions. The core models take about 121 GB of disk and H3 adds 65 GB.

In Git Bash:

```bash
git clone https://github.com/RogerMinemu/ai-music-video-studio.git
cd ai-music-video-studio
bash scripts/install_comfy.sh              # ComfyUI + the studio, no models yet
.venv/Scripts/studio doctor                # checks GPU, disk, tools and models
.venv/Scripts/studio models install --group core    # ~121 GB
```

If you may use H3, enable it in [`configs/studio.yaml`](docs/LICENSING.md#read-this-before-using-minimax-h3) and run `.venv/Scripts/studio models install --group restricted`.

### Your first shot

```bash
S=.venv/Scripts/studio
C=projects/una-peticion-especial/input/character

$S image edit --ref $C/front-neutral.png --ref $C/neutral-close-up.png \
   --prompt "Medium shot of the girl from the reference images on a snowy street at night, eyes open, warm streetlight. Anime style, soft cel shading." \
   -o out -n first -p seed=7

$S video generate --engine wan --image out/first.png \
   --prompt "Anime style. She looks up at the falling snow and smiles. Very slow push-in." -o out -n first_clip -p seed=7

$S qc out/first_clip.mp4                   # contact sheet
```

With H3 enabled, drop `--engine wan`.

## Make your own video

```bash
$S project create my-song --song path/song.wav --lyrics path/lyrics.txt --character path/character_images/
$S audio separate projects/my-song/input/song/song.wav -o projects/my-song/audio
$S audio analyze projects/my-song/input/song/song.wav -o projects/my-song/analysis/music_analysis.json \
   --lyrics projects/my-song/input/lyrics/lyrics.txt --vocals projects/my-song/audio/vocals.wav

# write projects/my-song/storyboard/storyboard.json, starting from templates/storyboard.template.json

$S project render my-song --stage keyframes                 # look at every image before animating
$S project render my-song --scene s001 --scene s002         # pilot
$S project render my-song                                   # everything else; safe to interrupt
$S project qc my-song
$S project assemble my-song
$S project export my-song --preset youtube_1080p --teaser 60:15
```

Suno section tags such as `[Chorus - soft pads]` in the lyrics help the analysis find each section. If a render stops, `$S project resume my-song` continues where it left off. Finished shots are never redone unless you change them.

**Working with an AI agent?** Open the repo in Claude Code or Codex. [`CLAUDE.md`](CLAUDE.md), [`AGENTS.md`](AGENTS.md) and three skills teach it the pipeline: `studio-music-video` (full production), `studio-shot` (one shot) and `anime-mv-craft` (shot design and prompts). Try: *"Make a storyboard for the song in projects/my-song, then render the first two shots as a pilot."*

## Under the hood

**The last frame is the memory.** Video models forget the room between shots. In an early cut, a door appeared out of nowhere. Shots with the same `location` are now chained: the last visible frame of one clip becomes a reference for the next start image. Rendering therefore runs in waves, because some images wait for earlier clips.

**The voice drives the lips, but you never hear it.** For singing shots, the vocal stem is cut to the shot and anchored at frame 0 through H3's audio guide (`MiniMaxH3AddGuide`). The final edit uses the original mix. If the separator loses a line, `vocals_at` borrows the same line from another chorus.

**Voices are matched to characters.** The analysis measures the pitch (F0) of each sung line. If a shot makes a character lip-sync a line in someone else's voice, the studio refuses to render that shot.

**The storyboard is checked before the GPU starts.** Shots must cover the song exactly, with no gaps or overlaps. The validator also rejects prompts we know break, such as "everything stays still" on a singing shot.

**Jobs survive crashes.** A SQLite queue tracks every image, clip and upscale. Interrupted jobs resume, out-of-memory errors retry with lighter settings, and each output has a JSON sidecar with its seed, parameters, model files and full ComfyUI graph.

**Small details are fixed outside the model.** H3 could not keep a small mole on a character's cheek: it slid 59.5 pixels in one shot. `studio video pin-mark` tracks the face with OpenCV and redraws the mark in place, with 0.3 pixels of drift.

**It fits in 16 GB because it streams.** Models are quantized (int8, fp8, nvfp4) and ComfyUI keeps in system RAM what does not fit on the GPU. Upscaling runs outside ComfyUI, frame by frame, because a whole 4× clip took about 31 GB of RAM.

### Measured on one RTX 5080

| Task | Time |
|---|---|
| Start image, 1664×928, 4 steps, model loaded | 12–51 s |
| H3 clip, 1344×768, 5.2 s, turbo | 227 s |
| H3 clip, 832×480, 5.2 s, turbo | 88 s |
| Wan 2.2 clip, 1280×720, 5 s, 4 steps, model loaded | 126–129 s |
| Upscale to 1080p, 158 frames | 9.6 s |

For the example film: 147 start images, 145 H3 takes, about 8 hours of H3 GPU time and 46 rejected takes. [Full benchmarks](benchmarks/REPORT.md).

## Limits

- **Windows only, for now.** The Python code is mostly portable, but the installer and paths assume Windows.
- **It does not direct for you.** Expect to reject takes. We rejected 46.
- **Hands, crowds and small facial marks still fail.** [What we tried](docs/QUALITY.md).
- **Tuned for 2D animation.** For realistic footage, use SeedVR2 to upscale.

## Documentation

| | |
|---|---|
| [Case study](docs/CASE-STUDY.md) | The example film, shot by shot, and how to rebuild it |
| [Quality](docs/QUALITY.md) | What made the biggest difference, and what failed |
| [H3 guide](docs/H3-GUIDE.md) | Directing and prompting H3 shots |
| [Models](docs/MODELS.md) | Which model for which kind of shot |
| [Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/DECISIONS.md) | How it is built, and why |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Symptoms and fixes |
| [Licensing](docs/LICENSING.md) | Code, example assets and models |

## License

Code is [MIT](LICENSE). The song, characters and example images are all rights reserved: study them and re-run the example, but use your own for your videos. Models keep their own licenses. [Details](docs/LICENSING.md).

Built on [ComfyUI](https://github.com/comfyanonymous/ComfyUI), [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), [Wan](https://github.com/Wan-Video), [LTX](https://huggingface.co/Lightricks), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and [KJNodes](https://github.com/kijai/ComfyUI-KJNodes). Song made with [Suno](https://suno.com).
