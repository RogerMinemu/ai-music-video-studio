# Technical decisions (ADR log)

Each entry: decision, evidence, consequences. "Measured" = on this machine; "Researched" = primary sources read in December 2026.

## D1 — Every cache stays inside the repository
- `scripts/env.sh|ps1` and `studio.env.bootstrap_env()` redirect uv, pip, Hugging Face, torch, Triton, Inductor, Numba and TMP
  to `.cache/`. Tens of GB would otherwise land on the system drive. `audio-separator` defaults to the temp dir, so its `model_file_dir` is always passed.

## D2 — License gate
- Qwen-Image-2.1 is excluded (research-only license) and so is HunyuanImage 3 (territorial exclusions, >24 GB).
- Allowed by default: Wan 2.x, Qwen-Image-Edit, SeedVR2 (Apache-2.0), RIFE (MIT), Real-ESRGAN (BSD-3), LTX-2.x (community license).
- MiniMax H3 lives in an isolated `restricted` group and is opt-in (D20).

## D3 — ComfyUI is the single GPU inference backend (no WanGP)
- Native nodes exist for every chosen model (Wan 2.2 I2V/FLF2V, InfiniteTalk, Wan-Animate-2, Qwen-Image-Edit-2511, SeedVR2, RIFE/FILM, LTX-2.3), HTTP+WS API, smart offload (comfy-aimdo DynamicVRAM, RAM pressure cache), native int8/fp8/nvfp4 kernels (comfy-kitchen).
- WanGP would duplicate ~100 GB of checkpoints in its own formats and is UI-first.
- Third-party nodes kept to 2: KJNodes (Sage patch), VideoHelperSuite.

## D4 — Python stack
- ComfyUI env: Python 3.12.16 (uv-managed), **torch 2.14.1+cu130**, triton-windows 3.8.0.post29, sageattention 2.2.0 (woct0rdho cu130 "torch2.10andhigher" wheel). ComfyUI v0.47.0 requires cu130+. torch 2.15 exists only for cu132 and **no SageAttention Windows wheel targets cu132** → 2.14.1 is the newest compatible pair.
- Studio env (CLI + audio): torch 2.11.0+cu130 + torchaudio 2.11 (the cu130 index has no newer torchaudio). Separate venv avoids dependency fights; uv hardlinks keep disk cost ~0.

## D5 — SageAttention: measured, applied per-flow (not a global flag)
- **Measured:** Wan-720p-sized attention (1×40×32760×128 bf16): PyTorch SDPA 705 ms vs SageAttention 107 ms (**×6.6**), cosine similarity 0.9992. PyTorch's Windows build lacks fast flash kernels for sm_120.
- Users report `--use-sage-attention` produces black frames on RTX 50 → enabled through the KJNodes `PathchSageAttentionKJ` node as a flow param (`sage=`), validated end-to-end in benchmarks (see benchmarks/REPORT.md).
- **Bug found by the benchmark:** `sageattn_qk_int8_pv_fp16_cuda` (the mode the research recommended) has *no compiled kernel for sm_120* in this wheel → ComfyUI aborts (`Windows fatal exception 0x80000003`). Per-kernel test in isolated processes at Wan-720p scale (75 600 tokens): `auto` ×6.8, `fp8_cuda++` ×7.3, `fp8_cuda` ×6.1, `fp16_triton` ×4.6 (all cos ≥ 0.999). **Default `sage=auto`**; non-verified modes are rejected by `SAGE_SAFE` with a clear error. A backend crash mid-job now raises `BackendCrashed` (retried once, not three times).

## D6 — Prefer ComfyUI-native quant formats over GGUF
- ComfyUI v0.47 README: GGUF is >2× slower than native `int8_convrot` / `w6a8`; recommends removing GGUF nodes. We use fp8_scaled (Wan 2.2 I2V, only format published) and int8_convrot (Qwen Edit 2511, Wan-Animate-2, SeedVR2). ComfyUI-GGUF not installed.

## D7 — Model set (v1)
| Role | Model | Why |
|---|---|---|
| Main I2V + FLF2V | Wan 2.2 I2V A14B fp8 + lightx2v 4-step LoRAs (2026-04-12) | Best permissively licensed image-to-video with a mature ecosystem; native FLF2V; shares text encoder/VAE with lip-sync & animation |
| Singing lip-sync | InfiniteTalk (Wan 2.1 I2V 480p) | Apache-2.0, native node, unlimited length via chained windows, ComfyUI's own "make your character sing" template |
| Character animation / motion transfer | Wan-Animate-2 distilled int8 | Newest native template (Aug 2026), Apache-2.0 |
| Keyframes / multi-ref edits | Qwen-Image-Edit-2511 int8 + Lightning 4-step | Apache-2.0 (commercial OK), 1–3 references |
| Alt. A/V model, image+audio→video | LTX-2.3 22B dev fp8 + distill LoRA | Not gated, 24 fps, native audio conditioning, x2 latent upscaler |
| Upscale | SeedVR2 3B / 7B int8 | Native, one-step diffusion VSR |
| Interpolation | RIFE 4.26 (+FILM) | Native, tiny |
| Optional | LongCat-Avatar 1.6 (MIT) | A/B for singing if InfiniteTalk disappoints (Whisper audio encoder handles Spanish better than Chinese wav2vec2) |
| Upgrade path | LTX-2.5 | Gated repo → needs an HF token |

## D8 — Flows are Python graph builders, not static JSON
- InfiniteTalk needs N chained windows depending on audio length (audio offset = number of previous frames − motion frames, read from the node source). Static templates can't express that.
- Reproducibility: every output has a sidecar `<file>.json` with flow id+version, validated params, seed, model ids, the exact API graph and its sha256, timings and resource peaks. `studio flows export` writes API JSON for manual use in the ComfyUI UI.

## D9 — Durable job queue = SQLite per project
- ComfyUI's queue is in-memory. `JobStore` (WAL SQLite) with stable keys (`s012/video/production/t2`), content-hash cache keys, crash recovery (`running → pending`), bounded retries, OOM handling (free VRAM via `/free`, then apply the flow's declared `oom_fallbacks`, e.g. tiled VAE decode).
- Re-planning is idempotent: unchanged done jobs are skipped; changed params re-queue; previous outputs are never overwritten (`_v2` suffixes).

## D10 — Negative prompts adapted to 2D
- Official Wan negative contains 风格/作品/画作/画面 (style/artwork/painting/picture) and the LTX one contains "cartoon": both push away from illustrated looks. Removed; anti-3D/anti-photoreal terms added.

## D11 — Lyrics: force-align known lyrics, sections from Suno tags
- Suno lyric boxes carry `[Section - cue]` tags. Forced alignment (stable-ts + faster-whisper large-v3, `original_split=True`) + downbeat snapping gives section timestamps far more reliable than unsupervised structure analysis (allin1 needs NATTEN built from source on Windows; madmom unmaintained). Novelty segmentation is the fallback.

## D12 — Editing
- Frame-exact timeline (durations snapped so the sum = song length × fps), shots conformed to 24 fps 1080p intermediates, untouched original mix muxed into a ProRes 422 HQ master; deliverables encoded from the master. Interchange: OTIO + CMX3600 EDL + FCP7 XML (FCPXML adapter is unmaintained).
- Interpolate per shot only (never across cuts); upscale before interpolation (half the frames to upscale).

## D13 — Shot length cap for Wan 2.2 on 16 GB (measured)
- 81 frames @1280×720: 24.5–27.6 s/step with Sage. 161 frames @1280×720: step 1 = 396 s, 2 steps = 4 008 s
  (GPU at 99 % util but ~90 W = waiting on memory transfers: activations no longer fit, weights stream).
- **Cap = 81 frames (5.06 s @16 fps).** Longer musical moments: cut to another angle (preferred in music
  videos), `video extend` (≤2 hops), or gentle automatic slow-down ≤20 % in `assemble`.

## D14 — Timing integrity: measure ComfyUI execution, not wall time
- Incident: an Animate-2 case reported 1 185 s vs 187 s for an identical earlier run. RAM-paging hypothesis
  was checked and REFUTED (RAM peak 62 GB in both). Root cause: a stray background chain (killing a Git-Bash
  parent on Windows does not kill its subshells) ran a 20-step Wan case concurrently, and the Animate job sat
  in ComfyUI's queue behind it (1 012 s + 175 s = 1 187 s).
- Fix: `comfy_seconds` now = ComfyUI `execution_start → execution_success` (from /history), plus
  `wall_seconds` and `queue_wait_seconds` in every sidecar. Operational rule: stop background chains by killing
  the whole process tree (bash ancestors first), and verify `/queue` afterwards.

## D15 — Continuity between shots + visual QC of cuts
- Incident (una-peticion-especial, cut v04→v05 @16.3 s): a DOOR appeared in the bedroom and the phone FLIPPED
  (v04 shows its back; v05 shows the screen to camera while he reads it). Cause: v05's keyframe used v04's
  *keyframe* = the FIRST frame of v04, so Qwen re-imagined the room; and it "cheated" to show the screen.
  Per-clip contact sheets missed it — the error lives in the CUT, not inside any clip.
- User proposal: use the previous clip's last frame as reference. Adopted with one refinement — WHERE it goes
  depends on the cut: same angle / continuous action → `"continuity": "continue"` (the clip STARTS from that
  frame; no new keyframe); new angle in the same set → `"auto"` (the frame is a Qwen keyframe ref: it replaces
  a `keyframes/<prev>/` ref, else is appended, + a "do not add doors/objects/people" sentence). Using the
  last frame as start frame for a new angle would kill the cut.
- Frame choice: the frame at the previous shot's EDIT-OUT point (not file end; H3 renders +0.2 s), latest of
  the last 4 frames within 85% of the sharpest (skips a motion-blurred final frame). Selected take, raw render.
- Cost: chained keyframes wait for the previous clip → `render` runs keyframes/videos in WAVES, i.e. more
  Qwen↔video model switches (≈30–60 s each). Only scenes with `location` are chained.
- Handheld-screen rule: phone/tablet prompts get "camera sees the BACK of the phone" (skipped for
  over-the-shoulder / insert / POV shots). TVs and letters are excluded (they may legitimately face camera).
- QC: `project qc` → `previews/qc/cuts_NN.png` (last|first frame per cut, same-location cuts in orange) +
  per-clip sheets. The agent Reads them all before assembling; the user's viewing remains the final gate.

## D16 — Upscaler for 2D: per-frame anime SR, not SeedVR2
- Incident: user saw a "filtered", blotchy look and ghosting on motion in the H3 videos. Bisected on
  una-peticion-especial v06 with frame-index-aligned crops (raw H3 1344×768 vs SeedVR2 3B 1080p vs export):
  assembly is NOT the cause (speed 1.0, `fps` filter never blends); raw H3 is clean; **SeedVR2 3B** repaints
  cel shading with photo texture (darker blotchy skin, heavy outlines) and its temporal processing doubles
  edges on motion (rail doubled + face smeared at frames 69–71).
- Fix: `realesr_animevideov3` (Real-ESRGAN, BSD-3, 2.5 MB; official GitHub release, sha256-pinned, converted
  to safetensors with weights_only load) applied per frame → cannot ghost, keeps flat colours/clean lines.
  Measured: 158 frames in 9.6 s (0.061 s/frame, 0.5 GB VRAM) vs SeedVR2 3B ≈150 s. Default `engine: anime` in
  `video.upscale`; `"upscaler": "seedvr2"` per scene for realistic footage only.
- Runs OUTSIDE ComfyUI (job kind `video.upscale_anime`, studio venv + spandrel): ComfyUI's
  ImageUpscaleWithModel keeps the whole 4× batch in RAM (~31 GB for 158 frames). Frames are streamed.
- Side finding: `.gitignore` had `models/`, which also ignored `src/studio/models/registry.py` (source!).
  Heavy dirs are now anchored (`/models/`, `/backends/`, ...).
- Remaining gap vs the best H3 anime online is upstream: native resolution (we render 1344×768 turbo) and
  keyframe art (Qwen Lightning = flat cel). Next levers, to be measured: H3 at a higher native resolution and
  an anime-specialised keyframe model.

## D17 — Small identity marks are pinned in post, not trusted to the video model
- Incident: Dani's mole was missing in 5 shots and, once painted on the keyframe, slid 59.5 px along a still face in c03. More seeds do not help.
- Fix: paint the mark on the keyframe (Qwen cannot place a few-pixel mark), then `studio video pin-mark` (src/studio/marks.py): track the face,
  erase the model's mark, redraw it at the same face point. c03: 59.5 -> 0.3 px. QC = drift relative to the FACE at the native frame rate.
- Not pinned when the head turns and the mouth-corner offset stays within ~5 px (a08, a11): a face-anchored pin lands on the mouth.

## D18 — Lip-sync: the original mix is the truth, the stem only drives the mouth
- Incidents: (1) the craft "stillness" suffix and a camera-sentence filter left a04/a06 without a singing instruction; the Scene validator now
  rejects stillness wording on lipsync scenes. (2) The separator lost 94.7-99.6 s of the voice; trusting the silent stem, the shot was made
  without singing. Whisper on the mix hears both lines.
- Fix: `Scene.vocals_at` drives the mouth with the same line from another chorus (offset measured on shared words: 51.27 s). The edit keeps the
  song. Tools: `scripts/whisper_window.py` (mix vs stem, >= 15 s window: short ones hallucinate) and `scripts/lipqc.py` (8 fps face vs voice).
- The default audio cut name is unchanged on purpose: renaming it would change job params and reset approved shots.

## D20 — MiniMax H3 is the default engine, but opt-in
- It gave the best camera adherence, identity and lip-sync in our tests on 16 GB, so a scene without `engine` means `h3`.
- Its community license excludes the EU, the UK, South Korea and the USA, for the weights and for the outputs. The code therefore
  refuses H3 until the operator sets `allow_restricted_models: true` (`configs/studio.yaml`, or `project.json` for one project).
- Every H3 output sidecar is tagged `restricted`. H3 is 24 fps native: no RIFE pass. See [LICENSING.md](LICENSING.md).
