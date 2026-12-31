# Benchmark report — RTX 5080 16 GB · Ryzen 9 9950X3D · 96 GB RAM · Windows 11

All numbers below were **measured on this machine** (2026-12-06) with fixed seeds (42 unless noted) and the
same Minemi keyframe/prompt per comparison. Reproduce with `studio benchmark run benchmarks/<suite>.yaml` (raw runs are not versioned; replace the image paths with yours).
Visual verdicts come from frame inspection (frames inspected via contact sheets); **lip-sync accuracy needs a human listening pass**.

Timing note: `gen s` = ComfyUI execution incl. model load when cold. From D14 onwards execution is measured
from ComfyUI's own timestamps (queue wait excluded). VRAM = device-wide peak (desktop ≈ 1.8–3.3 GB baseline).

## 1. Image (keyframes) — Qwen-Image-Edit-2511 int8
| case | gen s | VRAM MB | verdict |
|---|---|---|---|
| 2 refs, 1664×928, Lightning 4 steps (cold) | 70.1 | 15 355 | identity strong, flat cel look |
| 2 refs, Lightning 4 steps (warm) | 12–51 | 15 400 | **default** |
| 2 refs, 40 steps CFG 4 (cinematic) | 231.3 | 15 625 | richer light, but '=' clip became '≡' → not more faithful |
| scene + back-view refs (multi-ref continuity) | 31.0 | 15 575 | excellent scene continuity |

## 2. Image-to-video — Wan 2.2 A14B fp8 (+ lightx2v 4-step)
| case | res | frames | gen s | sampling | VRAM MB | RAM GB | verdict |
|---|---|---|---|---|---|---|---|
| draft | 832×480 | 81 @16 | 86.1 | — | 13 860 | 51.5 | identity OK, weak dolly-in |
| production, no Sage | 1280×720 | 81 | 240.5 | ~52 s/step | 15 691 | 65.7 | dolly-in works |
| production, **Sage auto** | 1280×720 | 81 | 235.7 (cold) | **24.5–27.6 s/step (×2.0)** | 15 903 | 69.0 | identical look → **default** |
| 7 s | 1280×720 | 113 | aborted | high 4m17s; low stalled >20 min | ~15 740 | 62 | memory thrash → unreliable |
| 10 s | 1280×720 | 161 | aborted | 396 → 2 004 s/step | ~15 800 | — | memory-bound (99 % util @ 90 W) |
| production, Sage, **warm** (orbit / dynamic / FLF2V) | 1280×720 | 81 | **126–129** | — | — | — | real-world production cost ≈ 2 min per 5 s clip |
| cinematic 20 st CFG 3.5, Sage | 1280×720 | 81 | 1 013 | ~49 s/step (2 evals) | — | — | warmer/painterly but **softer** than production |
| cinematic + **EasyCache 0.2** | 1280×720 | 81 | 517 (×1.96) | — | — | — | visibly blurrier → **off by default** |
| cinematic stage close-up (keyframe from Qwen) | 1280×720 | 81 | 1 004 | — | — | — | — |
| native 1080p (33 frames = 2 s) | 1920×1088 | 33 | 405 | — | — | — | cleanest, but ~4× cost/s and 81 frames won't fit |
| orbit camera | 1280×720 | 81 | 128.5 | — | — | — | true orbit (background parallax), identity kept |
| dynamic (spin/dance) | 1280×720 | 81 | 125.9 | — | — | — | no limb breakage; slight hand motion blur |
| FLF2V front → back | 1280×720 | 81 | 126.2 | — | — | — | end POSE reached; end FRAMING (wide/right third) not → keep compatible framings |
**Rules:** Wan shots ≤ 81 frames (5.06 s); production profile (lightx2v 4 steps + Sage) is the best quality/cost for
2D anime — cinematic is a different look, not better; EasyCache off; 1080p via 720p + per-frame anime SR
(SeedVR2 superseded for 2D, see §7 and D16).

## 3. LTX-2.3 22B fp8 (+ distill LoRA), 2-stage, 24 fps
| case | res | frames | gen s | VRAM MB | verdict |
|---|---|---|---|---|---|
| i2v 5 s | 1280×704 | 121 @24 | 142.3 | ~16 100 | on par with Wan, more hair motion, slight clip drift |
| i2v + full mix as audio, 5 s | 1280×704 | 121 | 123.8 | ~16 100 | motion follows music but **camera ignored the dolly-in** |
| image+audio→video (vocal stem) 8 s | 1280×704 | 193 | 175.5 (cold) | 16 182 | expressive singing, head motion; eyes invented (closed-eye keyframe) |

## 4. Singing lip-sync
| engine | res / fps | 8 s clip gen s | notes |
|---|---|---|---|
| InfiniteTalk (Wan 2.1 480p), no Sage | 832×480 @25 | 418.6 (cold) · 18 s/step | varied mouth shapes; golden eyes (closed-eye keyframe) |
| InfiniteTalk + Sage auto | 832×480 @25 | 269.8 · 13.3 s/step (×1.36) | same quality → profiles use Sage |
| LTX-2.3 ia2v | 1280×704 @24 | 175.5 | 2.4× faster, more performance motion |
| ⚠ MiniMax H3 + vocal guide (pilot s01, 5 s) | 1344×768 @24 | 232.2 | eye colour stable (eyes-open keyframe) |
Upscale of the 8 s InfiniteTalk clip to 1080p with SeedVR2 3B: 301.0 s — much sharper line art; tiny clip details can be hallucinated.

## 5. Character animation — Wan-Animate-2 distilled int8
| case | gen s | verdict |
|---|---|---|
| ref = portrait sheet, center-CROP (v1) | 187.2 | **bug:** only the waist survived the crop |
| ref fitted with padding (fix) | 175 (exec) | full body, poses match the driver; visible ref "card" edge + ghost legs inherited from the driver |
Recommendation: use a 16:9 full-body Qwen keyframe of the character in the target set as reference; clean driver clips.

## 6. ⚠ MiniMax H3 (license-gated, see docs/LICENSING.md)
| case | res | frames | gen s | VRAM MB | verdict |
|---|---|---|---|---|---|
| i2v turbo 8 st | 832×480 | 124 @24 | **88.0** | 15 907 | **best camera adherence** (dolly-in to close-up), identity perfect |
| i2v turbo 8 st | 1344×768 | 124 | 227.4 | 15 815 | same quality at higher res |
| i2v full 20 st | 1344×768 | 124 | 503.3 | 15 672 | **no visible gain over turbo** |
| r2v (refs only, no keyframe) turbo | 1344×768 | 124 | 243.4 | 15 949 | new composition, strong identity — skips the keyframe step |
| pilot s06 i2v 8 s | 1024×576 | 192 | 195.2 | — | 8 s shot without thrash (Wan can't) |
Pilot "Una petición especial" (25.52 s, 6 shots): videos 997 s + SeedVR2 893 s + assembly 17 s.
Verse 2 + chorus 2 (49.42 s, 10 shots incl. 4 lip-sync, Hugo male voice + Minemi female voice): videos 2 004 s +
SeedVR2 1 692 s → **≈ 75 s of GPU per second of finished 1080p video** with H3 turbo (keyframes extra, ~20 s each).
Projection for a 4-min song: ≈ 5 h unattended. Rules applied: voice↔character (enforced), crowd bokeh (auto).

## 7. Post
| case | gen s | notes |
|---|---|---|
| SeedVR2 3B 832×480→1920×1080, 225 frames | 301.0 | ~1.3 s/frame |
| SeedVR2 3B 1344×768→1080p, 124 frames | 137–162 | ~1.2 s/frame |
| SeedVR2 3B 1280×720→1920×1080, 81 frames | 109.0 (cold) | sharp, good |
| SeedVR2 7B 1280×720→1920×1080, 81 frames | 81.3 | slightly finer hair/choker detail → hero shots |
| **Real-ESRGAN animevideov3 per frame** 1344×768→1080p, 158 frames | **9.6** | 0.061 s/frame, 0.5 GB VRAM; clean cel lines, **no ghosting** → **2D default** (D16) |
| SeedVR2 3B on the same H3 clip (visual A/B) | ≈150 | photo texture on skin, heavy outlines, **doubled edges / smeared face on motion** |
| SeedVR2 3B 1080p→4K, 81 frames in one pass | **failed** | system RAM went critical (each 4K frame copy ≈ 8 GB for 81 frames, several copies) → Claude Code reaped the chain. 4K needs temporal segmentation (e.g. 17-frame segments + concat) — not implemented yet |
| RIFE 4.26 / FILM ×2 | *not run (chain stopped)* | |

## 8. Audio (CPU runs — GPU was busy with video benchmarks)
| task | input | time | notes |
|---|---|---|---|
| BS-RoFormer separation | 192 s song | 1 696 s CPU | use GPU in production |
| BS-RoFormer separation | 212 s song | 1 597 s CPU | |
| analysis + forced alignment + verification | 192 s | 135–248 s CPU | sections from Suno tags, verse-2 realigned 0.01→0.87 |
| analysis | 23.9 s excerpt | 13.4 s CPU | all lines ≥ 0.66 confidence |

## 9. Attention kernels (isolated, Wan-720p scale 1×75 600×40×128)
| kernel | ms | speedup | cos |
|---|---|---|---|
| PyTorch SDPA (bf16) | 2 625 | 1.0 | — |
| Sage `auto` | 384 | ×6.8 | 0.9992 |
| Sage `fp8_cuda++` | 388 | ×7.3 | 0.9992 |
| Sage `fp16_triton` | 563 | ×4.6 | 0.9999 |
| Sage `qk_int8_pv_fp16_cuda` | — | **crash: no sm_120 kernel** | — |

## Model choice by scene (summary)
- Default video: **Wan 2.2** (Apache-2.0, strong camera, ≤5 s) · or **LTX-2.3** for native 24 fps / audio-driven motion.
- Lip-sync: **InfiniteTalk** (most stable) vs **LTX-2.3 ia2v** (faster, more expressive) → a human listening pass decides.
- **H3** is the strongest on this hardware (quality, camera, identity, 8 s shots, R2V) but is territory-restricted: see docs/LICENSING.md.
