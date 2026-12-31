"""Wan-family flows (native ComfyUI nodes): I2V / FLF2V (Wan 2.2 A14B) and InfiniteTalk lip-sync.

Hyper-parameters mirror the official ComfyUI v0.47 templates
(video_wan2_2_14B_i2v / _flf2v / video_wan2_1_infinitetalk); deviations are commented.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, model_validator

from ..comfy.graph import Graph, maybe_sage, save_video
from .base import FlowSpec, register

# Official Wan negative prompt MINUS "风格，作品，画作，画面" (style / artwork / painting / picture):
# those terms push the model away from illustrated looks and fight a 2D/anime character.
# Plus explicit anti-3D / anti-photoreal terms (keep the 2D design intact).
WAN_NEG_2D = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
    "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走，3D渲染，写实照片，真人，面部变形，五官错位，闪烁，水印，文字"
)

M_WAN22_HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
M_WAN22_LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
L_WAN22_HIGH = "Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_64_fp16.safetensors"
L_WAN22_LOW = "Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_64_fp16.safetensors"
T_UMT5 = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
V_WAN = "wan_2.1_vae.safetensors"


def _decode(g: Graph, latent, vae, tiled: bool):
    if tiled:
        return g.node("VAEDecodeTiled", samples=latent, vae=vae, tile_size=512, overlap=64,
                      temporal_size=64, temporal_overlap=8)
    return g.node("VAEDecode", samples=latent, vae=vae)


# =============================================================== Wan 2.2 I2V / FLF2V
class Wan22I2VParams(BaseModel):
    image: str = Field(description="start frame (keyframe) path")
    end_image: Optional[str] = Field(None, description="optional last frame -> first-last-frame mode")
    prompt: str
    negative: str = WAN_NEG_2D
    width: int = Field(1280, ge=256, le=1920, multiple_of=16)
    height: int = Field(720, ge=256, le=1920, multiple_of=16)
    frames: int = Field(81, ge=5, le=161, description="4n+1; 81 = 5.06 s at 16 fps")
    fps: float = 16.0
    steps: int = Field(4, ge=1, le=60)
    split: int = Field(2, ge=1, description="step where high-noise expert hands over to low-noise expert")
    cfg: float = Field(1.0, ge=1.0, le=10.0)
    shift: float = Field(5.0, ge=0.5, le=20.0)
    lightning: bool = Field(True, description="lightx2v 4-step distill LoRAs")
    lora_strength: float = 1.0
    seed: Optional[int] = None
    sage: str = "disabled"
    easycache: float = Field(0.0, ge=0.0, le=1.0, description="EasyCache reuse threshold (0 = off; ~0.2 typical)")
    tiled_decode: bool = False
    crf: float = 12.0
    prefix: str = "studio/wan22"

    @model_validator(mode="after")
    def _check(self):
        if (self.frames - 1) % 4:
            raise ValueError("frames must be 4n+1 (e.g. 49, 81, 121)")
        if self.split >= self.steps:
            raise ValueError("split must be < steps")
        return self


def build_wan22_i2v(p: Wan22I2VParams, stage) -> Graph:
    g = Graph()
    high = g.node("UNETLoader", unet_name=M_WAN22_HIGH, weight_dtype="default")
    low = g.node("UNETLoader", unet_name=M_WAN22_LOW, weight_dtype="default")
    if p.lightning:
        high = g.node("LoraLoaderModelOnly", model=high, lora_name=L_WAN22_HIGH, strength_model=p.lora_strength)
        low = g.node("LoraLoaderModelOnly", model=low, lora_name=L_WAN22_LOW, strength_model=p.lora_strength)
    high = maybe_sage(g, g.node("ModelSamplingSD3", model=high, shift=p.shift), p.sage)
    low = maybe_sage(g, g.node("ModelSamplingSD3", model=low, shift=p.shift), p.sage)
    if p.easycache > 0:
        high = g.node("EasyCache", model=high, reuse_threshold=p.easycache, start_percent=0.15, end_percent=0.95,
                      verbose=False)
        low = g.node("EasyCache", model=low, reuse_threshold=p.easycache, start_percent=0.15, end_percent=0.95,
                     verbose=False)
    clip = g.node("CLIPLoader", clip_name=T_UMT5, type="wan", device="default")
    vae = g.node("VAELoader", vae_name=V_WAN)
    pos = g.node("CLIPTextEncode", clip=clip, text=p.prompt)
    neg = g.node("CLIPTextEncode", clip=clip, text=p.negative)
    start = g.node("LoadImage", image=stage(p.image))
    if p.end_image:
        end = g.node("LoadImage", image=stage(p.end_image))
        enc = g.node("WanFirstLastFrameToVideo", positive=pos, negative=neg, vae=vae, width=p.width,
                     height=p.height, length=p.frames, batch_size=1, start_image=start[0], end_image=end[0])
    else:
        enc = g.node("WanImageToVideo", positive=pos, negative=neg, vae=vae, width=p.width, height=p.height,
                     length=p.frames, batch_size=1, start_image=start[0])
    k1 = g.node("KSamplerAdvanced", model=high, add_noise="enable", noise_seed=p.seed, steps=p.steps, cfg=p.cfg,
                sampler_name="euler", scheduler="simple", positive=enc[0], negative=enc[1], latent_image=enc[2],
                start_at_step=0, end_at_step=p.split, return_with_leftover_noise="enable")
    k2 = g.node("KSamplerAdvanced", model=low, add_noise="disable", noise_seed=0, steps=p.steps, cfg=p.cfg,
                sampler_name="euler", scheduler="simple", positive=enc[0], negative=enc[1], latent_image=k1,
                start_at_step=p.split, end_at_step=10000, return_with_leftover_noise="disable")
    save_video(g, _decode(g, k2, vae, p.tiled_decode), p.fps, p.prefix, p.crf)
    return g


register(FlowSpec(
    id="wan22_i2v",
    version=1,
    task="video.i2v",
    description="Wan 2.2 A14B image-to-video; pass end_image for first-last-frame (FLF2V)",
    params=Wan22I2VParams,
    build=build_wan22_i2v,
    models=lambda p: ["wan22_i2v_high", "wan22_i2v_low", "umt5_xxl_fp8", "wan21_vae"]
    + (["wan22_i2v_lightx2v_high", "wan22_i2v_lightx2v_low"] if p.lightning else []),
    oom_fallbacks=[{"tiled_decode": True}],
))


# =============================================================== Wan-Animate-2 (motion transfer)
M_ANIMATE2 = "wan_animate_2_distill_int8_convrot.safetensors"
CV_H = "clip_vision_h.safetensors"


def video_frames(path: str | Path) -> tuple[int, float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets,r_frame_rate", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    num, den = out[0].split("/")
    return int(out[1]), float(num) / float(den)


class Animate2Params(BaseModel):
    image: str = Field(description="character reference (full body for dance/body motion)")
    video: str = Field(description="driving video (motion source); its fps is kept")
    prompt: str = Field(description="character appearance + background description")
    pose_prompt: str = "参考视频中的人物在做动作"   # 'the person in the reference video moves' (template style)
    negative: str = WAN_NEG_2D
    width: int = Field(832, multiple_of=16)
    height: int = Field(480, multiple_of=16)
    max_frames: int = Field(241, description="cap on driving frames used (4n+1 enforced)")
    steps: int = 10
    pose_strength: float = 1.0
    reference_strength: float = 1.0
    context_windows: Optional[bool] = Field(None, description="None = auto (on when frames > 81)")
    ref_fit: str = Field("pad", pattern="^(pad|crop)$",
                         description="pad = fit whole reference (bug fix: crop cut a portrait sheet to the waist)")
    pad_color: str = Field("white", pattern="^(white|black)$")
    seed: Optional[int] = None
    sage: str = "disabled"
    tiled_decode: bool = False
    crf: float = 12.0
    prefix: str = "studio/animate2"


def build_animate2(p: Animate2Params, stage) -> Graph:
    n_src, _fps = video_frames(p.video)
    n = min(n_src, p.max_frames)
    n = n - ((n - 1) % 4)  # 4n+1
    g = Graph()
    model = g.node("UNETLoader", unet_name=M_ANIMATE2, weight_dtype="default")
    if p.context_windows if p.context_windows is not None else n > 81:
        model = g.node("ContextWindowsManual", model=model, context_length=21, context_overlap=8,
                       context_schedule="standard_static", context_stride=1, closed_loop=False,
                       fuse_method="pyramid", dim=2, freenoise=True, cond_retain_index_list="0",
                       split_conds_to_windows=False, latent_retain_index_list="", causal_window_fix=True)
    cached = g.node("WanAnimate2Cache", model=model, device="gpu", dtype="int8")
    sampling = maybe_sage(g, g.node("ModelSamplingSD3", model=cached, shift=5.0), p.sage)
    clip = g.node("CLIPLoader", clip_name=T_UMT5, type="wan", device="default")
    vae = g.node("VAELoader", vae_name=V_WAN)
    cv = g.node("CLIPVisionLoader", clip_name=CV_H)
    comps = g.node("GetVideoComponents", video=g.node("LoadVideo", file=stage(p.video)))
    dims = {"resize_type": "scale dimensions", "resize_type.width": p.width, "resize_type.height": p.height,
            "resize_type.crop": "center"}
    pose = g.node("ResizeImageMaskNode", input=comps[0], scale_method="area", **dims)
    pose = g.node("ImageFromBatch", image=pose, batch_index=0, length=n)
    ref_img = g.node("LoadImage", image=stage(p.image))[0]
    if p.ref_fit == "pad":
        ref = g.node("ResizeAndPadImage", image=ref_img, target_width=p.width, target_height=p.height,
                     padding_color=p.pad_color, interpolation="lanczos")
    else:
        ref = g.node("ResizeImageMaskNode", input=ref_img, scale_method="area", **dims)
    enc = g.node(
        "WanAnimate2ToVideo",
        positive=g.node("CLIPTextEncode", clip=clip, text=p.prompt),
        negative=g.node("CLIPTextEncode", clip=clip, text=p.negative),
        vae=vae, width=p.width, height=p.height, length=n, batch_size=1, video_frame_offset=0,
        pose_strength=p.pose_strength, pose_start_percent=0.0, pose_end_percent=1.0,
        reference_image_strength=p.reference_strength, reference_image=ref, pose_video=pose,
        clip_vision_output=g.node("CLIPVisionEncode", clip_vision=cv, image=ref, crop="none"),
        positive_pose=g.node("CLIPTextEncode", clip=clip, text=p.pose_prompt),
        clip_vision_output_pose=g.node("CLIPVisionEncode", clip_vision=cv, crop="none",
                                       image=g.node("ImageFromBatch", image=pose, batch_index=0, length=1)),
    )
    sampled = g.node("SamplerCustom", model=sampling, add_noise=True, noise_seed=p.seed, cfg=1.0,
                     positive=enc[0], negative=enc[1], sampler=g.node("KSamplerSelect", sampler_name="lcm"),
                     sigmas=g.node("BasicScheduler", model=cached, scheduler="simple", steps=p.steps, denoise=1.0),
                     latent_image=enc[2])
    trimmed = g.node("TrimVideoLatent", samples=sampled[0], trim_amount=enc[3])
    frames = _decode(g, trimmed, vae, p.tiled_decode)
    video = g.node("CreateVideo", images=frames, fps=comps[2])
    g.node("SaveVideo", video=video, filename_prefix=p.prefix,
           **{"format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode",
              "format.codec.encoding.crf": float(p.crf)})
    return g


register(FlowSpec(
    id="wan_animate2",
    version=1,
    task="video.animate",
    description="Wan-Animate-2 (distilled int8): animate the reference character with the motion of a driving video",
    params=Animate2Params,
    build=build_animate2,
    models=lambda p: ["wan_animate2_distill", "umt5_xxl_fp8", "wan21_vae", "clip_vision_h"],
    oom_fallbacks=[{"tiled_decode": True}, {"context_windows": True}],
))


# =============================================================== InfiniteTalk (singing lip-sync)
M_WAN21_480 = "Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors"
L_WAN21_480 = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
P_INFINITETALK = "wan2.1_infiniteTalk_single_fp16.safetensors"
A_WAV2VEC = "wav2vec2-chinese-base_fp16.safetensors"
IT_FPS = 25  # InfiniteTalk is trained at 25 fps (audio features are resampled 50 -> 25 Hz)


def audio_duration(path: str | Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


class InfiniteTalkParams(BaseModel):
    image: str = Field(description="character keyframe (face visible)")
    audio: str = Field(description="ISOLATED vocal stem for this shot (already trimmed)")
    prompt: str
    width: int = Field(832, multiple_of=16)
    height: int = Field(480, multiple_of=16)
    window: int = Field(81, description="frames per generation window (4n+1)")
    motion_frames: int = Field(9, ge=1, le=33)
    audio_scale: float = Field(1.0, ge=0.0, le=3.0)
    steps: int = 6
    cfg: float = 1.0
    seed: Optional[int] = None
    sage: str = "disabled"
    max_windows: int = Field(12, description="safety cap (~38 s); long takes drift in colour")
    tiled_decode: bool = False
    crf: float = 12.0
    prefix: str = "studio/infinitetalk"

    def frames_needed(self) -> int:
        return math.ceil(audio_duration(self.audio) * IT_FPS)

    def n_windows(self) -> int:
        frames_needed = self.frames_needed()
        if frames_needed <= self.window:
            return 1
        return 1 + math.ceil((frames_needed - self.window) / (self.window - self.motion_frames))


def build_infinitetalk(p: InfiniteTalkParams, stage) -> Graph:
    n = p.n_windows()
    if n > p.max_windows:
        raise ValueError(f"audio needs {n} windows > max_windows={p.max_windows}; split the shot")
    g = Graph()
    model = g.node("UNETLoader", unet_name=M_WAN21_480, weight_dtype="default")
    model = g.node("LoraLoaderModelOnly", model=model, lora_name=L_WAN21_480, strength_model=1.0)
    patch = g.node("ModelPatchLoader", name=P_INFINITETALK)
    clip = g.node("CLIPLoader", clip_name=T_UMT5, type="wan", device="default")
    vae = g.node("VAELoader", vae_name=V_WAN)
    pos = g.node("CLIPTextEncode", clip=clip, text=p.prompt)
    neg = g.node("ConditioningZeroOut", conditioning=pos)  # cfg 1 -> negative unused (official template)
    audio = g.node("LoadAudio", audio=stage(p.audio))
    aenc = g.node("AudioEncoderEncode", audio_encoder=g.node("AudioEncoderLoader", audio_encoder_name=A_WAV2VEC),
                  audio=audio)
    image = g.node("LoadImage", image=stage(p.image))
    sampler = g.node("KSamplerSelect", sampler_name="euler")

    frames = None
    for k in range(n):
        it = g.node("WanInfiniteTalkToVideo", mode="single_speaker", model=model, model_patch=patch,
                    positive=pos, negative=neg, vae=vae, width=p.width, height=p.height, length=p.window,
                    start_image=image[0], audio_encoder_output_1=aenc, motion_frame_count=p.motion_frames,
                    audio_scale=p.audio_scale, previous_frames=frames)
        m = maybe_sage(g, it[0], p.sage)
        guider = g.node("CFGGuider", model=m, positive=it[1], negative=it[2], cfg=p.cfg)
        sigmas = g.node("BasicScheduler", model=m, scheduler="normal", steps=p.steps, denoise=1.0)
        noise = g.node("RandomNoise", noise_seed=(p.seed or 0) + k)
        lat = g.node("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                     latent_image=it[3])
        dec = _decode(g, lat[0], vae, p.tiled_decode)
        if frames is None:
            frames = dec
        else:  # drop the re-generated motion-context frames, then append
            new = g.node("ImageFromBatch", image=dec, batch_index=it[4], length=4096)
            frames = g.node("ImageBatch", image1=frames, image2=new)
    # windows round up (e.g. 8.0 s audio -> 225 frames = 9.0 s): trim to the audio length
    frames = g.node("ImageFromBatch", image=frames, batch_index=0, length=p.frames_needed())
    save_video(g, frames, IT_FPS, p.prefix, p.crf, audio=audio)
    return g


register(FlowSpec(
    id="infinitetalk",
    version=1,
    task="lipsync",
    description="InfiniteTalk (Wan 2.1 480p) audio-driven talking/singing video from one image; chained windows",
    params=InfiniteTalkParams,
    build=build_infinitetalk,
    models=lambda p: ["wan21_i2v_480p", "wan21_lightx2v_480p", "infinitetalk_single", "wav2vec2_chinese_base",
                      "umt5_xxl_fp8", "wan21_vae"],
    oom_fallbacks=[{"tiled_decode": True}],
))
