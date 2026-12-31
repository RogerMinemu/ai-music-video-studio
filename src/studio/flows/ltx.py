"""LTX-2.3 (22B, audio+video joint model) flows, mirroring the official video_ltx2_3_ia2v template.

Two stages: half-resolution generation (8 manual sigmas) -> x2 latent upsampler -> refine
(3 sigmas). With `audio`, the audio latent is encoded and frozen (noise mask 0) so the video is
generated *conditioned on* that audio (image+audio -> video: lip-sync / motion to music).
Without audio, an empty audio latent is generated and later discarded (studio muxes the song).
License: LTX-2 community license (free under USD 10M revenue; no territorial exclusion).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from ..comfy.graph import Graph, maybe_sage, save_video
from .base import FlowSpec, register

C_LTX = "ltx-2.3-22b-dev-fp8.safetensors"
L_DISTILL = "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"
T_GEMMA = "gemma_3_12B_it_fp4_mixed.safetensors"
U_X2 = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
# Official negative contains "cartoon" — removed: it fights a 2D/anime character.
LTX_NEG_2D = ("pc game, console game, video game, ugly, deformed face, distorted features, 3D render, "
              "photorealistic, blurry, low quality, watermark, text, flicker")
SIGMAS_1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
SIGMAS_2 = "0.85, 0.7250, 0.4219, 0.0"


class LTXParams(BaseModel):
    image: str
    prompt: str
    audio: Optional[str] = Field(None, description="vocal stem or mix -> image+audio-to-video")
    audio_start: float = 0.0
    negative: str = LTX_NEG_2D
    width: int = Field(1280, multiple_of=64)
    height: int = Field(704, multiple_of=64, description="multiple of 64 so stage 1 (half) is /32")
    seconds: float = Field(5.0, gt=0.5, le=20.0)
    fps: int = 24
    image_strength: float = Field(0.7, ge=0.0, le=1.0, description="stage-1 adherence to the start image")
    distill_strength: float = 0.5
    sigmas_1: str = SIGMAS_1
    sigmas_2: str = SIGMAS_2
    seed: Optional[int] = None
    sage: str = "disabled"
    crf: float = 12.0
    prefix: str = "studio/ltx23"

    def frames(self) -> int:
        n = round(self.seconds * self.fps)
        return (n // 8) * 8 + 1  # LTX needs 8n+1 frames


def build_ltx(p: LTXParams, stage) -> Graph:
    g = Graph()
    ckpt = g.node("CheckpointLoaderSimple", ckpt_name=C_LTX)
    model = g.node("LoraLoaderModelOnly", model=ckpt[0], lora_name=L_DISTILL, strength_model=p.distill_strength)
    model = maybe_sage(g, model, p.sage)
    vae = ckpt[2]
    te = g.node("LTXAVTextEncoderLoader", text_encoder=T_GEMMA, ckpt_name=C_LTX, device="default")
    pos = g.node("CLIPTextEncode", clip=te, text=p.prompt)
    neg = g.node("CLIPTextEncode", clip=te, text=p.negative)
    cond = g.node("LTXVConditioning", positive=pos, negative=neg, frame_rate=float(p.fps))
    img = g.node("ResizeImageMaskNode", input=g.node("LoadImage", image=stage(p.image))[0], scale_method="lanczos",
                 **{"resize_type": "scale dimensions", "resize_type.width": p.width,
                    "resize_type.height": p.height, "resize_type.crop": "center"})
    pre = g.node("LTXVPreprocess", image=img, img_compression=18)
    length = p.frames()
    empty = g.node("EmptyLTXVLatentVideo", width=p.width // 2, height=p.height // 2, length=length, batch_size=1)
    v1 = g.node("LTXVImgToVideoInplace", vae=vae, image=pre, latent=empty, strength=p.image_strength, bypass=False)
    audio_vae = g.node("LTXVAudioVAELoader", ckpt_name=C_LTX)
    if p.audio:
        audio = g.node("TrimAudioDuration", audio=g.node("LoadAudio", audio=stage(p.audio)),
                       start_index=p.audio_start, duration=length / p.fps)
        alat = g.node("SetLatentNoiseMask", samples=g.node("LTXVAudioVAEEncode", audio=audio, audio_vae=audio_vae),
                      mask=g.node("SolidMask", value=0.0, width=p.width, height=p.height))
    else:
        alat = g.node("LTXVEmptyLatentAudio", frames_number=length, frame_rate=p.fps, batch_size=1,
                      audio_vae=audio_vae)
    sampler = g.node("KSamplerSelect", sampler_name="euler")
    s1 = g.node("SamplerCustomAdvanced", noise=g.node("RandomNoise", noise_seed=p.seed),
                guider=g.node("CFGGuider", model=model, positive=cond[0], negative=cond[1], cfg=1.0),
                sampler=sampler, sigmas=g.node("ManualSigmas", sigmas=p.sigmas_1),
                latent_image=g.node("LTXVConcatAVLatent", video_latent=v1, audio_latent=alat))
    sep1 = g.node("LTXVSeparateAVLatent", av_latent=s1[0])
    up = g.node("LTXVLatentUpsampler", samples=sep1[0],
                upscale_model=g.node("LatentUpscaleModelLoader", model_name=U_X2), vae=vae)
    v2 = g.node("LTXVImgToVideoInplace", vae=vae, image=pre, latent=up, strength=1.0, bypass=False)
    crop = g.node("LTXVCropGuides", positive=cond[0], negative=cond[1], latent=sep1[0])
    s2 = g.node("SamplerCustomAdvanced", noise=g.node("RandomNoise", noise_seed=(p.seed or 0) + 1),
                guider=g.node("CFGGuider", model=model, positive=crop[0], negative=crop[1], cfg=1.0),
                sampler=sampler, sigmas=g.node("ManualSigmas", sigmas=p.sigmas_2),
                latent_image=g.node("LTXVConcatAVLatent", video_latent=v2, audio_latent=sep1[1]))
    sep2 = g.node("LTXVSeparateAVLatent", av_latent=s2[0])
    frames = g.node("VAEDecodeTiled", samples=sep2[0], vae=vae, tile_size=768, overlap=64,
                    temporal_size=4096, temporal_overlap=4)
    out_audio = g.node("LTXVAudioVAEDecode", samples=sep2[1], audio_vae=audio_vae)
    save_video(g, frames, p.fps, p.prefix, p.crf, audio=out_audio)
    return g


register(FlowSpec(
    id="ltx23",
    version=1,
    task="video.i2v.av",
    description="LTX-2.3 22B image-to-video at 24 fps (2-stage, x2 latent upscale); add audio= for image+audio-to-video",
    params=LTXParams,
    build=build_ltx,
    models=lambda p: ["ltx23_dev_fp8", "ltx23_distill_lora", "gemma3_12b_fp4", "ltx23_upscaler_x2"],
))
