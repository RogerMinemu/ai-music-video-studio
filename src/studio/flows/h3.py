"""MiniMax H3 flows (RESTRICTED: territorial license, opt-in, D20).

Mirrors the official templates video_minimax_h3_i2v / video_minimax_h3_r2v (native nodes):
joint audio+video latent, res_multistep sampler, BasicGuider (no CFG), 24 fps, length = 17n+5.
Every output is tagged `restricted` in its sidecar; `project render` refuses these flows until
allow_restricted_models is true (configs/studio.yaml, or project.json for one project).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from ..comfy.graph import Graph, save_video
from .base import FlowSpec, register

M_FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
M_REF2VA = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
T_H3 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
V_H3 = "minimax_h3_video_vae_int8_convrot.safetensors"
A_H3 = "minimax_h3_audio_vae_fp32.safetensors"
L_FL2V = "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"
L_REF2V = "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"
H3_FPS = 24


def h3_length(seconds: float) -> int:
    n = max(5, round(seconds * H3_FPS))
    return n + (5 - n % 17) % 17  # official template formula -> 17n+5


class H3Common(BaseModel):
    prompt: str
    seconds: float = Field(5.0, gt=0.2, le=15.0)
    width: int = Field(1344, multiple_of=32)
    height: int = Field(768, multiple_of=32)
    turbo: bool = Field(True, description="lightx2v 8-step turbo LoRA (8 steps) vs full model (20 steps)")
    steps: Optional[int] = None
    audio: Optional[str] = Field(None, description="soundtrack anchored at frame 0 (MiniMaxH3AddGuide): the video "
                                 "is generated to match it -> lip-sync / motion to music")
    audio_start: float = Field(0.0, ge=0.0, description="offset (s) into the audio file")
    seed: Optional[int] = None
    crf: float = 12.0
    prefix: str = "studio/h3"

    def n_steps(self) -> int:
        return self.steps or (8 if self.turbo else 20)


class H3I2VParams(H3Common):
    image: str = Field(description="first frame")
    end_image: Optional[str] = Field(None, description="optional last frame (FL2V)")


class H3R2VParams(H3Common):
    refs: list[str] = Field(min_length=1, max_length=4,
                            description="reference images; cite them in the prompt as <Picture 1>, <Picture 2>...")
    ref_image_size: Literal["match", "max"] = Field("match", description="'max' = best identity, several x slower")


def _audio_guide(g: Graph, cond, latent, p: H3Common, stage):
    if not p.audio:
        return cond
    audio = g.node("TrimAudioDuration", audio=g.node("LoadAudio", audio=stage(p.audio)),
                   start_index=p.audio_start, duration=h3_length(p.seconds) / H3_FPS)
    return g.node("MiniMaxH3AddGuide", positive=cond, latent=latent, frame_idx=0,
                  audio_vae=g.node("VAELoader", vae_name=A_H3), audio=audio)


def _sample_and_save(g: Graph, model, cond, latent, p: H3Common) -> None:
    sampled = g.node("SamplerCustomAdvanced", noise=g.node("RandomNoise", noise_seed=p.seed),
                     guider=g.node("BasicGuider", model=model, conditioning=cond),
                     sampler=g.node("KSamplerSelect", sampler_name="res_multistep"),
                     sigmas=g.node("BasicScheduler", model=model, scheduler="simple", steps=p.n_steps(), denoise=1.0),
                     latent_image=latent)
    frames = g.node("VAEDecode", samples=sampled[0], vae=g.node("VAELoader", vae_name=V_H3))
    audio = g.node("VAEDecodeAudio", samples=sampled[0], vae=g.node("VAELoader", vae_name=A_H3))
    save_video(g, frames, H3_FPS, p.prefix, p.crf, audio=audio)


def build_h3_i2v(p: H3I2VParams, stage) -> Graph:
    g = Graph()
    model = g.node("UNETLoader", unet_name=M_FL2VA, weight_dtype="default")
    if p.turbo:
        model = g.node("LoraLoaderModelOnly", model=model, lora_name=L_FL2V, strength_model=1.0)
    clip = g.node("CLIPLoader", clip_name=T_H3, type="minimax", device="default")
    enc = g.node("MiniMaxH3ImageToVideo", clip=clip, vae=g.node("VAELoader", vae_name=V_H3), prompt=p.prompt,
                 width=p.width, height=p.height, length=h3_length(p.seconds),
                 first_frame=g.node("LoadImage", image=stage(p.image))[0],
                 last_frame=g.node("LoadImage", image=stage(p.end_image))[0] if p.end_image else None)
    _sample_and_save(g, model, _audio_guide(g, enc[0], enc[1], p, stage), enc[1], p)
    return g


def build_h3_r2v(p: H3R2VParams, stage) -> Graph:
    g = Graph()
    model = g.node("UNETLoader", unet_name=M_REF2VA, weight_dtype="default")
    if p.turbo:
        model = g.node("LoraLoaderModelOnly", model=model, lora_name=L_REF2V, strength_model=1.0)
    clip = g.node("CLIPLoader", clip_name=T_H3, type="minimax", device="default")
    refs = {f"ref_images.ref_image_{i}": g.node("LoadImage", image=stage(r))[0] for i, r in enumerate(p.refs)}
    enc = g.node("MiniMaxH3ReferenceToVideo", clip=clip, prompt=p.prompt, width=p.width, height=p.height,
                 length=h3_length(p.seconds), ref_image_size=p.ref_image_size,
                 vae=g.node("VAELoader", vae_name=V_H3), audio_vae=g.node("VAELoader", vae_name=A_H3), **refs)
    _sample_and_save(g, model, _audio_guide(g, enc[0], enc[1], p, stage), enc[1], p)
    return g


_COMMON = ["h3_text_encoder", "h3_video_vae", "h3_audio_vae"]

register(FlowSpec(
    id="h3_i2v", version=1, task="video.i2v", restricted=True,
    description="[RESTRICTED: see docs/LICENSING.md] MiniMax H3 image-to-video / first-last frame",
    params=H3I2VParams, build=build_h3_i2v,
    models=lambda p: ["h3_fl2va", *_COMMON] + (["h3_fl2v_turbo8"] if p.turbo else []),
))
register(FlowSpec(
    id="h3_r2v", version=1, task="video.ref2v", restricted=True,
    description="[RESTRICTED: see docs/LICENSING.md] MiniMax H3 reference(s)-to-video",
    params=H3R2VParams, build=build_h3_r2v,
    models=lambda p: ["h3_ref2va", *_COMMON] + (["h3_ref2v_turbo8"] if p.turbo else []),
))
