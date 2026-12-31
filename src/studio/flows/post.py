"""Post-production flows: SeedVR2 video upscaling and RIFE/FILM frame interpolation (native nodes)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from ..comfy.graph import Graph, save_video
from .base import FlowSpec, register

SEEDVR2 = {"3b": "seedvr2_3b_int8_convrot.safetensors", "7b": "seedvr2_7b_int8_convrot.safetensors"}
V_SEEDVR2 = "seedvr2_ema_vae_fp16.safetensors"
INTERP = {"rife": "rife_v4.26.safetensors", "film": "film_net_fp16.safetensors"}


class SeedVR2Params(BaseModel):
    video: str
    width: int = Field(1920, multiple_of=2)
    height: int = Field(1080, multiple_of=2)
    model: Literal["3b", "7b"] = "3b"
    color_correction: Literal["none", "lab", "wavelet", "adain"] = "lab"
    chunk_frames: Optional[int] = Field(None, description="4n+1 frames per temporal chunk; None = auto (fits VRAM)")
    seed: Optional[int] = None
    crf: float = 12.0
    prefix: str = "studio/seedvr2"


def build_seedvr2(p: SeedVR2Params, stage) -> Graph:
    g = Graph()
    comps = g.node("GetVideoComponents", video=g.node("LoadVideo", file=stage(p.video)))
    resized = g.node("ResizeImageMaskNode", input=comps[0], scale_method="lanczos",
                     **{"resize_type": "scale dimensions", "resize_type.width": p.width,
                        "resize_type.height": p.height, "resize_type.crop": "center"})
    vae = g.node("VAELoader", vae_name=V_SEEDVR2)
    unet = g.node("UNETLoader", unet_name=SEEDVR2[p.model], weight_dtype="default")
    latent = g.node("VAEEncode", pixels=g.node("SeedVR2Preprocess", resized_images=resized), vae=vae)
    chunk_args = ({"chunking_mode": "manual", "chunking_mode.frames_per_chunk": p.chunk_frames}
                  if p.chunk_frames else {"chunking_mode": "auto"})
    chunk = g.node("SeedVR2TemporalChunk", latent=latent, temporal_overlap=0, **chunk_args)
    cond = g.node("SeedVR2Conditioning", model=unet, vae_conditioning=chunk[0])
    sampled = g.node("KSampler", model=unet, seed=p.seed, steps=1, cfg=1.0, sampler_name="euler",
                     scheduler="simple", positive=cond[0], negative=cond[1], latent_image=chunk[0], denoise=1.0)
    merged = g.node("SeedVR2TemporalMerge", latents=sampled, temporal_overlap=chunk[1])
    decoded = g.node("VAEDecode", samples=merged, vae=vae)
    final = g.node("SeedVR2PostProcessing", images=decoded, original_resized_images=resized,
                   color_correction_method=p.color_correction)
    video = g.node("CreateVideo", images=final, fps=comps[2], audio=comps[1])
    g.node("SaveVideo", video=video, filename_prefix=p.prefix,
           **{"format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode",
              "format.codec.encoding.crf": float(p.crf)})
    return g


register(FlowSpec(
    id="seedvr2_upscale",
    version=1,
    task="video.upscale",
    description="SeedVR2 one-step diffusion video upscaler (3B fast / 7B best) to an exact resolution",
    params=SeedVR2Params,
    build=build_seedvr2,
    models=lambda p: [f"seedvr2_{p.model}", "seedvr2_vae"],
    oom_fallbacks=[{"chunk_frames": 13}, {"chunk_frames": 5}],
))


class InterpolateParams(BaseModel):
    video: str
    model: Literal["rife", "film"] = "rife"
    multiplier: int = Field(2, ge=2, le=8)
    source_fps: float = Field(16.0, description="fps of the input clip")
    crf: float = 12.0
    prefix: str = "studio/interp"


def build_interpolate(p: InterpolateParams, stage) -> Graph:
    g = Graph()
    comps = g.node("GetVideoComponents", video=g.node("LoadVideo", file=stage(p.video)))
    model = g.node("FrameInterpolationModelLoader", model_name=INTERP[p.model])
    frames = g.node("FrameInterpolate", interp_model=model, images=comps[0], multiplier=p.multiplier)
    save_video(g, frames, p.source_fps * p.multiplier, p.prefix, p.crf)
    return g


register(FlowSpec(
    id="interpolate",
    version=1,
    task="video.interpolate",
    description="Frame interpolation x2..x8 (RIFE 4.26 fast, FILM for large motion). Never across cuts.",
    params=InterpolateParams,
    build=build_interpolate,
    models=lambda p: ["rife_426" if p.model == "rife" else "film_net"],
))
