"""Image flows: Qwen-Image-Edit-2511 (Apache-2.0) for keyframes with multi-reference identity.

0 references -> text-to-image (environments); 1-3 references -> place / pose / restyle the
character. Research note: >=3 references tends to blend features — prefer 1-2 strong refs
(character sheet + scene composition).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from ..comfy.graph import Graph
from .base import FlowSpec, register

M_QWEN_EDIT = "qwen_image_edit_2511_int8_convrot.safetensors"
L_QWEN_LIGHT4 = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
T_QWEN_VL = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
V_QWEN = "qwen_image_vae.safetensors"
QWEN_NEG_2D = ("3D render, photorealistic, realistic skin, photo, deformed face, extra fingers, bad hands, "
               "blurry, lowres, jpeg artifacts, watermark, text, signature, off-model, inconsistent eyes")


class QwenEditParams(BaseModel):
    prompt: str
    images: list[str] = Field(default_factory=list, max_length=3, description="0-3 reference images")
    negative: str = QWEN_NEG_2D
    width: int = Field(1664, multiple_of=16, ge=512, le=2560)
    height: int = Field(928, multiple_of=16, ge=512, le=2560)
    steps: int = Field(4, ge=1, le=80)
    cfg: float = Field(1.0, ge=1.0, le=10.0)
    shift: float = 3.1
    lightning: bool = True
    seed: Optional[int] = None
    batch: int = Field(1, ge=1, le=4)
    prefix: str = "studio/qwen"


def build_qwen_edit(p: QwenEditParams, stage) -> Graph:
    g = Graph()
    model = g.node("UNETLoader", unet_name=M_QWEN_EDIT, weight_dtype="default")
    if p.lightning:
        model = g.node("LoraLoaderModelOnly", model=model, lora_name=L_QWEN_LIGHT4, strength_model=1.0)
    model = g.node("ModelSamplingAuraFlow", model=model, shift=p.shift)
    model = g.node("CFGNorm", model=model, strength=1.0, pre_cfg=False)
    clip = g.node("CLIPLoader", clip_name=T_QWEN_VL, type="qwen_image", device="default")
    vae = g.node("VAELoader", vae_name=V_QWEN)
    refs = {f"image{i + 1}": g.node("LoadImage", image=stage(path))[0] for i, path in enumerate(p.images)}
    pos = g.node("TextEncodeQwenImageEditPlus", clip=clip, prompt=p.prompt, vae=vae, **refs)
    neg = g.node("TextEncodeQwenImageEditPlus", clip=clip, prompt=p.negative, vae=vae, **refs)
    if refs:
        pos = g.node("FluxKontextMultiReferenceLatentMethod", conditioning=pos,
                     reference_latents_method="index_timestep_zero")
        neg = g.node("FluxKontextMultiReferenceLatentMethod", conditioning=neg,
                     reference_latents_method="index_timestep_zero")
    latent = g.node("EmptySD3LatentImage", width=p.width, height=p.height, batch_size=p.batch)
    out = g.node("KSampler", model=model, seed=p.seed, steps=p.steps, cfg=p.cfg, sampler_name="euler",
                 scheduler="simple", positive=pos, negative=neg, latent_image=latent, denoise=1.0)
    g.node("SaveImage", images=g.node("VAEDecode", samples=out, vae=vae), filename_prefix=p.prefix)
    return g


register(FlowSpec(
    id="qwen_edit",
    version=1,
    task="image.edit",
    description="Qwen-Image-Edit-2511: keyframes from 0-3 reference images (0 = text-to-image)",
    params=QwenEditParams,
    build=build_qwen_edit,
    models=lambda p: ["qwen_edit_2511", "qwen25_vl_7b_fp8", "qwen_image_vae"]
    + (["qwen_edit_2511_lightning4"] if p.lightning else []),
    output_kind="image",
))
