"""Minimal builder for ComfyUI API-format graphs.

    g = Graph()
    unet = g.node("UNETLoader", unet_name="x.safetensors", weight_dtype="default")
    lora = g.node("LoraLoaderModelOnly", model=unet, lora_name="l.safetensors", strength_model=1.0)
    enc = g.node("WanImageToVideo", ...)
    g.node("KSamplerAdvanced", positive=enc[0], negative=enc[1], latent_image=enc[2], ...)

A node handle used directly means output 0; `handle[i]` selects output i.
Nested dynamic-combo inputs use dotted keys; pass them with `**{"format.codec": "h264"}`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Out:
    node_id: str
    index: int

    def ref(self) -> list:
        return [self.node_id, self.index]


@dataclass(frozen=True)
class Node:
    node_id: str

    def __getitem__(self, index: int) -> Out:
        return Out(self.node_id, index)

    def ref(self) -> list:
        return [self.node_id, 0]


class Graph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._next = 1

    def node(self, class_type: str, _title: str | None = None, **inputs: Any) -> Node:
        nid = str(self._next)
        self._next += 1
        resolved = {k: (v.ref() if isinstance(v, (Node, Out)) else v) for k, v in inputs.items() if v is not None}
        self.nodes[nid] = {"class_type": class_type, "inputs": resolved, "_meta": {"title": _title or class_type}}
        return Node(nid)

    def to_api(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.nodes))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.nodes, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- common sub-graphs
def save_video(g: Graph, images: Node | Out, fps: float, prefix: str, crf: float = 12.0,
               audio: Node | Out | None = None) -> Node:
    """H.264 near-lossless intermediate (crf 12). Final delivery encoding happens in studio.edit."""
    video = g.node("CreateVideo", images=images, fps=float(fps), audio=audio)
    return g.node(
        "SaveVideo",
        video=video,
        filename_prefix=prefix,
        **{
            "format": "mp4",
            "format.codec": "h264",
            "format.codec.encoding": "re-encode",
            "format.codec.encoding.crf": float(crf),
        },
    )


# Measured on the RTX 5080 (sm_120) with sageattention 2.2.0 post6 cu130 at Wan-720p scale:
#   auto x6.8 · fp8_cuda++ x7.3 · fp8_cuda x6.1 · fp16_triton x4.6 (all cos 0.999+)
#   sageattn_qk_int8_pv_fp16_cuda -> "no kernel image for this device" -> ComfyUI fatal abort.
SAGE_SAFE = {"auto", "sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda++", "sageattn_qk_int8_pv_fp16_triton"}


def maybe_sage(g: Graph, model: Node | Out, sage: str) -> Node | Out:
    """Patch attention with SageAttention via KJNodes (only kernels verified on this GPU)."""
    if not sage or sage == "disabled":
        return model
    if sage not in SAGE_SAFE:
        from ..errors import InputError

        raise InputError(f"sage='{sage}' is not verified on this GPU (fp16_cuda has no sm_120 kernel and "
                         f"crashes ComfyUI). Use one of {sorted(SAGE_SAFE)} or 'disabled'.")
    return g.node("PathchSageAttentionKJ", model=model, sage_attention=sage, allow_compile=False)
