"""Per-frame anime super-resolution (Real-ESRGAN animevideov3 via spandrel), streamed through ffmpeg.

Why not SeedVR2 for 2D (D16, measured on una-peticion-especial v06): SeedVR2 is a real-world video restorer —
it repaints cel shading with photo texture (blotchy skin, heavy outlines) and its temporal attention DOUBLES
edges on motion (ghosted rail, smeared face, frames 69-71). This model works on one frame at a time, so it
cannot ghost, keeps flat colours/clean lines, and runs ~0.06 s/frame with ~0.5 GB VRAM (SeedVR2 3B ~1 s/frame).
Runs outside ComfyUI: ComfyUI's ImageUpscaleWithModel would hold the whole 4x batch in RAM (~31 GB / 158 frames).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from .errors import InputError

MODELS = {"animevideov3": "realesr_animevideov3"}  # name -> models.yaml id


def upscale(src: Path, dst: Path, weights: Path, width: int = 1920, height: int = 1080, crf: float = 12.0,
            ) -> dict[str, Any]:
    import spandrel
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise InputError("anime upscale needs CUDA")
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "json", str(src)], capture_output=True, text=True, check=True).stdout)["streams"][0]
    w, h, fps = int(probe["width"]), int(probe["height"]), probe["r_frame_rate"]
    model = spandrel.ModelLoader().load_from_file(str(weights)).model.cuda().half().eval()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{width}x{height}", "-r", fps, "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a?",
                            "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p",
                            "-c:a", "copy", "-shortest", str(dst)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes, n, t0 = w * h * 3, 0, time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode():
            while True:
                buf = dec.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                x = torch.frombuffer(bytearray(buf), dtype=torch.uint8).cuda().view(h, w, 3).permute(2, 0, 1)[None]
                y = model(x.half() / 255.0).float()
                # aspect differs (e.g. 1344x768 -> 16:9.14): scale to cover, then centre-crop like the edit conform
                s = max(width / y.shape[-1], height / y.shape[-2])
                th, tw = max(height, round(y.shape[-2] * s)), max(width, round(y.shape[-1] * s))
                y = F.interpolate(y, size=(th, tw), mode="bicubic", antialias=True).clamp(0, 1)
                top, left = (th - height) // 2, (tw - width) // 2
                y = y[..., top:top + height, left:left + width]
                enc.stdin.write((y[0].permute(1, 2, 0) * 255.0).round().byte().cpu().numpy().tobytes())
                n += 1
    finally:
        enc.stdin.close()
        err = enc.stderr.read().decode(errors="replace")
        enc.wait()
        dec.wait()
    if enc.returncode != 0 or not n:
        raise InputError(f"anime upscale failed ({n} frames): {err[-800:]}")
    secs = time.perf_counter() - t0
    return {"frames": n, "seconds": round(secs, 1), "s_per_frame": round(secs / n, 3),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20), "width": width, "height": height}
