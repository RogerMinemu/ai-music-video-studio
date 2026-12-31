"""`studio gallery`: one local HTML page with every generated test clip / keyframe + its metadata."""

from __future__ import annotations

import html
import json
import os
import time
from pathlib import Path

MEDIA = {".mp4", ".webm", ".mov", ".png", ".jpg"}


def _meta(path: Path) -> dict:
    side = path.with_suffix(path.suffix + ".json")
    if side.exists():
        try:
            return json.loads(side.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def build(root: Path, out: Path) -> Path:
    sources = [root / "benchmarks" / "runs", root / "projects", root / "outputs"]
    items = []
    for src in sources:
        if not src.exists():
            continue
        for p in src.rglob("*"):
            if p.suffix.lower() not in MEDIA or "_sheet" in p.stem or p.stem.startswith("cmp_") \
                    or "editing" in p.parts or "input" in p.parts:
                continue
            m = _meta(p)
            if p.suffix.lower() in (".png", ".jpg") and not m:
                continue  # only generated images (with sidecars)
            items.append((p, m))
    items.sort(key=lambda x: x[0].stat().st_mtime, reverse=True)
    cards = []
    for p, m in items:
        rel = os.path.relpath(p, out.parent).replace("\\", "/")
        res = m.get("resources") or {}
        params = m.get("params") or {}
        is_video = p.suffix.lower() in (".mp4", ".webm", ".mov")
        media = (f'<video src="{rel}" controls loop muted preload="metadata"></video>' if is_video
                 else f'<a href="{rel}"><img src="{rel}" loading="lazy"></a>')
        badge = '<span class="warn">⚠ RESTRICTED · check terms</span>' if m.get("restricted") else ""
        details = " · ".join(x for x in [
            m.get("flow", ""), f"{m.get('comfy_seconds')} s" if m.get("comfy_seconds") else "",
            f"VRAM {res.get('vram_peak_mb')} MB" if res.get("vram_peak_mb") else "",
            f"seed {m.get('seed')}" if m.get("seed") is not None else "",
            f"{params.get('width')}×{params.get('height')}" if params.get("width") else "",
        ] if x)
        prompt = html.escape((params.get("prompt") or "")[:280])
        cards.append(f'<figure>{media}<figcaption><b>{html.escape(p.stem)}</b> {badge}<br>'
                     f'<small>{html.escape(details)}</small><br><small class="dim">{prompt}</small><br>'
                     f'<small class="dim">{html.escape(str(p.parent.relative_to(root)))}</small></figcaption></figure>')
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>AI Music Studio — gallery</title>
<style>body{{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:24px}}
h1{{font-weight:600}} .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:18px}}
figure{{margin:0;background:#1b1b1b;border-radius:10px;padding:10px}} video,img{{width:100%;border-radius:6px}}
small{{color:#bbb}} .dim{{color:#888}} .warn{{background:#7a1d1d;color:#fff;padding:1px 6px;border-radius:4px;font-size:12px}}</style>
</head><body><h1>AI Music Studio — gallery</h1>
<p class="dim">{len(items)} files · generated {time.strftime('%Y-%m-%d %H:%M')} · rebuild: <code>studio gallery</code></p>
<div class="grid">{''.join(cards)}</div></body></html>"""
    out.write_text(page, encoding="utf-8")
    return out
