"""Glue between the durable job queue and the flows / local tools.

Job kinds:
  flow            -> run a ComfyUI flow   params: {flow, values, out_dir, name}
  audio.separate  -> vocal/instrumental stems (studio.audio.separate)
  audio.analyze   -> music_analysis.json   (studio.audio.analyze)
  video.upscale_anime -> per-frame anime SR (studio.upscale_anime)  params: {video, out_dir, name, width, height}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import config, log
from .comfy import server
from .jobs import runner
from .jobs.runner import HandlerResult, RunContext
from .jobs.store import JobStore

_log = log.get("tasks")
_hooks_installed = False


def _install_hooks() -> None:
    global _hooks_installed
    if _hooks_installed:
        return
    cfg = config.load()

    def free_vram() -> None:
        c = server.client(cfg)
        if c.alive():
            c.free(unload_models=True)

    runner.on_oom(free_vram)
    _hooks_installed = True


FAMILY = {"wan22_i2v": "wan", "infinitetalk": "wan", "wan_animate2": "wan", "ltx23": "ltx", "h3_i2v": "h3",
          "h3_r2v": "h3", "qwen_edit": "qwen", "seedvr2_upscale": "seedvr2", "interpolate": None}


def _switch_family(cfg, client, flow_id: str) -> None:
    """Preventive hygiene: unload ComfyUI models when the model family changes, so big families (H3 ~58 GB,
    LTX ~38 GB, Wan ~45 GB) never stack up in the 96 GB RAM cache. (Note: an apparent 6x Animate slowdown
    was NOT caused by RAM — RAM peaked at 62 GB in both runs — but by queue wait behind a concurrent job;
    see docs/DECISIONS.md D14.)"""
    fam = FAMILY.get(flow_id, flow_id)
    if fam is None:  # tiny models (interpolation) never trigger a flush
        return
    marker = cfg.logs_dir / "comfy_last_family.txt"
    last = marker.read_text().strip() if marker.exists() else ""
    if last and last != fam:
        _log.info("model family switch -> freeing ComfyUI models", previous=last, next=fam)
        client.free(unload_models=True)
    marker.write_text(fam)


@runner.handler("flow")
def _flow_handler(params: dict[str, Any], ctx: RunContext) -> HandlerResult:
    from .flows import base as flows

    cfg = config.load()
    spec = flows.get(params["flow"])
    client = server.ensure(cfg)
    _switch_family(cfg, client, spec.id)
    res = flows.run(spec, params.get("values", {}), Path(params["out_dir"]), params["name"], client,
                    oom_level=ctx.oom_level, comfy_pid=server.running_pid(cfg))
    return HandlerResult(outputs=[str(p) for p in res.files], meta=res.meta)


@runner.handler("audio.separate")
def _separate_handler(params: dict[str, Any], ctx: RunContext) -> HandlerResult:
    from .audio import separate

    _free_comfy_vram()
    stems = separate.separate(Path(params["input"]), Path(params["out_dir"]), params.get("model"))
    return HandlerResult(outputs=[str(p) for p in stems.values()], meta={"stems": {k: str(v) for k, v in stems.items()}})


@runner.handler("audio.analyze")
def _analyze_handler(params: dict[str, Any], ctx: RunContext) -> HandlerResult:
    from .audio import analyze

    _free_comfy_vram()
    out = analyze.analyze(Path(params["input"]), Path(params["out"]), lyrics=params.get("lyrics"),
                          vocals=params.get("vocals"), language=params.get("language", "es"))
    return HandlerResult(outputs=[str(out)])


@runner.handler("video.upscale_anime")
def _anime_upscale_handler(params: dict[str, Any], ctx: RunContext) -> HandlerResult:
    return anime_upscale(params)


def anime_upscale(params: dict[str, Any]) -> HandlerResult:
    """Per-frame anime SR outside ComfyUI (see upscale_anime.py). Sidecar JSON like the flows'."""
    import json
    import time

    from . import upscale_anime
    from .flows.base import _unique
    from .models import registry

    cfg = config.load()
    model = params.get("model", "animevideov3")
    spec = registry.get(upscale_anime.MODELS[model])
    registry.require([spec.id], cfg.models_dir)
    _free_comfy_vram()
    out = _unique(Path(params["out_dir"]) / f"{params['name']}.mp4")
    meta = upscale_anime.upscale(Path(params["video"]), out, spec.local_path(cfg.models_dir),
                                 int(params.get("width", 1920)), int(params.get("height", 1080)),
                                 float(params.get("crf", 12.0)))
    sidecar = {"flow": "anime_upscale", "version": 1, "params": {**params, "model": model}, **meta,
               "license": spec.license, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(str(out) + ".json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")
    return HandlerResult(outputs=[str(out)], meta=meta)


def _free_comfy_vram() -> None:
    """GPU tools outside ComfyUI must not fight it for VRAM."""
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":  # CPU-only run: leave ComfyUI alone
        return
    c = server.client(config.load())
    if c.alive():
        c.free(unload_models=True)


def global_store() -> JobStore:
    return JobStore(config.load().logs_dir / "jobs.db")


def run_flow(flow_id: str, values: dict[str, Any], out_dir: Path, name: str,
             store: JobStore | None = None, key: str | None = None, group: str | None = None,
             force: bool = False) -> dict[str, Any]:
    """Queue + execute one flow through the durable store (cache-aware, retry-aware)."""
    _install_hooks()
    cfg = config.load()
    store = store or global_store()
    key = key or f"adhoc/{name}"
    job = store.put(key, "flow", {"flow": flow_id, "values": values, "out_dir": str(out_dir), "name": name},
                    group=group)
    if force and job.status == "done":
        store.reset(key)
        job = store.get(key)
    result = runner.run_job(store, job, cfg.jobs.max_attempts, cfg.jobs.oom_max_attempts)
    return result.to_dict()
