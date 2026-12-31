"""Flow = versioned Python builder of a ComfyUI graph + parameter schema.

Why code instead of static JSON templates: several pipelines are dynamic (InfiniteTalk needs
N chained windows depending on audio length; optional LoRA / Sage / end-frame branches).
Reproducibility comes from recording, for every output, the flow id+version, the validated
params, the seed, and the exact rendered API graph (sidecar JSON next to the media file).
"""

from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .. import config, log
from ..comfy.client import ComfyClient
from ..comfy.graph import Graph
from ..errors import InputError
from ..models import registry
from ..monitor import ResourceMonitor

_log = log.get("flows")

Stager = Callable[[Path], str]


@dataclass
class FlowSpec:
    id: str
    version: int
    task: str
    description: str
    params: type[BaseModel]
    build: Callable[[Any, Stager], Graph]
    models: Callable[[Any], list[str]]
    output_kind: str = "video"                       # video | image
    oom_fallbacks: list[dict[str, Any]] = field(default_factory=list)
    restricted: bool = False                         # license-gated, preserve provenance


REGISTRY: dict[str, FlowSpec] = {}


def register(spec: FlowSpec) -> FlowSpec:
    REGISTRY[spec.id] = spec
    return spec


def get(flow_id: str) -> FlowSpec:
    from . import load_all  # noqa: F401 - populate registry

    if flow_id not in REGISTRY:
        raise InputError(f"unknown flow '{flow_id}'. Available: {sorted(REGISTRY)}")
    return REGISTRY[flow_id]


def validate(spec: FlowSpec, values: dict[str, Any], oom_level: int = 0) -> BaseModel:
    merged = dict(values)
    for fb in spec.oom_fallbacks[:oom_level]:
        merged.update(fb)
    if merged.get("seed") in (None, -1):
        merged["seed"] = random.randint(0, 2**48)
    try:
        return spec.params(**merged)
    except ValidationError as exc:
        raise InputError(f"{spec.id}: invalid params:\n{exc}") from exc


@dataclass
class FlowResult:
    files: list[Path]
    meta: dict[str, Any]


def run(
    spec: FlowSpec,
    values: dict[str, Any],
    out_dir: Path,
    name: str,
    client: ComfyClient,
    oom_level: int = 0,
    comfy_pid: int | None = None,
) -> FlowResult:
    """Validate -> require models -> build -> execute -> move outputs -> write sidecar."""
    cfg = config.load()
    params = validate(spec, values, oom_level)
    registry.require(spec.models(params), cfg.models_dir)

    run_tag = time.strftime("%Y%m%d-%H%M%S")
    prefix = f"studio/{run_tag}_{name}"
    if hasattr(params, "prefix"):
        params.prefix = prefix  # type: ignore[attr-defined]
    graph = spec.build(params, lambda p: client.stage_input(Path(p)))
    api = graph.to_api()

    with ResourceMonitor(pid=comfy_pid) as mon:
        result = client.run(api)
    produced = [f for f in result.files if f.exists() and "/temp/" not in f.as_posix()]
    if not produced:
        produced = [f for f in result.files if f.exists()]
    if not produced:
        raise InputError(f"{spec.id}: graph finished but produced no files (outputs={list(result.outputs)})")

    out_dir.mkdir(parents=True, exist_ok=True)
    final: list[Path] = []
    for i, src in enumerate(produced):
        suffix = f"_{i}" if len(produced) > 1 else ""
        dst = _unique(out_dir / f"{name}{suffix}{src.suffix}")
        shutil.move(str(src), dst)
        final.append(dst)

    meta = {
        "flow": spec.id,
        "flow_version": spec.version,
        "task": spec.task,
        "graph_sha256": graph.sha256(),
        "params": json.loads(params.model_dump_json()),
        "seed": getattr(params, "seed", None),
        "models": spec.models(params),
        "prompt_id": result.prompt_id,
        "comfy_seconds": result.exec_seconds if result.exec_seconds is not None else round(result.seconds, 2),
        "wall_seconds": round(result.seconds, 2),
        "queue_wait_seconds": (round(result.seconds - result.exec_seconds, 2)
                               if result.exec_seconds is not None else None),
        "resources": mon.peaks.as_dict(),
        "oom_level": oom_level,
        "restricted": spec.restricted,
        **({"license_note": "RESTRICTED model. Check docs/LICENSING.md before using or sharing this output."}
           if spec.restricted else {}),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "outputs": [str(p) for p in final],
    }
    for p in final:
        sidecar = p.with_suffix(p.suffix + ".json")
        sidecar.write_text(json.dumps({**meta, "graph": api}, indent=2, ensure_ascii=False), encoding="utf-8")
    _log.info("flow done", flow=spec.id, seconds=meta["comfy_seconds"],
              vram_peak_mb=meta["resources"].get("vram_peak_mb"), files=len(final))
    return FlowResult(files=final, meta=meta)


def _unique(path: Path) -> Path:
    """Never overwrite an existing take: append _v2, _v3..."""
    if not path.exists():
        return path
    n = 2
    while True:
        cand = path.with_name(f"{path.stem}_v{n}{path.suffix}")
        if not cand.exists():
            return cand
        n += 1


def export_snapshot(spec: FlowSpec, values: dict[str, Any], dest_dir: Path) -> Path:
    """Write the rendered API graph (with placeholder inputs) for manual use in the ComfyUI UI."""
    params = validate(spec, values)
    graph = spec.build(params, lambda p: f"studio/{Path(p).name}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{spec.id}_v{spec.version}.api.json"
    path.write_text(json.dumps(graph.to_api(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path
