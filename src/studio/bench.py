"""Reproducible benchmark runner.

Suite file (YAML):
  defaults: {seed: 42}
  inputs: {kf: path, ...}                  # named inputs, referenced as "@kf" in params
  cases:
    - id: i2v_720p_5s_prod
      flow: wan22_i2v
      profile: [video.i2v, production]     # optional profile merge
      params: {image: "@kf", prompt: "..."}
      tags: [i2v, 720p]

Each case runs through the durable job store of the run directory, so an interrupted
benchmark resumes where it stopped. Results: results.jsonl + contact sheets + REPORT.md table.
Only measured-on-this-machine numbers are written here; external numbers do not belong here.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from . import config, log
from .jobs.store import JobStore
from .monitor import gpu_snapshot
from .profiles import resolve
from .tasks import run_flow

_log = log.get("bench")


def _resolve_refs(value: Any, inputs: dict[str, str], base: Path, store: JobStore | None = None) -> Any:
    if isinstance(value, str) and value.startswith("@case:"):
        job = store.get(f"bench/{value[6:]}") if store else None
        if not job or job.status != "done" or not job.outputs:
            raise KeyError(f"{value}: referenced case has no output (run it first)")
        return job.outputs[0]
    if isinstance(value, str) and value.startswith("@"):
        key = value[1:]
        if key not in inputs:
            raise KeyError(f"unknown input reference {value}")
        p = Path(inputs[key])
        return str(p if p.is_absolute() else (base / p).resolve())
    if isinstance(value, list):
        return [_resolve_refs(v, inputs, base, store) for v in value]
    return value


def probe(path: Path) -> dict[str, Any]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, check=True)
        d = json.loads(out.stdout)
        s = (d.get("streams") or [{}])[0]
        num, den = (s.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
        return {"width": s.get("width"), "height": s.get("height"),
                "fps": round(float(num) / float(den or 1), 3) if float(den or 1) else None,
                "frames": int(s["nb_frames"]) if s.get("nb_frames", "N/A").isdigit() else None,
                "duration_s": round(float(d.get("format", {}).get("duration", 0) or 0), 3)}
    except Exception:  # noqa: BLE001
        return {}


def contact_sheet(video: Path, out: Path, cols: int = 3, rows: int = 3, width: int = 416) -> Path | None:
    info = probe(video)
    frames = info.get("frames") or 0
    if not frames:
        return None
    step = max(1, frames // (cols * rows))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf",
                    f"select='not(mod(n\\,{step}))',scale={width}:-1,tile={cols}x{rows}:padding=4",
                    "-frames:v", "1", str(out)], check=False)
    return out if out.exists() else None


def run_suite(suite_path: Path, run_dir: Path | None = None, only: list[str] | None = None,
              rerun: bool = False) -> Path:
    cfg = config.load()
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    base = suite_path.parent
    inputs = suite.get("inputs", {})
    defaults = suite.get("defaults", {})
    run_dir = run_dir or (cfg.path(cfg.paths.benchmarks) / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    media = run_dir / "media"
    media.mkdir(parents=True, exist_ok=True)
    store = JobStore(run_dir / "jobs.db")
    (run_dir / "environment.json").write_text(json.dumps({"gpu": gpu_snapshot(), "suite": str(suite_path),
                                                          "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                                         indent=2), encoding="utf-8")
    results_path = run_dir / "results.jsonl"
    for case in suite["cases"]:
        cid = case["id"]
        if only and not (cid in only or set(case.get("tags", [])) & set(only)):
            continue
        if case.get("skip"):
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": cid, "flow": case["flow"], "status": "skipped",
                                     "tags": case.get("tags", []), "error": case["skip"]}, ensure_ascii=False) + "\n")
            continue
        values: dict[str, Any] = dict(defaults)
        if case.get("profile"):
            values.update(resolve(*case["profile"]))
        try:
            values.update({k: _resolve_refs(v, inputs, base, store) for k, v in case.get("params", {}).items()})
        except KeyError as exc:
            _log.warning("benchmark case skipped", id=cid, reason=str(exc))
            continue
        prev = store.get(f"bench/{cid}")
        if prev and prev.status == "done" and not rerun:
            _log.info("benchmark case already measured (use --rerun to repeat)", id=cid)
            continue
        _log.info("benchmark case", id=cid, flow=case["flow"])
        t0 = time.perf_counter()
        res = run_flow(case["flow"], values, media, cid, store=store, key=f"bench/{cid}", force=rerun)
        wall = time.perf_counter() - t0
        row: dict[str, Any] = {"id": cid, "flow": case["flow"], "status": res["status"], "tags": case.get("tags", []),
                               "profile": case.get("profile"), "wall_s": round(wall, 1), "error": res.get("error")}
        meta = res.get("meta") or {}
        row.update({"comfy_s": meta.get("comfy_seconds"), "seed": meta.get("seed"),
                    "resources": meta.get("resources"), "models": meta.get("models"),
                    "params": {k: v for k, v in (meta.get("params") or {}).items() if k not in ("prompt", "negative")},
                    "outputs": res.get("outputs")})
        if res["status"] == "done" and res["outputs"]:
            out = Path(res["outputs"][0])
            if out.suffix.lower() in (".mp4", ".mov", ".webm"):
                row["media"] = probe(out)
                sheet = contact_sheet(out, out.with_name(out.stem + "_sheet.jpg"))
                row["sheet"] = str(sheet) if sheet else None
        with results_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_report(run_dir)
    return run_dir


def write_report(run_dir: Path) -> Path:
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line]
    latest: dict[str, dict] = {}
    for r in rows:
        latest[r["id"]] = r
    lines = [
        f"# Benchmark run {run_dir.name}",
        "",
        "Measured on THIS machine (RTX 5080 16 GB, 96 GB RAM). `gen s` = ComfyUI execution incl. model loads.",
        "VRAM = device-wide peak (desktop uses ~3 GB baseline). RAM = system-wide peak used.",
        "",
        "| case | status | gen s | VRAM peak MB | RAM peak GB | out res | fps | dur s | key params |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in latest.values():
        res = r.get("resources") or {}
        m = r.get("media") or {}
        p = r.get("params") or {}
        keyp = ", ".join(f"{k}={p[k]}" for k in ("width", "height", "frames", "steps", "cfg", "lightning", "sage",
                                                  "model", "multiplier", "window") if k in p)
        lines.append(f"| {r['id']} | {r['status']} | {r.get('comfy_s')} | {res.get('vram_peak_mb')} | "
                     f"{res.get('ram_peak_gb')} | {m.get('width')}x{m.get('height')} | {m.get('fps')} | "
                     f"{m.get('duration_s')} | {keyp} |")
        if r.get("error"):
            lines.append(f"|  ↳ error | {str(r['error'])[:200].replace('|', '/')} |||||||| ")
    path = run_dir / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
