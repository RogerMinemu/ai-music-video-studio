"""`studio` command-line interface. Every command supports --json for agent consumption."""

from __future__ import annotations

from .env import bootstrap_env

bootstrap_env()  # must run before heavy imports (torch/HF read cache env vars at import)

import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional  # noqa: E402

import typer  # noqa: E402

from . import config, log  # noqa: E402
from .errors import StudioError  # noqa: E402

app = typer.Typer(no_args_is_help=True, add_completion=False, help="AI Music Studio CLI")
models_app = typer.Typer(no_args_is_help=True, help="List / install / verify model weights")
comfy_app = typer.Typer(no_args_is_help=True, help="Manage the ComfyUI backend")
app.add_typer(models_app, name="models")
app.add_typer(comfy_app, name="comfy")

_STATE: dict[str, Any] = {"json": False}


def emit(data: Any, human: str | None = None) -> None:
    if _STATE["json"]:
        typer.echo(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    else:
        typer.echo(human if human is not None else json.dumps(data, indent=2, ensure_ascii=False, default=str))


@app.callback()
def _root(
    json_out: bool = typer.Option(False, "--json", help="Machine-readable JSON output"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    _STATE["json"] = json_out
    log.setup(config.load().logs_dir, verbose)


# ======================================================================= doctor
@app.command()
def doctor() -> None:
    """Check GPU, drivers, disk, ffmpeg, ComfyUI, venvs and installed models."""
    from .doctor import run_checks

    report = run_checks(config.load())
    lines = [f"{'OK ' if c['ok'] else 'ERR'} {c['name']}: {c['detail']}" for c in report["checks"]]
    emit(report, "\n".join(lines))
    if not report["ok"]:
        raise typer.Exit(1)


# ======================================================================= models
@models_app.command("list")
def models_list(group: Optional[str] = typer.Option(None, help="core | ltx | optional | gated")) -> None:
    from .models import registry

    cfg = config.load()
    rows = [registry.status(s, cfg.models_dir) for s in registry.specs().values() if not group or s.group == group]
    human = "\n".join(
        f"{'[x]' if r['installed'] and r['size_ok'] else '[ ]'} {r['id']:28s} {r['group']:9s} {r['role']:26s} {r['size_gb']:6.2f} GB"
        for r in rows
    )
    total = sum(r["size_gb"] for r in rows)
    emit(rows, f"{human}\n-- {len(rows)} models, {total:.1f} GB")


@models_app.command("install")
def models_install(
    ids: list[str] = typer.Argument(None, help="Model ids (see `studio models list`)"),
    group: Optional[str] = typer.Option(None, help="Install every model of a group"),
    verify_hash: bool = typer.Option(False, "--verify-hash", help="Compute sha256 after download"),
    token: Optional[str] = typer.Option(None, envvar="HF_TOKEN", help="HF token for gated repos"),
) -> None:
    from .models import registry

    cfg = config.load()
    specs = registry.specs()
    targets = list(ids or []) + [s.id for s in specs.values() if group and s.group == group]
    if not targets:
        raise typer.BadParameter("give model ids or --group")
    results = []
    for mid in dict.fromkeys(targets):
        try:
            path = registry.install(registry.get(mid), cfg.models_dir, verify_hash=verify_hash, token=token)
            results.append({"id": mid, "ok": True, "path": str(path)})
        except Exception as exc:  # keep going: one failed file must not block the rest
            results.append({"id": mid, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    emit(results, "\n".join(f"{'OK ' if r['ok'] else 'ERR'} {r['id']} {r.get('error', '')}" for r in results))
    if not all(r["ok"] for r in results):
        raise typer.Exit(1)


@models_app.command("verify")
def models_verify() -> None:
    from .models import registry

    cfg = config.load()
    rows = [registry.status(s, cfg.models_dir) for s in registry.specs().values()]
    bad = [r for r in rows if r["installed"] and not r["size_ok"]]
    emit({"installed": sum(r["installed"] for r in rows), "corrupt": bad},
         f"installed={sum(r['installed'] for r in rows)} corrupt={[r['id'] for r in bad]}")
    if bad:
        raise typer.Exit(1)


# ======================================================================= comfy
@comfy_app.command("start")
def comfy_start(extra: list[str] = typer.Argument(None, help="Extra ComfyUI args")) -> None:
    from .comfy import server

    pid = server.start(config.load(), extra_args=list(extra or []))
    emit({"pid": pid, "url": config.load().comfy.url}, f"ComfyUI running (pid {pid}) at {config.load().comfy.url}")


@comfy_app.command("stop")
def comfy_stop() -> None:
    from .comfy import server

    stopped = server.stop(config.load())
    emit({"stopped": stopped}, "stopped" if stopped else "not running (or not started by studio)")


@comfy_app.command("status")
def comfy_status() -> None:
    from .comfy import server

    cfg = config.load()
    c = server.client(cfg)
    alive = c.alive()
    data: dict[str, Any] = {"alive": alive, "url": cfg.comfy.url, "pid": server.running_pid(cfg)}
    if alive:
        data["system"] = c.system_stats()
        data["queue_remaining"] = c.queue_remaining()
    emit(data)


@comfy_app.command("free")
def comfy_free() -> None:
    """Unload all models and free VRAM (call before GPU work outside ComfyUI)."""
    from .comfy import server

    server.client(config.load()).free()
    emit({"freed": True}, "VRAM freed")


# ======================================================================= flows / generation
flows_app = typer.Typer(no_args_is_help=True, help="Inspect versioned ComfyUI flows")
image_app = typer.Typer(no_args_is_help=True, help="Keyframes: generate / edit images")
video_app = typer.Typer(no_args_is_help=True, help="Video: generate / animate / extend / upscale / interpolate")
lipsync_app = typer.Typer(no_args_is_help=True, help="Audio-driven singing lip-sync")
jobs_app = typer.Typer(no_args_is_help=True, help="Durable job queue")
for _name, _sub in [("flows", flows_app), ("image", image_app), ("video", video_app),
                    ("lipsync", lipsync_app), ("jobs", jobs_app)]:
    app.add_typer(_sub, name=_name)


def _parse_params(pairs: list[str] | None, params_file: Path | None) -> dict[str, Any]:
    values: dict[str, Any] = json.loads(params_file.read_text(encoding="utf-8")) if params_file else {}
    for pair in pairs or []:
        if "=" not in pair:
            raise typer.BadParameter(f"expected key=value, got '{pair}'")
        k, v = pair.split("=", 1)
        try:
            values[k] = json.loads(v)
        except json.JSONDecodeError:
            values[k] = v
    return values


def _run(flow_id: str, values: dict[str, Any], out: Path, name: str, force: bool) -> None:
    from .tasks import run_flow

    res = run_flow(flow_id, values, out.resolve(), name, force=force)
    ok = res["status"] == "done"
    human = (f"{'OK' if ok else 'FAILED'} {flow_id} -> " + ", ".join(res["outputs"])
             + (f"\n{res['error']}" if not ok else
                f"\n  {res['meta'].get('comfy_seconds')} s, VRAM peak {res['meta'].get('resources', {}).get('vram_peak_mb')} MB,"
                f" seed {res['meta'].get('seed')}"))
    emit(res, human)
    if not ok:
        raise typer.Exit(1)


_P = typer.Option(None, "-p", "--param", help="key=value (JSON values allowed), repeatable")
_PF = typer.Option(None, "--params-file", help="JSON file with params")
_OUT = typer.Option(Path("outputs"), "--out", "-o", help="Output directory")
_FORCE = typer.Option(False, "--force", help="Ignore cache, regenerate")


@app.command("run")
def run_cmd(flow_id: str, params: list[str] = _P, params_file: Optional[Path] = _PF, out: Path = _OUT,
            name: str = typer.Option("take", "--name", "-n"), force: bool = _FORCE) -> None:
    """Run any flow: studio run wan22_i2v -p image=kf.png -p prompt="..." -o out -n shot01"""
    _run(flow_id, _parse_params(params, params_file), out, name, force)


@flows_app.command("list")
def flows_list() -> None:
    from .flows.base import REGISTRY, get

    get("wan22_i2v")  # populate
    rows = [{"id": s.id, "version": s.version, "task": s.task, "description": s.description} for s in REGISTRY.values()]
    emit(rows, "\n".join(f"{r['id']:18s} v{r['version']}  {r['task']:18s} {r['description']}" for r in rows))


@flows_app.command("show")
def flows_show(flow_id: str) -> None:
    from .flows.base import get

    spec = get(flow_id)
    emit({"id": spec.id, "version": spec.version, "schema": spec.params.model_json_schema()})


@flows_app.command("export")
def flows_export(flow_id: str, params: list[str] = _P,
                 dest: Path = typer.Option(None, help="default: workflows/comfy")) -> None:
    """Write the rendered API graph (loadable in the ComfyUI UI) for inspection / manual tweaking."""
    from .flows.base import export_snapshot, get

    path = export_snapshot(get(flow_id), _parse_params(params, None), dest or config.load().workflows_dir)
    emit({"path": str(path)}, str(path))


@image_app.command("generate")
def image_generate(prompt: str = typer.Option(..., "--prompt"), out: Path = _OUT,
                   name: str = typer.Option("image", "-n", "--name"), params: list[str] = _P,
                   force: bool = _FORCE) -> None:
    """Text-to-image (environments, backgrounds) with Qwen-Image-Edit-2511 and no references."""
    _run("qwen_edit", {"prompt": prompt, **_parse_params(params, None)}, out, name, force)


@image_app.command("edit")
def image_edit(prompt: str = typer.Option(..., "--prompt"),
               ref: list[Path] = typer.Option(..., "--ref", help="1-3 reference images (character first)"),
               out: Path = _OUT, name: str = typer.Option("keyframe", "-n", "--name"), params: list[str] = _P,
               force: bool = _FORCE) -> None:
    """Character-consistent keyframe / edit from 1-3 references (Qwen-Image-Edit-2511)."""
    values = {"prompt": prompt, "images": [str(r.resolve()) for r in ref], **_parse_params(params, None)}
    _run("qwen_edit", values, out, name, force)


@video_app.command("generate")
def video_generate(image: Path = typer.Option(..., "--image"), prompt: str = typer.Option(..., "--prompt"),
                   end_image: Optional[Path] = typer.Option(None, "--end-image", help="first-last-frame mode"),
                   profile: str = typer.Option("production", "--profile", help="draft | production | cinematic"),
                   engine: Optional[str] = typer.Option(None, "--engine", help="h3 | wan (default: configs/studio.yaml "
                                                        "video.default_engine = h3, opt-in: docs/LICENSING.md)"),
                   seconds: float = typer.Option(5.0, "--seconds", help="h3 clip length (s); wan uses its profile"),
                   out: Path = _OUT, name: str = typer.Option("clip", "-n", "--name"), params: list[str] = _P,
                   force: bool = _FORCE) -> None:
    """Image-to-video: MiniMax H3 by default (24 fps, RESTRICTED: see docs/LICENSING.md) or Wan 2.2 A14B (--engine wan,
    profiles in configs/profiles.yaml)."""
    from . import config
    from .profiles import resolve

    engine = engine or config.load().video.default_engine
    end = {"end_image": str(end_image.resolve())} if end_image else {}
    if engine == "h3":
        if not config.load().video.allow_restricted_models:
            raise typer.BadParameter("h3 is RESTRICTED and not enabled. Read docs/LICENSING.md and set allow_restricted_models: true in configs/studio.yaml, or use --engine wan")
        values = {"image": str(image.resolve()), "prompt": prompt, "seconds": seconds, "turbo": profile != "cinematic",
                  **end, **_parse_params(params, None)}
        _run("h3_i2v", values, out, name, force)
        return
    if engine != "wan":
        raise typer.BadParameter("--engine must be h3 or wan (LTX: `studio video ltx`)")
    task = "video.flf2v" if end_image else "video.i2v"
    values = {**resolve(task, profile), "image": str(image.resolve()), "prompt": prompt, **end,
              **_parse_params(params, None)}
    _run("wan22_i2v", values, out, name, force)


@video_app.command("animate")
def video_animate(image: Path = typer.Option(..., "--image", help="character reference"),
                  drive: Path = typer.Option(..., "--drive", help="driving video (motion source)"),
                  prompt: str = typer.Option(..., "--prompt", help="character + background description"),
                  out: Path = _OUT, name: str = typer.Option("animate", "-n", "--name"), params: list[str] = _P,
                  force: bool = _FORCE) -> None:
    """Character animation / motion transfer (Wan-Animate-2)."""
    values = {"image": str(image.resolve()), "video": str(drive.resolve()), "prompt": prompt,
              **_parse_params(params, None)}
    _run("wan_animate2", values, out, name, force)


@video_app.command("extend")
def video_extend(video: Path = typer.Option(..., "--video"), prompt: str = typer.Option(..., "--prompt"),
                 profile: str = typer.Option("production", "--profile"), out: Path = _OUT,
                 name: str = typer.Option("extended", "-n", "--name"), params: list[str] = _P) -> None:
    """Extend a clip: last frame -> new Wan 2.2 I2V segment -> seamless concat (drift compounds: <= 2 hops)."""
    from .edit import ff, video_fps
    from .profiles import resolve
    from .tasks import run_flow

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    last = out / f"{name}_lastframe.png"
    ff(["-sseof", "-0.2", "-i", str(video.resolve()), "-update", "1", "-q:v", "1", str(last)])
    values = {**resolve("video.i2v", profile), "image": str(last), "prompt": prompt, **_parse_params(params, None)}
    res = run_flow("wan22_i2v", values, out, f"{name}_seg", force=False)
    if res["status"] != "done":
        emit(res, f"FAILED: {res['error']}")
        raise typer.Exit(1)
    seg = Path(res["outputs"][0])
    fps = video_fps(video.resolve())
    final = out / f"{name}.mp4"
    ff(["-i", str(video.resolve()), "-i", str(seg), "-filter_complex",
        f"[0:v]fps={fps}[a];[1:v]fps={fps},trim=start_frame=1,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]",
        "-map", "[v]", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(final)])
    emit({"output": str(final), "segment": str(seg)}, str(final))


@video_app.command("ltx")
def video_ltx(image: Path = typer.Option(..., "--image"), prompt: str = typer.Option(..., "--prompt"),
              audio: Optional[Path] = typer.Option(None, "--audio", help="image+audio-to-video conditioning"),
              seconds: float = 5.0, out: Path = _OUT, name: str = typer.Option("ltx", "-n", "--name"),
              params: list[str] = _P, force: bool = _FORCE) -> None:
    """LTX-2.3 image(+audio)-to-video at 24 fps (alternative model; audio-conditioned motion / lip-sync)."""
    values = {"image": str(image.resolve()), "prompt": prompt, "seconds": seconds,
              **({"audio": str(audio.resolve())} if audio else {}), **_parse_params(params, None)}
    _run("ltx23", values, out, name, force)


@video_app.command("upscale")
def video_upscale(video: Path = typer.Option(..., "--video"), width: int = 1920, height: int = 1080,
                  engine: str = typer.Option("anime", help="anime (2D default: per-frame, no ghosting) | seedvr2"),
                  model: str = typer.Option("3b", help="seedvr2 size: 3b | 7b"), out: Path = _OUT,
                  name: str = typer.Option("upscaled", "-n", "--name"), params: list[str] = _P,
                  force: bool = _FORCE) -> None:
    """Upscale to an exact resolution. anime = Real-ESRGAN animevideov3 per frame; seedvr2 = real-world restorer."""
    if engine == "anime":
        from .tasks import anime_upscale

        res = anime_upscale({"video": str(video.resolve()), "out_dir": str(out.resolve()), "name": name,
                             "width": width, "height": height})
        emit({"outputs": res.outputs, "meta": res.meta},
             f"OK anime_upscale -> {res.outputs[0]} | {res.meta['seconds']} s ({res.meta['s_per_frame']} s/frame)")
        return
    values = {"video": str(video.resolve()), "width": width, "height": height, "model": model,
              **_parse_params(params, None)}
    _run("seedvr2_upscale", values, out, name, force)


@video_app.command("pin-mark")
def video_pin_mark(video: Path = typer.Option(..., "--video"),
                   x: float = typer.Option(..., "--x", help="mark centre in frame 0 (px, clip resolution)"),
                   y: float = typer.Option(..., "--y"),
                   radius: float = typer.Option(..., "--radius", help="mark radius in frame 0 (px)"),
                   face_box: str = typer.Option(..., "--face-box", help="x0,y0,x1,y1[;x0,y0,x1,y1] face region(s) "
                                                "in frame 0 (tracked corners; keep lights/headphones out)"),
                   color: str = typer.Option("auto", help="#rrggbb or auto (= the frame-0 mark's own colour)"),
                   search: Optional[float] = typer.Option(None, help="px around the expected position where the "
                                                          "model's own mark is looked for (default 4 x radius)"),
                   refine: bool = typer.Option(True, help="snap x/y/radius to the mark found in frame 0"),
                   motion: str = typer.Option("similarity", help="face motion model: similarity | affine "
                                              "(affine when the head tilts/turns toward the camera)"),
                   measure: bool = typer.Option(False, "--measure", help="only measure drift vs the face"),
                   erase_only: bool = typer.Option(False, "--erase-only", help="remove the mark, draw nothing "
                                                   "(a mark on the wrong cheek)"),
                   draw_radius: Optional[float] = typer.Option(None, "--draw-radius", help="redraw at this size "
                                                               "(default: the mark's own radius)"),
                   follow: bool = typer.Option(False, "--follow", help="redraw on the mark found in each frame "
                                               "(resize only; for head turns where the face anchor is unreliable)"),
                   out: Path = _OUT, name: str = typer.Option("pinned", "-n", "--name")) -> None:
    """Pin a small identity mark (mole) to a tracked face in post: erase the model's mark, redraw it glued.
    Video models cannot hold a ~15 px mark (h3 c03: it slid to the jaw). QC = drift relative to the face."""
    import time

    from . import marks
    from .flows.base import _unique

    try:
        box = marks.boxes([tuple(int(v) for v in part.split(",")) for part in face_box.split(";") if part.strip()])
    except (ValueError, StudioError) as exc:
        raise typer.BadParameter(f"--face-box needs x0,y0,x1,y1[;x0,y0,x1,y1...]: {exc}") from exc
    if measure:
        rep = marks.measure_mark(video.resolve(), x, y, radius, box, search, refine, motion)
        rep.pop("track")
        emit(rep, f"drift vs face: max {rep['max_drift_px']} px, mean {rep['mean_drift_px']} px, present "
                  f"{rep['present_pct']}% of {rep['frames']} frames")
        return
    dst = _unique(out.resolve() / f"{name}.mp4")
    meta = marks.pin_mark(video.resolve(), dst, x, y, radius, box, color, search, refine, motion=motion,
                          draw=not erase_only, draw_radius=draw_radius, follow=follow)
    # after: re-tracked on the output. Pinned -> drift ~0 and present 100%; erase-only -> present must be 0%.
    after = marks.measure_mark(dst, meta["mark"]["x"], meta["mark"]["y"], draw_radius or meta["mark"]["r"], box, search,
                               refine=False, motion=motion)
    after.pop("track")
    meta["after"] = after
    sidecar = {"flow": "pin_mark", "version": 1, "params": {"video": str(video.resolve()), "x": x, "y": y,
               "radius": radius, "face_box": [list(b) for b in box], "color": color, "search": search, "refine": refine,
               "motion": motion, "erase_only": erase_only, "draw_radius": draw_radius, "follow": follow},
               **meta, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(str(dst) + ".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    emit({"outputs": [str(dst)], "meta": meta},
         f"OK pin-mark -> {dst} | before: max drift {meta['before']['max_drift_px']} px, present "
         f"{meta['before']['present_pct']}% | after: max {after['max_drift_px']} px, present {after['present_pct']}%")


@video_app.command("interpolate")
def video_interpolate(video: Path = typer.Option(..., "--video"), source_fps: float = 16.0,
                      multiplier: int = 2, model: str = "rife", out: Path = _OUT,
                      name: str = typer.Option("interp", "-n", "--name"), force: bool = _FORCE) -> None:
    """RIFE/FILM frame interpolation (run per shot, never across cuts)."""
    values = {"video": str(video.resolve()), "source_fps": source_fps, "multiplier": multiplier, "model": model}
    _run("interpolate", values, out, name, force)


@lipsync_app.command("generate")
def lipsync_generate(image: Path = typer.Option(..., "--image"),
                     audio: Path = typer.Option(..., "--audio", help="isolated, trimmed vocal stem"),
                     prompt: str = typer.Option("A girl sings with emotion, natural subtle head motion.", "--prompt"),
                     out: Path = _OUT, name: str = typer.Option("sing", "-n", "--name"), params: list[str] = _P,
                     force: bool = _FORCE) -> None:
    """InfiniteTalk singing lip-sync from one keyframe + vocal stem (25 fps, chained windows)."""
    values = {"image": str(image.resolve()), "audio": str(audio.resolve()), "prompt": prompt,
              **_parse_params(params, None)}
    _run("infinitetalk", values, out, name, force)


@jobs_app.command("list")
def jobs_list(status: Optional[str] = None, db: Optional[Path] = typer.Option(None, help="jobs.db (default global)")) -> None:
    from .jobs.store import JobStore
    from .tasks import global_store

    store = JobStore(db) if db else global_store()
    rows = [j.to_dict() for j in store.all(status=status)]
    emit(rows, "\n".join(f"{r['status']:8s} {r['key']:40s} {r['kind']:14s} {(r['error'] or '')[:80]}" for r in rows)
         + f"\n{store.summary()}")


@jobs_app.command("retry")
def jobs_retry(key: str, db: Optional[Path] = typer.Option(None)) -> None:
    from .jobs.store import JobStore
    from .tasks import global_store

    (JobStore(db) if db else global_store()).reset(key)
    emit({"reset": key}, f"reset {key}")


audio_app = typer.Typer(no_args_is_help=True, help="Music analysis, stem separation, lyric alignment")
app.add_typer(audio_app, name="audio")


@audio_app.command("separate")
def audio_separate(song: Path, out: Path = typer.Option(..., "--out", "-o"),
                   model: Optional[str] = typer.Option(None, help="audio-separator model filename")) -> None:
    """Vocals + instrumental stems (BS-RoFormer). The original mix is never modified."""
    from .tasks import _free_comfy_vram
    from .audio.separate import separate

    _free_comfy_vram()
    stems = separate(song.resolve(), out.resolve(), model)
    emit({k: str(v) for k, v in stems.items()}, "\n".join(f"{k}: {v}" for k, v in stems.items()))


@audio_app.command("analyze")
def audio_analyze(song: Path, out: Path = typer.Option(..., "--out", "-o", help="music_analysis.json"),
                  lyrics: Optional[Path] = typer.Option(None, help=".txt or track .md with Suno [Section] tags"),
                  vocals: Optional[Path] = typer.Option(None, help="vocal stem (improves alignment)"),
                  language: str = "es") -> None:
    """Beats, downbeats, BPM, meter, sections, energy, accents, silences, vocal activity, aligned lyrics."""
    from .tasks import _free_comfy_vram
    from .audio.analyze import analyze

    _free_comfy_vram()
    path = analyze(song.resolve(), out.resolve(), str(lyrics.resolve()) if lyrics else None,
                   str(vocals.resolve()) if vocals else None, language)
    data = json.loads(path.read_text(encoding="utf-8"))
    human = (f"{path}\n  duration {data['duration']} s | {data['tempo']['bpm']} BPM {data['tempo']['time_signature']}"
             f" | {len(data['beats'])} beats | {len(data['sections'])} sections\n"
             + "\n".join(f"  {s['start']:7.2f}-{s['end']:7.2f}  {s['label']:14s} e={s['energy']}" for s in data["sections"]))
    emit({"path": str(path), "summary": {k: data[k] for k in ("duration", "tempo", "climax")}}, human)


project_app = typer.Typer(no_args_is_help=True, help="Music-video projects (create / render / resume / assemble)")
app.add_typer(project_app, name="project")


@project_app.command("create")
def project_create(slug: str, song: Path = typer.Option(..., "--song"),
                   lyrics: Optional[Path] = typer.Option(None, "--lyrics"),
                   character: list[Path] = typer.Option(None, "--character", help="image files or folders"),
                   title: str = "") -> None:
    from . import project

    root = project.create(slug, song.resolve(), lyrics.resolve() if lyrics else None,
                          [c.resolve() for c in character or []], title)
    emit({"root": str(root)}, f"created {root}")


@project_app.command("status")
def project_status(slug: str) -> None:
    from . import project

    st = project.status(slug)
    lines = [f"{slug}: jobs {st['summary']} | analysis={st['analysis']} storyboard={st['storyboard_valid']}"
             f" master={st['master']}"]
    for sid, d in st["scenes"].items():
        states = " ".join(f"{k.split('/', 1)[1]}={v}" for k, v in d["jobs"].items())
        lines.append(f"  {sid:8s} take={d['selected']}  {states}")
    emit(st, "\n".join(lines))


@project_app.command("render")
def project_render(slug: str,
                   stage: list[str] = typer.Option(None, "--stage", help="keyframes | videos | post (repeatable)"),
                   scene: list[str] = typer.Option(None, "--scene", help="limit to scene ids"),
                   profile: Optional[str] = typer.Option(None, help="override: draft | production | cinematic")) -> None:
    from . import project

    emit(project.render(slug, list(stage or []) or None, list(scene or []) or None, profile))


@project_app.command("storyboard-md")
def project_storyboard_md(slug: str) -> None:
    """Regenerate storyboard/storyboard.md from storyboard.json (validates it too)."""
    from . import project

    emit({"path": str(project.storyboard_md(slug))})


@project_app.command("resume")
def project_resume(slug: str) -> None:
    """Recover jobs interrupted by a crash / reboot / CUDA error and finish pending work."""
    from . import project

    emit(project.resume(slug))


@project_app.command("select")
def project_select(slug: str, scene: str, take: int,
                   verdict: str = typer.Option("approved", help="approved | rejected"),
                   reason: str = typer.Option("", help="why (kept in selections.json history)")) -> None:
    from . import project

    project.select(slug, scene, take, verdict, reason)
    emit({"scene": scene, "take": take, "verdict": verdict})


@project_app.command("qc")
def project_qc(slug: str, profile: Optional[str] = None) -> None:
    """Cut sheets (last|first frame at every cut) + per-clip contact sheets -> previews/qc/. Read them all."""
    from . import project

    emit(project.qc(slug, profile))


@project_app.command("preview")
def project_preview(slug: str, until: Optional[float] = typer.Option(None, help="seconds; default = as far as rendered"),
                    profile: Optional[str] = None) -> None:
    """Cumulative review cut 0..until with the original song -> output/progress/ (+ latest.mp4)."""
    from . import project

    emit(project.preview(slug, until, profile))


@project_app.command("assemble")
def project_assemble(slug: str, profile: Optional[str] = None,
                     allow_missing: bool = typer.Option(False, help="fill missing shots with keyframes")) -> None:
    from . import project

    emit({"master": str(project.assemble(slug, profile, allow_missing))})


@project_app.command("export")
def project_export(slug: str, preset: list[str] = typer.Option(["youtube_1080p"], "--preset"),
                   teaser: list[str] = typer.Option(None, "--teaser", help="start:length seconds, e.g. 62.5:15")) -> None:
    from . import project

    teasers = [tuple(float(x) for x in t.split(":")) for t in teaser or []]
    emit({"files": [str(p) for p in project.export(slug, list(preset), teasers)]})  # type: ignore[arg-type]


@app.command("gallery")
def gallery_cmd(out: Optional[Path] = typer.Option(None, help="default: GALLERY.html in the studio root")) -> None:
    """Build a local HTML gallery of every generated clip / keyframe with its metadata."""
    from .gallery import build

    cfg = config.load()
    path = build(cfg.root, (out or cfg.root / "GALLERY.html").resolve())
    emit({"gallery": str(path)}, str(path))


@app.command("qc")
def qc_cmd(video: Path, out: Optional[Path] = None, cols: int = 3, rows: int = 3) -> None:
    """Contact sheet (cols x rows frames) for visual QC of a clip."""
    from .bench import contact_sheet

    dst = out or video.with_name(video.stem + "_sheet.jpg")
    path = contact_sheet(video.resolve(), dst.resolve(), cols, rows)
    emit({"sheet": str(path) if path else None})


bench_app = typer.Typer(no_args_is_help=True, help="Reproducible benchmarks on this machine")
app.add_typer(bench_app, name="benchmark")


@bench_app.command("run")
def bench_run(suite: Path, run_dir: Optional[Path] = typer.Option(None, help="resume an existing run dir"),
              only: list[str] = typer.Option(None, "--only", help="case ids or tags"),
              rerun: bool = typer.Option(False, "--rerun", help="re-measure cases already done")) -> None:
    from .bench import run_suite

    path = run_suite(suite.resolve(), run_dir.resolve() if run_dir else None, list(only or []), rerun)
    emit({"run_dir": str(path)}, f"report: {path / 'REPORT.md'}")


@bench_app.command("report")
def bench_report(run_dir: Path) -> None:
    from .bench import write_report

    emit({"report": str(write_report(run_dir.resolve()))})


def main() -> None:
    try:
        app()
    except StudioError as exc:
        typer.echo(f"error: {type(exc).__name__}: {exc}", err=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
