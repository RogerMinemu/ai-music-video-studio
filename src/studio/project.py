"""Music-video projects: scaffold, storyboard schema, staged resumable render, takes, assembly, export.

projects/<slug>/
  project.json                  metadata + settings (fps, resolution)
  input/{song,lyrics,character,references}/
  analysis/music_analysis.json  (studio audio analyze)
  audio/{vocals,instrumental}.wav + per-shot vocal cuts
  storyboard/storyboard.json    (validated by `Storyboard`) + storyboard.md
  keyframes/<scene>/  previews/<scene>/  renders/<scene>/
  editing/timeline.json, selections.json, interchange (.otio/.edl/.xml), media/
  output/  master.mov, youtube_1080p.mp4, teasers, stills
  .state/jobs.db                durable queue (resume after crash / reboot / CUDA error)
"""

from __future__ import annotations

import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from . import config, log
from .errors import InputError
from .jobs import runner
from .jobs.store import JobStore
from .profiles import resolve
from .tasks import _install_hooks

_log = log.get("project")
DIRS = ["input/song", "input/lyrics", "input/character", "input/references", "analysis", "storyboard", "prompts",
        "keyframes", "previews", "renders", "audio", "editing/media", "output", ".state"]
WAN_FPS = 16


# ======================================================================= schema
class KeyframeSpec(BaseModel):
    prompt: str = ""
    refs: list[str] = Field(default_factory=list, description="paths relative to the project (max 3)")
    image: Optional[str] = Field(None, description="use this existing image instead of generating")
    seed: int = 0
    profile: Literal["draft", "production", "cinematic"] = "production"
    params: dict[str, Any] = Field(default_factory=dict)


class Scene(BaseModel):
    id: str
    start: float
    end: float
    section: str = ""
    lyric: str = ""
    purpose: str = ""
    shot: str = ""
    camera: str = ""
    description: str = ""
    method: Literal["i2v", "flf2v", "lipsync", "still"] = "i2v"
    engine: Literal["wan", "ltx", "h3"] = Field(
        default_factory=lambda: config.load().video.default_engine,
        description="video model for i2v/flf2v/lipsync. Omitted = configs/studio.yaml video.default_engine "
        "(h3). h3 is RESTRICTED: territorial license, opt-in (D20)")
    singer: Optional[str] = Field(None, description="lipsync: character whose mouth moves (key of project.json "
                                  "'characters'); must match the measured voice of the lines in this shot")
    vocals_at: Optional[float] = Field(
        None, ge=0, description="lipsync: cut the driving vocal from THIS second of the stem instead of `start`. For a "
        "line the separator lost (stem silent, voice audible in the mix) that is sung identically elsewhere, e.g. "
        "the same line of chorus 1 (start - measured offset). Only the mouth uses it; the edit keeps the song")
    crowd: Optional[bool] = Field(None, description="many people in frame -> foreground sharp, background crowd "
                                  "blurred (bokeh). None = auto-detect from the prompts")
    location: Optional[str] = Field(None, description="set id (e.g. 'hugo_bedroom'). Shots of the same location are "
                                    "chained through the previous clip's LAST frame (continuity rule)")
    continuity: Literal["auto", "continue", "none"] = Field(
        "auto", description="auto: the previous same-location clip's last frame is a keyframe ref | continue: this "
        "clip STARTS from the previous clip's last frame (same angle, continuous action; no new keyframe) | none")
    profile: Literal["draft", "production", "cinematic"] = "production"
    keyframe: KeyframeSpec
    end_keyframe: Optional[KeyframeSpec] = None
    video_prompt: str = ""
    negative: Optional[str] = None
    seed: int = 0
    takes: int = Field(1, ge=1, le=6)
    src_in: float = 0.0
    speed: float = 1.0
    transition: Literal["cut", "xfade", "fadeblack"] = "cut"
    transition_s: float = 0.0
    grade: dict[str, Any] = Field(default_factory=dict)
    grain: float = 0.0
    clip: Optional[str] = Field(None, description="REUSE an approved video (project-relative or absolute) as this "
                                "shot: no keyframe/video/post generation; assemble/preview/continuity use it as-is")
    upscale: bool = True
    upscaler: Optional[Literal["anime", "seedvr2"]] = Field(
        None, description="None = profile default (anime for 2D). seedvr2 only for realistic footage")
    interpolate: bool = True
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @model_validator(mode="after")
    def _check(self):
        if self.end <= self.start:
            raise ValueError(f"{self.id}: end must be > start")
        if self.method == "flf2v" and not self.end_keyframe:
            raise ValueError(f"{self.id}: flf2v needs end_keyframe")
        if len(self.keyframe.refs) > 3:
            raise ValueError(f"{self.id}: max 3 reference images")
        if self.engine == "ltx" and self.method == "flf2v":
            raise ValueError(f"{self.id}: ltx engine has no first-last-frame flow; use wan or h3")
        if self.method == "lipsync" and not self.clip:
            m = _LIPSYNC_STILL.search(self.video_prompt or "")
            if m:
                raise ValueError(f"{self.id}: lipsync video prompt asks for stillness ({m.group(0)!r}); that froze the "
                                 "mouth (seen in a04/a06). Describe the singing instead, e.g. 'she sings the line "
                                 "with clear, natural lip movement in sync with the voice'")
        return self


# Lip-sync scenes must never get the craft "stillness" suffix: "One small gesture only, everything else stays still...
# The shot ends on a held image." froze Minemi's mouth in a04/a06 (no lip-sync at 0:11-0:13 and 0:18-0:22).
_LIPSYNC_STILL = re.compile(r"held image|one small gesture only|only (?:her|his|their) head and mouth move|"
                            r"everything else stays still", re.I)


class Storyboard(BaseModel):
    title: str = ""
    song_duration: float
    fps: float = 24.0
    width: int = 1920
    height: int = 1080
    scenes: list[Scene]

    @model_validator(mode="after")
    def _coverage(self):
        ids = [s.id for s in self.scenes]
        if len(ids) != len(set(ids)):
            raise ValueError("scene ids must be unique")
        t = 0.0
        for s in self.scenes:
            if abs(s.start - t) > 0.05:
                raise ValueError(f"{s.id}: starts at {s.start}, expected {t:.3f} (gap/overlap in timeline)")
            t = s.end
        if abs(t - self.song_duration) > 0.05:
            raise ValueError(f"storyboard ends at {t:.3f}s but song lasts {self.song_duration:.3f}s")
        for i, s in enumerate(self.scenes):
            if s.continuity == "continue":
                prev = self.scenes[i - 1] if i else None
                if not prev or not s.location or prev.location != s.location:
                    raise ValueError(f"{s.id}: continuity 'continue' needs the PREVIOUS scene in the same location")
                if prev.method == "still":
                    raise ValueError(f"{s.id}: cannot continue from a still; reuse its keyframe as keyframe.image")
            prev = prev_same_location(self, s)
            if prev and s.continuity == "auto" and len(s.keyframe.refs) >= 3 and not any(
                    r.replace("\\", "/").startswith(f"keyframes/{prev.id}/") for r in s.keyframe.refs):
                raise ValueError(f"{s.id}: chained to {prev.id} (same location) -> max 2 own refs, or cite "
                                 f"keyframes/{prev.id}/... so its last frame replaces that ref")
        return self


def prev_same_location(sb: "Storyboard", s: Scene) -> Scene | None:
    """Scene whose last frame anchors `s`: immediate previous for 'continue', else the closest earlier scene of
    the same location (other locations may be cut in between)."""
    if not s.location or s.continuity == "none":
        return None
    idx = next(i for i, x in enumerate(sb.scenes) if x.id == s.id)
    if s.continuity == "continue":
        return sb.scenes[idx - 1] if idx else None
    return next((p for p in reversed(sb.scenes[:idx]) if p.location == s.location), None)


def continuity_text(sb: "Storyboard", s: Scene, prev: Scene, n: int) -> str:
    """Room continuity always; staging continuity (actors frozen, only the camera moves) when `prev` is the
    IMMEDIATELY previous scene = same moment. With other shots cut in between, time may have passed."""
    from .continuity import CONTINUITY_SUFFIX, STAGING_SUFFIX

    idx = next(i for i, x in enumerate(sb.scenes) if x.id == s.id)
    same_moment = idx > 0 and sb.scenes[idx - 1].id == prev.id
    return CONTINUITY_SUFFIX.format(n=n) + (STAGING_SUFFIX.format(n=n) if same_moment else "")


def chain_refs(prev_id: str, refs: list[str], frame: str) -> tuple[list[str], int]:
    """The previous clip's last frame REPLACES a ref to the previous keyframe (keeps the prompt's 'image N'
    numbering valid), else it is appended. Returns (refs, 1-based index of the frame)."""
    for i, r in enumerate(refs):
        if r.replace("\\", "/").startswith(f"keyframes/{prev_id}/"):
            return [*refs[:i], frame, *refs[i + 1:]], i + 1
    if len(refs) >= 3:
        raise InputError(f"no room for the continuity frame of {prev_id} (max 3 refs)")
    return [*refs, frame], len(refs) + 1


# ======================================================================= project
class Project:
    def __init__(self, slug: str):
        self.slug = slug
        self.root = config.load().projects_dir / slug
        if not (self.root / "project.json").exists():
            raise InputError(f"project '{slug}' not found at {self.root}")
        self.meta = json.loads((self.root / "project.json").read_text(encoding="utf-8"))
        self.store = JobStore(self.root / ".state" / "jobs.db")

    def p(self, rel: str | Path) -> Path:
        q = Path(rel)
        return q if q.is_absolute() else self.root / q

    @property
    def song(self) -> Path:
        return self.p(self.meta["song"])

    def storyboard(self) -> Storyboard:
        path = self.root / "storyboard" / "storyboard.json"
        if not path.exists():
            raise InputError(f"missing {path}")
        return Storyboard(**json.loads(path.read_text(encoding="utf-8")))

    def selections(self) -> dict[str, Any]:
        path = self.root / "editing" / "selections.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save_selections(self, data: dict[str, Any]) -> None:
        (self.root / "editing" / "selections.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                                                encoding="utf-8")

    def log_event(self, event: str, **data: Any) -> None:
        with (self.root / ".state" / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **data},
                                ensure_ascii=False) + "\n")


def create(slug: str, song: Path, lyrics: Path | None = None, character: list[Path] | None = None,
           title: str = "") -> Path:
    root = config.load().projects_dir / slug
    if (root / "project.json").exists():
        raise InputError(f"project '{slug}' already exists")
    for d in DIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    if not song.exists():
        raise InputError(f"song not found: {song}")
    song_dst = root / "input" / "song" / song.name
    shutil.copy2(song, song_dst)
    lyr_dst = None
    if lyrics:
        lyr_dst = root / "input" / "lyrics" / lyrics.name
        shutil.copy2(lyrics, lyr_dst)
    chars = []
    for c in character or []:
        for f in ([c] if c.is_file() else sorted(c.glob("*.png")) + sorted(c.glob("*.jpg"))):
            shutil.copy2(f, root / "input" / "character" / f.name)
            chars.append(f"input/character/{f.name}")
    meta = {
        "schema": "studio.project/v1", "slug": slug, "title": title or slug,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "song": f"input/song/{song.name}", "lyrics": f"input/lyrics/{lyrics.name}" if lyr_dst else None,
        "character_refs": chars, "fps": 24, "width": 1920, "height": 1080, "language": "es",
    }
    (root / "project.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return root


# ======================================================================= render
WAN_MAX_FRAMES = 81  # measured: 161 frames @720p = 396 s/step vs 24.5 s/step @81 (memory-bound, x16)

# Crowd rule: with many people, only the foreground subjects stay sharp; the background crowd is
# blurred so the video model never renders (and distorts) small background faces.
_CROWD_WORDS = re.compile(r"\b(crowd|audience|people around|onlookers|everyone (?:watching|around)|"
                          r"dance floor full|packed|spectators|guests)\b", re.I)
DOF_KEYFRAME = (" Shallow depth of field: ONLY the foreground subjects are in sharp focus; the background crowd"
                " is heavily blurred into soft bokeh and background faces are not discernible.")
DOF_VIDEO = " Shallow depth of field: the background crowd stays blurred out of focus (soft bokeh) the whole time."
DOF_NEGATIVE = ", sharp detailed background crowd, detailed faces in the background, distorted background people"


def is_crowd(s: "Scene") -> bool:
    if s.crowd is not None:
        return s.crowd
    text = " ".join([s.keyframe.prompt, s.video_prompt, s.description])
    return bool(_CROWD_WORDS.search(text))


def _wan_frames(seconds: float) -> int:
    need = math.ceil(seconds * WAN_FPS) + 1
    n = max(33, min(WAN_MAX_FRAMES, need))
    return n + (4 - (n - 1) % 4) % 4


def _queue_and_run(proj: Project, jobs: list[tuple[str, str, dict[str, Any]]], group: str) -> dict[str, int]:
    cfg = config.load()
    for key, kind, params in jobs:
        proj.store.put(key, kind, params, group=group)
    return runner.run_pending(proj.store, group=group, max_attempts=cfg.jobs.max_attempts,
                              oom_max_attempts=cfg.jobs.oom_max_attempts)


def _done(proj: Project, key: str) -> str | None:
    job = proj.store.get(key)
    return job.outputs[0] if job and job.status == "done" and job.outputs else None


def _edit_out(s: Scene, clip: Path) -> float:
    """Time inside `clip` of the last frame the viewer sees (mirrors assemble's <=20% auto slow-down)."""
    from .edit import duration

    clip_len = duration(clip)
    needed = s.duration * s.speed
    return clip_len if clip_len - s.src_in < needed else s.src_in + needed


_WAIT = object()  # continuity source not rendered yet


def _continuity_frame(proj: Project, sb: Storyboard, s: Scene, profile_override: str | None):
    """Last frame of the clip that anchors `s` (None = not chained, _WAIT = that clip is not rendered yet).
    Uses the RAW render of the selected take (take 1 by default) at its edit-out point."""
    from .continuity import last_frame

    prev = prev_same_location(sb, s)
    if prev is None:
        return None
    if prev.clip:
        raw = str(proj.p(prev.clip))
        out = proj.root / "keyframes" / s.id / f"_from_{Path(raw).stem}_last.png"
        if not out.exists():
            last_frame(Path(raw), out, end_at=_edit_out(prev, Path(raw)))
        return out
    if prev.method == "still":
        src = proj.p(prev.keyframe.image) if prev.keyframe.image else _done(proj, f"{prev.id}/keyframe")
        return Path(src) if src else _WAIT
    prof = profile_override or prev.profile
    take = (proj.selections().get(prev.id) or {}).get("take") or 1
    raw = _done(proj, f"{prev.id}/video/{prof}/t{take}") or (
        _done(proj, f"{prev.id}/video/draft/t{take}") if prof != "draft" else None)
    if not raw:
        return _WAIT
    out = proj.root / "keyframes" / s.id / f"_from_{Path(raw).stem}_last.png"
    if not out.exists():
        last_frame(Path(raw), out, end_at=_edit_out(prev, Path(raw)))
    return out


def _keyframe_stale(proj: Project, sb: Storyboard, s: Scene, profile_override: str | None) -> bool:
    """An auto-chained keyframe whose source clip is being (re)rendered is stale: its old 'done' keyframe must not
    feed a video (measured: c06 rendered twice when c01 was redone)."""
    if s.clip or s.method == "still" or s.keyframe.image or s.continuity != "auto":
        return False
    return prev_same_location(sb, s) is not None and _continuity_frame(proj, sb, s, profile_override) is _WAIT


def _start_image(proj: Project, sb: Storyboard, s: Scene, profile_override: str | None) -> str | None:
    if s.continuity == "continue":
        frame = _continuity_frame(proj, sb, s, profile_override)
        if frame is not None:
            return None if frame is _WAIT else str(frame)
    return str(proj.p(s.keyframe.image)) if s.keyframe.image else _done(proj, f"{s.id}/keyframe")


def _render_keyframes(proj: Project, sb: Storyboard, scenes: list[Scene],
                      profile_override: str | None) -> dict[str, Any]:
    """Qwen keyframes in dependency passes: refs to other keyframes, and (continuity rule) the last frame of the
    previous clip of the same location — those keyframes wait until that clip exists."""
    from .continuity import PROPS_KEYFRAME, needs_prop_rule

    specs = []
    for s in scenes:
        if s.clip:
            continue
        if s.continuity != "continue" and not s.keyframe.image:
            specs.append((s, "keyframe", s.keyframe))
        if s.end_keyframe and not s.end_keyframe.image:
            specs.append((s, "keyframe_end", s.end_keyframe))
    report: dict[str, Any] = {"done": 0, "failed": 0}
    waiting_clip: list[str] = []
    for _ in range(4):
        ready, waiting, waiting_clip = [], [], []
        for s, tag, kf in specs:
            refs, prompt = list(kf.refs), kf.prompt
            if tag == "keyframe":
                frame = _continuity_frame(proj, sb, s, profile_override)
                if frame is _WAIT:
                    waiting_clip.append(f"{s.id}/{tag}")
                    continue
                if frame is not None:
                    prev = prev_same_location(sb, s)
                    refs, n = chain_refs(prev.id, refs, str(frame))
                    prompt += continuity_text(sb, s, prev, n)
            item = (s, tag, kf, refs, prompt)
            (ready if all(proj.p(r).exists() for r in refs) else waiting).append(item)
        if not ready:
            break
        jobs = []
        for s, tag, kf, refs, prompt in ready:
            prof = profile_override or kf.profile
            if needs_prop_rule(prompt):
                prompt += PROPS_KEYFRAME
            values = {**resolve("image.keyframe", prof), "prompt": prompt,
                      "images": [str(proj.p(r)) for r in refs], "seed": kf.seed, **kf.params}
            if is_crowd(s):
                from .flows.image import QWEN_NEG_2D

                values["prompt"] = prompt + DOF_KEYFRAME
                values["negative"] = values.get("negative", QWEN_NEG_2D) + DOF_NEGATIVE
            jobs.append((f"{s.id}/{tag}", "flow", {"flow": "qwen_edit", "values": values,
                         "out_dir": str(proj.root / "keyframes" / s.id), "name": f"{s.id}_{tag}_{prof}"}))
        stats = _queue_and_run(proj, jobs, "keyframes")
        for k in ("done", "failed"):
            report[k] += stats.get(k, 0)
        specs = [(s, tag, kf) for s, tag, kf, _, _ in waiting] + [
            (s, t, k) for s, t, k in specs if f"{s.id}/{t}" in waiting_clip]
    if specs:
        unresolved = [f"{s.id}/{t}" for s, t, _ in specs if f"{s.id}/{t}" not in waiting_clip]
        if unresolved:
            report["unresolved_refs"] = unresolved
    if waiting_clip:
        report["waiting_on_previous_clip"] = waiting_clip
    return report


def _video_jobs(proj: Project, s: Scene, kf: str, profile_override: str | None) -> list[tuple[str, str, dict]]:
    from .continuity import PROPS_VIDEO, needs_prop_rule

    jobs: list[tuple[str, str, dict]] = []
    prof = profile_override or s.profile
    for t in range(1, s.takes + 1):
        seed = s.seed + t - 1
        folder = "previews" if prof == "draft" else "renders"
        out_dir = str(proj.root / folder / s.id)
        props = PROPS_VIDEO if needs_prop_rule(s.keyframe.prompt, s.video_prompt) else ""
        if s.method in ("i2v", "flf2v"):
            end = None
            if s.method == "flf2v":
                end = (proj.p(s.end_keyframe.image) if s.end_keyframe and s.end_keyframe.image
                       else _done(proj, f"{s.id}/keyframe_end"))
                if not end:
                    continue
            prompt = (s.video_prompt or s.description) + props + (DOF_VIDEO if is_crowd(s) else "")
            seconds = s.duration / s.speed + s.src_in
            if s.engine == "wan":
                task = "video.flf2v" if s.method == "flf2v" else "video.i2v"
                flow = "wan22_i2v"
                values = {**resolve(task, prof), "image": str(kf), "prompt": prompt, "seed": seed,
                          "frames": _wan_frames(seconds), **({"negative": s.negative} if s.negative else {})}
            elif s.engine == "ltx":
                flow = "ltx23"
                values = {"image": str(kf), "prompt": prompt, "seed": seed,
                          "seconds": min(20.0, max(1.0, seconds + 0.2))}
            else:  # h3 — restricted
                if not restricted_allowed(proj.meta):
                    raise InputError(f"{s.id}: engine 'h3' is RESTRICTED (territorial license) and not enabled. "
                                     'Read docs/LICENSING.md, then set allow_restricted_models: true in '
                                     'configs/studio.yaml, or use "engine": "wan" / "ltx".')
                flow = "h3_i2v"
                values = {"image": str(kf), "prompt": prompt, "seed": seed,
                          "seconds": min(15.0, max(1.0, seconds + 0.2)), "turbo": prof != "cinematic"}
            if end:
                values["end_image"] = str(end)
            values.update(s.params)
        elif s.method == "lipsync":
            check_singer(proj, s)
            prompt = (s.video_prompt or "A girl sings with emotion.") + props
            if s.engine == "h3":
                if not restricted_allowed(proj.meta):
                    raise InputError(f"{s.id}: engine 'h3' is RESTRICTED (territorial license) and not enabled. "
                                     'Read docs/LICENSING.md, then set allow_restricted_models: true in '
                                     'configs/studio.yaml, or use "engine": "wan" / "ltx".')
                flow, values = "h3_i2v", {"image": str(kf), "prompt": prompt, "seed": seed,
                                           "audio": str(cut_vocals(proj, s, hq=True)),
                                           "seconds": min(15.0, s.duration + 0.2),
                                           "turbo": prof != "cinematic", **s.params}
            elif s.engine == "ltx":
                flow, values = "ltx23", {"image": str(kf), "prompt": prompt, "seed": seed,
                                         "audio": str(cut_vocals(proj, s, hq=True)),
                                         "seconds": min(20.0, s.duration + 0.2), **s.params}
            else:
                flow, values = "infinitetalk", {**resolve("lipsync", prof), "image": str(kf), "seed": seed,
                                                "audio": str(cut_vocals(proj, s)), "prompt": prompt, **s.params}
        else:
            continue
        jobs.append((f"{s.id}/video/{prof}/t{t}", "flow",
                     {"flow": flow, "values": values, "out_dir": out_dir, "name": f"{s.id}_{prof}_t{t}"}))
    return jobs


def render(slug: str, stages: list[str] | None = None, scene_ids: list[str] | None = None,
           profile_override: str | None = None) -> dict[str, Any]:
    """Stages: keyframes -> videos -> post. Each stage only queues work whose inputs exist.
    Keyframes and videos run in WAVES: a keyframe chained to the previous clip of its location (continuity
    rule) is generated once that clip exists, then its own clip follows."""
    _install_hooks()
    proj = Project(slug)
    sb = proj.storyboard()
    stages = stages or ["keyframes", "videos", "post"]
    scenes = [s for s in sb.scenes if not scene_ids or s.id in scene_ids]
    report: dict[str, Any] = {}
    proj.log_event("render_start", stages=stages, scenes=[s.id for s in scenes], profile=profile_override)

    if "keyframes" in stages or "videos" in stages:
        kf_acc: dict[str, Any] = {"done": 0, "failed": 0}
        vid_acc = {"done": 0, "failed": 0}
        for _wave in range(len(scenes) + 2):
            ran = 0
            if "keyframes" in stages:
                k = _render_keyframes(proj, sb, scenes, profile_override)
                ran += k["done"]
                kf_acc = {"done": kf_acc["done"] + k["done"], "failed": kf_acc["failed"] + k["failed"],
                          **{key: k[key] for key in ("unresolved_refs", "waiting_on_previous_clip") if key in k}}
            if "videos" in stages:
                jobs = []
                for s in scenes:
                    if _keyframe_stale(proj, sb, s, profile_override):
                        continue  # its keyframe is regenerated from the previous clip's NEW last frame first
                    kf = (_start_image(proj, sb, s, profile_override)
                          if s.method != "still" and not s.clip else None)
                    if kf:
                        jobs += _video_jobs(proj, s, kf, profile_override)
                v = _queue_and_run(proj, jobs, "videos")
                vid_acc = {key: vid_acc[key] + v.get(key, 0) for key in vid_acc}
                ran += v.get("done", 0)
            if not ran:
                break
        if "keyframes" in stages:
            report["keyframes"] = kf_acc
        if "videos" in stages:
            report["videos"] = vid_acc

    if "post" in stages:
        jobs = []
        for s in scenes:
            prof = profile_override or s.profile
            if prof == "draft" or s.clip:
                continue
            for t in range(1, s.takes + 1):
                raw = _done(proj, f"{s.id}/video/{prof}/t{t}")
                if not raw:
                    continue
                src = raw
                if s.upscale:
                    jobs.append(_upscale_job(proj, s, raw, prof, t))
                if s.interpolate and s.method in ("i2v", "flf2v") and s.engine == "wan":
                    src = _done(proj, f"{s.id}/upscale/{prof}/t{t}") if s.upscale else raw
                    if src:
                        jobs.append((f"{s.id}/interp/{prof}/t{t}", "flow",
                                     {"flow": "interpolate", "values": {"video": src, "model": "rife",
                                                                        "multiplier": 2, "source_fps": WAN_FPS},
                                      "out_dir": str(proj.root / "renders" / s.id),
                                      "name": f"{s.id}_{prof}_t{t}_final"}))
        # two passes: upscale first, then interpolation jobs that depend on upscale outputs
        report["post"] = _queue_and_run(proj, jobs, "post")
        if any("/upscale/" in k for k, _, _ in jobs):
            report["post_2"] = render_post_followups(proj, scenes, profile_override)
    proj.log_event("render_end", report=report)
    return report


def _upscale_job(proj: Project, s: Scene, raw: str, prof: str, t: int) -> tuple[str, str, dict[str, Any]]:
    """anime (default for 2D, per-frame, no ghosting) | seedvr2 (real-world restorer). See D16."""
    up = dict(resolve("video.upscale", prof))
    engine = s.upscaler or up.pop("engine", "anime")
    up.pop("engine", None)
    anime_model = up.pop("anime_model", "animevideov3")
    key, out_dir, name = f"{s.id}/upscale/{prof}/t{t}", str(proj.root / "renders" / s.id), f"{s.id}_{prof}_t{t}_up"
    if engine == "anime":
        return (key, "video.upscale_anime", {"video": raw, "out_dir": out_dir, "name": name, "model": anime_model,
                                             "width": up.get("width", 1920), "height": up.get("height", 1080)})
    return (key, "flow", {"flow": "seedvr2_upscale", "values": {**up, "video": raw, "seed": 1},
                          "out_dir": out_dir, "name": name})


def render_post_followups(proj: Project, scenes: list[Scene], profile_override: str | None) -> dict[str, int]:
    jobs = []
    for s in scenes:
        prof = profile_override or s.profile
        for t in range(1, s.takes + 1):
            up = _done(proj, f"{s.id}/upscale/{prof}/t{t}")
            if up and s.interpolate and s.method in ("i2v", "flf2v") and s.engine == "wan" and not _done(proj, f"{s.id}/interp/{prof}/t{t}"):
                jobs.append((f"{s.id}/interp/{prof}/t{t}", "flow",
                             {"flow": "interpolate", "values": {"video": up, "model": "rife", "multiplier": 2,
                                                                "source_fps": WAN_FPS},
                              "out_dir": str(proj.root / "renders" / s.id), "name": f"{s.id}_{prof}_t{t}_final"}))
    return _queue_and_run(proj, jobs, "post")


def check_singer(proj: Project, s: Scene) -> None:
    """Voice/character rule: a lip-sync shot may only show the character whose voice is singing.
    (Seen in review: Minemi was mouthing Hugo's male lines.) Uses per-line voice from music_analysis.json."""
    chars = proj.meta.get("characters", {})
    if not s.singer:
        raise InputError(f"{s.id}: lipsync scene needs 'singer' (one of {sorted(chars) or 'project.json characters'})")
    if s.singer not in chars:
        raise InputError(f"{s.id}: singer '{s.singer}' not declared in project.json 'characters'")
    want = chars[s.singer].get("voice")
    path = proj.root / "analysis" / "music_analysis.json"
    if not want or not path.exists():
        return
    lines = (json.loads(path.read_text(encoding="utf-8")).get("lyrics") or {}).get("lines", [])
    clash = [ln for ln in lines if ln.get("start") is not None and ln.get("end") is not None
             and ln["start"] < s.end and ln["end"] > s.start and ln.get("voice") not in (None, "unknown", want)]
    if clash:
        detail = "; ".join(f"«{ln['text']}» = {ln['voice']} ({ln.get('f0_median')} Hz)" for ln in clash)
        raise InputError(f"{s.id}: singer '{s.singer}' has a {want} voice but this shot contains {detail}. "
                         "Use a character with that voice, or make it a non-lip-sync shot (i2v cutaway).")


def restricted_allowed(meta: dict[str, Any]) -> bool:
    """RESTRICTED models (H3) are opt-in: project.json value if present, else configs/studio.yaml (D20)."""
    return bool(meta.get("allow_restricted_models", config.load().video.allow_restricted_models))


def cut_vocals(proj: Project, s: Scene, hq: bool = False) -> Path:
    """Vocal stem cut to the shot. hq=False: 16 kHz mono (InfiniteTalk/wav2vec2); hq=True: 48 kHz stereo
    (H3 / LTX encode audio with their own VAEs)."""
    from .edit import ff

    stem = proj.root / "audio" / "vocals.wav"
    if not stem.exists():
        raise InputError("audio/vocals.wav missing: run `studio audio separate` into the project's audio/ dir")
    start = s.start if s.vocals_at is None else s.vocals_at
    borrowed = "" if s.vocals_at is None else f"_from{round(start * 1000)}_{round(s.duration * 1000)}ms"
    out = proj.root / "audio" / "shots" / f"{s.id}{borrowed}{'_hq' if hq else ''}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        fmt = ["-ac", "2", "-ar", "48000"] if hq else ["-ac", "1", "-ar", "16000"]
        ff(["-ss", f"{start:.3f}", "-t", f"{s.duration:.3f}", "-i", str(stem), *fmt, str(out)])
    return out


def storyboard_md(slug: str) -> Path:
    """Render storyboard/storyboard.md from the validated JSON (single source of truth)."""
    proj = Project(slug)
    sb = proj.storyboard()
    lines = [f"# {sb.title or slug}", "",
             f"Song {sb.song_duration:.2f} s · {len(sb.scenes)} scenes · {sb.width}x{sb.height} @ {sb.fps} fps", "",
             "| # | time | dur | section | lyric | shot / camera | method | engine | profile | transition |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in sb.scenes:
        lines.append(f"| {s.id} | {s.start:.2f}–{s.end:.2f} | {s.duration:.2f} | {s.section} | {s.lyric} | "
                     f"{s.shot} / {s.camera} | {s.method} | {s.engine} | {s.profile} | {s.transition} |")
    for s in sb.scenes:
        lines += ["", f"## {s.id} — {s.purpose}", f"- **Keyframe** (seed {s.keyframe.seed}): {s.keyframe.prompt}",
                  f"- **Refs:** {', '.join(s.keyframe.refs) or s.keyframe.image or '-'}"]
        if s.end_keyframe:
            lines.append(f"- **End keyframe** (seed {s.end_keyframe.seed}): {s.end_keyframe.prompt}")
        lines.append(f"- **Video** (seed {s.seed}, takes {s.takes}): {s.video_prompt}")
    out = proj.root / "storyboard" / "storyboard.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def resume(slug: str) -> dict[str, Any]:
    proj = Project(slug)
    recovered = proj.store.recover()
    cfg = config.load()
    _install_hooks()
    stats = runner.run_pending(proj.store, max_attempts=cfg.jobs.max_attempts, oom_max_attempts=cfg.jobs.oom_max_attempts)
    proj.log_event("resume", recovered=recovered, stats=stats)
    return {"recovered": recovered, **stats}


def status(slug: str) -> dict[str, Any]:
    proj = Project(slug)
    jobs = proj.store.all()
    sel = proj.selections()
    try:
        sb = proj.storyboard()
        scenes = [s.id for s in sb.scenes]
    except Exception as exc:  # noqa: BLE001
        scenes, sb = [], None
        _log.warning("storyboard invalid", error=str(exc))
    per_scene: dict[str, dict[str, Any]] = {sid: {"jobs": {}, "selected": sel.get(sid, {}).get("take")} for sid in scenes}
    for j in jobs:
        sid = j.key.split("/")[0]
        per_scene.setdefault(sid, {"jobs": {}, "selected": None})["jobs"][j.key] = j.status
    return {"slug": slug, "summary": proj.store.summary(), "scenes": per_scene,
            "analysis": (proj.root / "analysis" / "music_analysis.json").exists(),
            "storyboard_valid": sb is not None, "master": (proj.root / "output" / "master.mov").exists()}


def select(slug: str, scene_id: str, take: int, verdict: str = "approved", reason: str = "") -> None:
    proj = Project(slug)
    sel = proj.selections()
    entry = sel.setdefault(scene_id, {"take": None, "history": []})
    entry["history"].append({"take": take, "verdict": verdict, "reason": reason,
                             "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if verdict == "approved":
        entry["take"] = take
    elif entry.get("take") == take:
        entry["take"] = None
    proj.save_selections(sel)
    proj.log_event("take_" + verdict, scene=scene_id, take=take, reason=reason)


def _best_file(proj: Project, s: Scene, take: int, prof: str) -> str | None:
    """Last valid link of raw -> upscale -> interp. A post output counts only if it was made FROM the current link below
    it: a re-rendered video (new engine/seed, same job key) must not assemble the stale upscale/interp of the old one
    (measured: Ton re-rendered Wan -> H3 still picked the Wan SeedVR2+RIFE files)."""
    best = _done(proj, f"{s.id}/video/{prof}/t{take}")
    if not best:
        return None
    for stage, on in (("upscale", s.upscale), ("interp", s.interpolate)):
        job = proj.store.get(f"{s.id}/{stage}/{prof}/t{take}")
        if not (on and job and job.status == "done" and job.outputs):
            continue
        src = (job.params.get("values") or job.params).get("video")
        if src and Path(src) == Path(best):
            best = job.outputs[0]
    return best


def _scene_media(proj: Project, s: Scene, sel: dict[str, Any], profile: str | None) -> str | None:
    """The file the edit uses for a scene: reused clip > selected take (interp > upscale > raw) > still."""
    if s.clip:
        return str(proj.p(s.clip)) if proj.p(s.clip).exists() else None
    if s.method == "still":
        return str(proj.p(s.keyframe.image)) if s.keyframe.image else _done(proj, f"{s.id}/keyframe")
    take = (sel.get(s.id) or {}).get("take") or 1
    return _best_file(proj, s, take, profile or s.profile) or _best_file(proj, s, take, "draft")


def _edit_item(s: Scene, src: str):
    from . import edit

    speed = s.speed
    if Path(src).suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
        avail = edit.duration(Path(src)) - s.src_in
        needed = s.duration * speed
        if avail < needed and needed / max(avail, 1e-3) <= 1.2:
            speed = avail / s.duration  # gentle slow-down (<=20%) instead of a frozen tail
    return edit.Item(id=s.id, src=src, duration=s.duration, src_in=s.src_in, speed=speed,
                     transition=s.transition, transition_s=s.transition_s, grade=s.grade, grain=s.grain)


def assemble(slug: str, profile: str | None = None, allow_missing: bool = False) -> Path:
    from . import edit

    proj = Project(slug)
    sb = proj.storyboard()
    sel = proj.selections()
    items: list[edit.Item] = []
    missing = []
    for s in sb.scenes:
        src = _scene_media(proj, s, sel, profile)
        if not src:
            missing.append(s.id)
            src = str(proj.p(s.keyframe.image)) if s.keyframe.image else _done(proj, f"{s.id}/keyframe")
        if not src:
            raise InputError(f"{s.id}: nothing to edit (no render, no keyframe)")
        items.append(_edit_item(s, src))
    if missing and not allow_missing:
        raise InputError(f"scenes without renders: {missing} (use --allow-missing to fill with keyframes)")
    out = proj.root / "output" / "master.mov"
    master = edit.assemble(items, proj.song, proj.root / "editing" / "media", out, sb.fps, sb.width, sb.height)
    timeline = [{**it.__dict__} for it in items]
    (proj.root / "editing" / "timeline.json").write_text(json.dumps(timeline, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    edit.write_interchange(items, proj.song, sb.fps, proj.root / "editing", slug)
    proj.log_event("assembled", master=str(master), missing=missing)
    return master


def qc(slug: str, profile: str | None = None) -> dict[str, Any]:
    """Visual QC material for the AGENT to Read before assembling/delivering (previews/qc/):
    cuts_NN.png = [last frame of A | first frame of B] for every cut (orange = same location: check that no
    door/object/person appeared or vanished, props keep their orientation, left/right placement holds), and
    <scene>_sheet.jpg = 3x3 contact sheet of each selected take (identity, eyes, hands, lips, crowd faces)."""
    from .bench import contact_sheet
    from .continuity import Cut, cut_sheets

    proj = Project(slug)
    sb = proj.storyboard()
    sel = proj.selections()
    qdir = proj.root / "previews" / "qc"
    qdir.mkdir(parents=True, exist_ok=True)
    clips: list[tuple[Scene, Path | None]] = []
    sheets, missing = [], []
    for s in sb.scenes:
        src = _scene_media(proj, s, sel, profile)
        if not src and not s.clip:
            src = str(proj.p(s.keyframe.image)) if s.keyframe.image else _done(proj, f"{s.id}/keyframe")
        if not src:
            missing.append(s.id)
        clips.append((s, Path(src) if src else None))
        if src and Path(src).suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
            sheet = contact_sheet(Path(src), qdir / f"{s.id}_sheet.jpg")
            if sheet:
                sheets.append(str(sheet))
    cuts = []
    for (a, src_a), (b, src_b) in zip(clips, clips[1:]):
        if not src_a or not src_b:
            continue
        same = bool(a.location) and a.location == b.location
        a_out = _edit_out(a, src_a) if src_a.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm") else 0.0
        label = f"{a.id} > {b.id}  @{b.start:.2f}s" + (f"  SAME SET: {a.location}" if same else "")
        cuts.append(Cut(label, src_a, a_out, src_b, b.src_in, same))
    pages = cut_sheets(cuts, qdir / "cuts")
    proj.log_event("qc", cuts=len(cuts), sheets=len(sheets), missing=missing)
    return {"cut_sheets": [str(p) for p in pages], "clip_sheets": sheets, "missing": missing,
            "same_location_cuts": [c.label for c in cuts if c.same_location]}


def preview(slug: str, until: float | None = None, profile: str | None = None) -> dict[str, Any]:
    """Cumulative review cut: every contiguous scene that already has media, from 0 s up to `until`, muxed with
    the ORIGINAL song trimmed to that point -> output/progress/progress_000-NNNs.mp4 (+ latest.mp4, overwritten,
    so the reviewer keeps one link). Conformed segments are cached by content hash."""
    import hashlib

    from . import edit

    proj = Project(slug)
    sb = proj.storyboard()
    sel = proj.selections()
    items, waiting = [], None
    for s in sb.scenes:
        if until is not None and s.end > until + 0.05:
            break
        src = _scene_media(proj, s, sel, profile)
        if not src:
            waiting = s.id
            break
        items.append(_edit_item(s, src))
    if not items:
        raise InputError(f"nothing to preview yet: first scene without media is {waiting or sb.scenes[0].id}")
    end = sb.scenes[len(items) - 1].end
    edit.snap_to_grid(items, sb.fps, end)
    work = proj.root / "editing" / "media" / "preview"
    work.mkdir(parents=True, exist_ok=True)
    segs = []
    for it in items:
        key = hashlib.sha1(json.dumps([it.__dict__, sb.fps, sb.width, sb.height, Path(it.src).stat().st_mtime],
                                      sort_keys=True, default=str).encode()).hexdigest()[:12]
        seg = work / f"seg_{it.id}_{key}.mp4"
        if not seg.exists():
            edit.conform(it, seg, sb.fps, sb.width, sb.height)
        segs.append(seg)
    joined = edit.join(segs, items, sb.fps, work / "picture.mp4")
    out_dir = proj.root / "output" / "progress"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"progress_000-{int(round(end)):03d}s.mp4"
    edit.ff(["-i", str(joined), "-t", f"{end:.3f}", "-i", str(proj.song), "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)])
    shutil.copyfile(out, out_dir / "latest.mp4")
    proj.log_event("preview", until=until, end=end, scenes=len(items), waiting_on=waiting, file=str(out))
    return {"file": str(out), "latest": str(out_dir / "latest.mp4"), "end_s": end, "scenes": len(items),
            "next_scene_without_media": waiting}


def export(slug: str, presets: list[str], teasers: list[tuple[float, float]] | None = None) -> list[Path]:
    from . import edit

    proj = Project(slug)
    master = proj.root / "output" / "master.mov"
    if not master.exists():
        raise InputError("no master.mov: run `studio project assemble` first")
    outs = [edit.export(master, proj.root / "output" / f"{slug}_{p}{edit.PRESETS[p][0]}", p) for p in presets]
    for i, (start, length) in enumerate(teasers or []):
        outs.append(edit.vertical_teaser(master, proj.root / "output" / f"{slug}_teaser_{int(length)}s_{i + 1}.mp4",
                                         start, length))
    proj.log_event("exported", files=[str(o) for o in outs])
    return outs
