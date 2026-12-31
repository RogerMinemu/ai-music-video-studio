"""Automated editing on FFmpeg: conform shots, cut/xfade on a frame-exact timeline, mux the
ORIGINAL song, grade, export deliverables, and write interchange timelines (OTIO / EDL / FCP XML).

Timeline item (editing/timeline.json):
  {"id": "s012", "src": "renders/s012/take2.mp4", "src_in": 0.0, "duration": 3.25,
   "speed": 1.0, "transition": "cut" | "xfade" | "fadeblack", "transition_s": 0.5,
   "grade": {"eq": "contrast=1.05:saturation=1.1", "lut": "path.cube"}, "grain": 0}
Durations are snapped to the frame grid; the sum equals the song duration exactly.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import log
from .errors import InputError

_log = log.get("edit")


def ff(args: list[str]) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise InputError(f"ffmpeg failed: {proc.stderr.strip()[-2000:]}\ncmd: {' '.join(cmd)[:1500]}")


def probe(path: Path) -> dict[str, Any]:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def duration(path: Path) -> float:
    return float(probe(path)["format"]["duration"])


def video_fps(path: Path) -> float:
    for s in probe(path)["streams"]:
        if s.get("codec_type") == "video":
            n, d = s["r_frame_rate"].split("/")
            return float(n) / float(d)
    raise InputError(f"no video stream in {path}")


@dataclass
class Item:
    id: str
    src: str
    duration: float
    src_in: float = 0.0
    speed: float = 1.0
    transition: str = "cut"
    transition_s: float = 0.0
    grade: dict[str, Any] = field(default_factory=dict)
    grain: float = 0.0
    frames: int = 0  # filled by snap_to_grid


def snap_to_grid(items: list[Item], fps: float, total_s: float) -> list[Item]:
    """Frame-exact durations whose sum is exactly round(total_s * fps)."""
    target = round(total_s * fps)
    acc_t, acc_f = 0.0, 0
    for it in items:
        acc_t += it.duration
        end_f = round(acc_t * fps)
        it.frames = max(1, end_f - acc_f)
        acc_f += it.frames
    diff = target - acc_f
    if items:
        items[-1].frames = max(1, items[-1].frames + diff)
    return items


def conform(item: Item, out: Path, fps: float, width: int, height: int) -> Path:
    """Trim / retime / scale-crop / grade one shot into an intermediate with exactly item.frames frames."""
    src = Path(item.src)
    if not src.exists():
        raise InputError(f"{item.id}: source not found {src}")
    need_s = item.frames / fps
    vf = []
    if item.speed != 1.0:
        vf.append(f"setpts=PTS/{item.speed}")
    vf += [f"fps={fps}", f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos",
           f"crop={width}:{height}", "setsar=1"]
    if item.grade.get("eq"):
        vf.append(f"eq={item.grade['eq']}")
    if item.grade.get("colorbalance"):
        vf.append(f"colorbalance={item.grade['colorbalance']}")
    if item.grade.get("lut"):
        vf.append(f"lut3d='{Path(item.grade['lut']).as_posix()}'")
    if item.grain:
        vf.append(f"noise=alls={int(item.grain)}:allf=t")
    # pad by cloning the last frame if the source is shorter than the slot (never leave a gap)
    vf += [f"tpad=stop_mode=clone:stop_duration={need_s:.3f}", f"trim=end_frame={item.frames}", "setpts=N/FRAME_RATE/TB"]
    ff(["-ss", f"{item.src_in:.3f}", "-i", str(src), "-an", "-vf", ",".join(vf), "-frames:v", str(item.frames),
        "-c:v", "libx264", "-preset", "slow", "-crf", "10", "-pix_fmt", "yuv420p", "-r", str(fps), str(out)])
    return out


def join(segments: list[Path], items: list[Item], fps: float, out: Path) -> Path:
    if all(it.transition in ("cut", "", None) for it in items[1:]):
        lst = out.with_suffix(".concat.txt")
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in segments), encoding="utf-8")
        ff(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
        return out
    # xfade chain: transition overlaps eat into the incoming shot, keep total length by extending
    inputs: list[str] = []
    for p in segments:
        inputs += ["-i", str(p)]
    chain, last, t_acc = [], "[0:v]", items[0].frames / fps
    for i in range(1, len(segments)):
        it = items[i]
        if it.transition in ("xfade", "fadeblack") and it.transition_s > 0:
            d = min(it.transition_s, it.frames / fps / 2, items[i - 1].frames / fps / 2)
            kind = "fade" if it.transition == "xfade" else "fadeblack"
            # pad the previous output so the overlap doesn't shorten the timeline
            chain.append(f"{last}tpad=stop_mode=clone:stop_duration={d:.4f}[p{i}]")
            chain.append(f"[p{i}][{i}:v]xfade=transition={kind}:duration={d:.4f}:offset={t_acc:.4f}[v{i}]")
        else:
            chain.append(f"{last}[{i}:v]concat=n=2:v=1:a=0[v{i}]")
        last = f"[v{i}]"
        t_acc += it.frames / fps
    ff([*inputs, "-filter_complex", ";".join(chain), "-map", last, "-c:v", "libx264", "-preset", "slow",
        "-crf", "10", "-pix_fmt", "yuv420p", "-r", str(fps), str(out)])
    return out


def mux_master(video: Path, song: Path, out: Path, fps: float) -> Path:
    """Attach the untouched song. Video is cut/padded to the song length frame-exactly."""
    song_s = duration(song)
    frames = round(song_s * fps)
    ff(["-i", str(video), "-i", str(song), "-map", "0:v", "-map", "1:a",
        "-vf", f"tpad=stop_mode=clone:stop_duration=2,trim=end_frame={frames},setpts=N/FRAME_RATE/TB",
        "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-c:a", "pcm_s24le",
        "-t", f"{song_s:.6f}", str(out)])
    return out


PRESETS = {
    # name: (extension, ffmpeg video args, audio args, scale)
    "youtube_1080p": (".mp4", ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                      ["-c:a", "aac", "-b:a", "320k"], "1920:1080"),
    "youtube_4k": (".mp4", ["-c:v", "libx265", "-preset", "slow", "-crf", "18", "-tag:v", "hvc1",
                            "-pix_fmt", "yuv420p10le", "-movflags", "+faststart"],
                   ["-c:a", "aac", "-b:a", "320k"], "3840:2160"),
}


def export(master: Path, out: Path, preset: str) -> Path:
    if preset not in PRESETS:
        raise InputError(f"unknown preset {preset}; available {list(PRESETS)}")
    _, vargs, aargs, scale = PRESETS[preset]
    ff(["-i", str(master), "-vf", f"scale={scale}:flags=lanczos", *vargs, *aargs, str(out)])
    return out


def vertical_teaser(master: Path, out: Path, start: float, length: float, x_center: float = 0.5) -> Path:
    """9:16 1080x1920 crop from the 16:9 master (x_center 0..1 picks the crop window)."""
    ff(["-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(master),
        "-vf", f"crop=ih*9/16:ih:(iw-ih*9/16)*{x_center:.3f}:0,scale=1080:1920:flags=lanczos,"
               f"fade=t=in:st=0:d=0.3,fade=t=out:st={length - 0.4:.3f}:d=0.4",
        "-af", f"afade=t=in:st=0:d=0.3,afade=t=out:st={length - 0.6:.3f}:d=0.6",
        *PRESETS["youtube_1080p"][1], "-c:a", "aac", "-b:a", "256k", str(out)])
    return out


def still(master: Path, t: float, out: Path) -> Path:
    ff(["-ss", f"{t:.3f}", "-i", str(master), "-frames:v", "1", "-q:v", "1", str(out)])
    return out


def write_interchange(items: list[Item], song: Path, fps: float, out_dir: Path, name: str) -> list[Path]:
    """OTIO (+ CMX3600 EDL, FCP7 XML) timeline referencing the ORIGINAL take files."""
    import opentimelineio as otio

    rate = fps
    tl = otio.schema.Timeline(name=name)
    vtrack = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    def media_ref(path: Path, media_rate: float, fallback_frames: int = 0) -> "otio.schema.ExternalReference":
        # fcp_xml needs available_range (full media extent); without it the adapter crashes on start_time.
        # A `still` scene's source is an image: ffprobe gives no duration -> the extent is the shot itself.
        fmt = probe(path).get("format", {}) if path.exists() else {}
        total = round(float(fmt["duration"]) * media_rate) if fmt.get("duration") else fallback_frames
        return otio.schema.ExternalReference(
            target_url=path.resolve().as_uri(),
            available_range=otio.opentime.TimeRange(otio.opentime.RationalTime(0, media_rate),
                                                    otio.opentime.RationalTime(total, media_rate)))

    for it in items:
        # Ranges are expressed at the TIMELINE rate: Wan clips are 16 fps and SMPTE timecode (needed by
        # fcp_xml / EDL) does not support 16 fps. The edit conforms every shot to the timeline rate anyway.
        clip = otio.schema.Clip(
            name=it.id,
            media_reference=media_ref(Path(it.src), rate, round(it.src_in * rate) + it.frames),
            source_range=otio.opentime.TimeRange(
                otio.opentime.RationalTime(round(it.src_in * rate), rate),
                otio.opentime.RationalTime(it.frames, rate)),
        )
        clip.metadata["studio"] = {"speed": it.speed, "transition": it.transition, "grade": it.grade}
        vtrack.append(clip)
    atrack = otio.schema.Track(name="A1", kind=otio.schema.TrackKind.Audio)
    song_s = duration(song)
    atrack.append(otio.schema.Clip(
        name=song.stem, media_reference=media_ref(song, rate),
        source_range=otio.opentime.TimeRange(otio.opentime.RationalTime(0, rate),
                                             otio.opentime.RationalTime(round(song_s * rate), rate))))
    tl.tracks.append(vtrack)
    tl.tracks.append(atrack)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext, adapter in ((".otio", "otio_json"), (".edl", "cmx_3600"), (".xml", "fcp_xml")):
        p = out_dir / f"{name}{ext}"
        try:
            if adapter == "cmx_3600":  # EDL holds a single video track
                single = otio.schema.Timeline(name=name)
                single.tracks.append(vtrack.deepcopy())
                otio.adapters.write_to_file(single, str(p), adapter_name=adapter)
            else:
                otio.adapters.write_to_file(tl, str(p), adapter_name=adapter)
            written.append(p)
        except Exception as exc:  # noqa: BLE001 - one adapter failing must not lose the others
            _log.warning("interchange export failed", adapter=adapter, error=str(exc))
    return written


def assemble(items: list[Item], song: Path, work: Path, out: Path, fps: float = 24.0,
             width: int = 1920, height: int = 1080) -> Path:
    song_s = duration(song)
    snap_to_grid(items, fps, song_s)
    work.mkdir(parents=True, exist_ok=True)
    segs = []
    for i, it in enumerate(items):
        seg = work / f"seg_{i:03d}_{it.id}.mp4"
        conform(it, seg, fps, width, height)
        segs.append(seg)
    joined = join(segs, items, fps, work / "picture.mp4")
    master = mux_master(joined, song, out, fps)
    got = duration(master)
    if abs(got - song_s) > 1.0 / fps:
        raise InputError(f"master duration {got:.3f}s != song {song_s:.3f}s")
    _log.info("master assembled", out=str(out), seconds=round(got, 3), shots=len(items))
    return master
