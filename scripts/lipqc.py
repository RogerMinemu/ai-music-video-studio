"""Lip-sync QC sheet: 8 fps face crops of a take with the REAL voice level under each tile.

    .venv/Scripts/python scripts/lipqc.py <slug> <scene> <take> "x0,y0,x1,y1" [--clip file.mp4]

Box = face crop in 1080p coordinates. Green bar = voice, orange = faint, grey = silence. The mouth must move on
green and rest on grey (held note: stay open). Honours the scene's `vocals_at`. Writes projects/<slug>/review/lips/.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from studio import marks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug"), ap.add_argument("scene"), ap.add_argument("take", type=int), ap.add_argument("box")
    ap.add_argument("--clip", help="check this file instead of the job's raw take")
    ap.add_argument("--profile", default="production")
    a = ap.parse_args()
    proj = ROOT / "projects" / a.slug
    x0, y0, x1, y1 = (int(v) for v in a.box.split(","))
    scenes = json.loads((proj / "storyboard/storyboard.json").read_text(encoding="utf-8"))["scenes"]
    s = next(x for x in scenes if x["id"] == a.scene)
    clip = a.clip
    if not clip:
        row = sqlite3.connect(proj / ".state/jobs.db").execute(
            "select outputs from jobs where key=?", (f"{a.scene}/video/{a.profile}/t{a.take}",)).fetchone()
        if not row:
            raise SystemExit(f"no job for {a.scene} take {a.take} ({a.profile})")
        clip = json.loads(row[0])[0]
    clip = Path(clip) if Path(clip).is_absolute() else proj / clip
    num, den = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                               "-of", "csv=p=0", str(clip)], capture_output=True, text=True).stdout.strip().split("/")
    fps, dur = float(num) / float(den), s["end"] - s["start"]
    at = s["start"] if s.get("vocals_at") is None else s["vocals_at"]
    voice = np.frombuffer(subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(at), "-t", str(dur), "-i", str(proj / "audio/vocals.wav"), "-ac", "1", "-ar", "16000",
         "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
    tiles, step = [], max(1, round(fps / 8))
    for n, rgb in enumerate(marks.frames(clip)):
        t = n / fps
        if t >= dur:
            break
        if n % step:
            continue
        seg = voice[int(t * 16000):int((t + 0.125) * 16000)]
        db = 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-6) if len(seg) else -120
        full = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (1920, 1080))
        c = cv2.resize(full[y0:y1, x0:x1], (200, 200))
        cv2.rectangle(c, (0, 190), (200, 200), (0, 220, 0) if db > -32 else (0, 160, 200) if db > -42 else (40, 40, 40), -1)
        cv2.putText(c, f"{t:.2f}", (3, 14), 0, .45, (0, 255, 255), 1)
        tiles.append(c)
    while len(tiles) % 12:
        tiles.append(np.zeros_like(tiles[0]))
    out = proj / "review/lips" / f"{a.scene}_t{a.take}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)]))[1].tofile(str(out))
    print(f"{out}  <- {clip.name}")


if __name__ == "__main__":
    main()
