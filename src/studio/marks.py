"""Pin a small identity mark (mole, freckle, beauty spot) on an animated face, deterministically, in post.

Seen in review (una-peticion-especial, c03 at 0:47): the mole slid down the cheek like a drop of ink. The video
model (MiniMax H3) cannot hold a ~15 px mark: even with the head almost still and the mark painted on the start
image, it slid from beside the mouth toward the jaw over the shot (c05: it also vanished in some frames).
Prompting does not fix it, so the mark is owned by post:

1. the face is tracked with sparse optical flow (Lucas-Kanade on corners inside a face box, the mark area
   excluded, forward-backward check) and a per-frame SIMILARITY transform to frame 0 is fitted with RANSAC
   (`estimateAffinePartial2D`): rotation + uniform scale + translation of the face;
2. the model's own mark is erased in every frame: dark round blobs inside a cheek window around the expected
   position (line art is removed first by a morphological opening, so mouth/jaw lines survive), filled with
   `cv2.inpaint` - cel-shaded skin is flat, so the fill is invisible;
3. the mark is redrawn anti-aliased (supersampled coverage) at the transformed frame-0 position and scale.

QC is DRIFT RELATIVE TO THE FACE, measured at the native frame rate (`measure_mark`): the distance between the mark
found in each frame and where the tracked face says it should be. Sampling frames every 0.5 s against the FRAME
missed the c03 slide entirely.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .errors import InputError

DEFAULT_COLOR = (0x3A, 0x24, 0x20)
SS = 4  # supersampling per axis for the anti-aliased disc


# ----------------------------------------------------------------- video io (rgb24 through ffmpeg, like upscale_anime)
def probe(video: Path) -> tuple[int, int, str]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", str(video)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise InputError(f"cannot read {video}: {out.stderr.strip()[-300:]}")
    st = json.loads(out.stdout)["streams"][0]
    return int(st["width"]), int(st["height"]), st["r_frame_rate"]


def frames(video: Path) -> Iterator[np.ndarray]:
    w, h, _ = probe(video)
    # stderr muted: a reader that stops early (frame 0 only) makes ffmpeg log "Broken pipe"; no frames = error below
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = w * h * 3
    try:
        while True:
            buf = dec.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
    finally:
        dec.stdout.close()
        dec.wait()


# ----------------------------------------------------------------- face tracking
def _gray(rgb: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def boxes(spec) -> list[tuple[int, int, int, int]]:
    """One box (x0, y0, x1, y1) or several (union): lets the face region skip headphones/collars that move with
    the body, e.g. [(upper face), (mouth+chin strip left of the headphones)]."""
    if len(spec) == 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in spec):
        spec = [spec]
    out = [tuple(int(v) for v in b) for b in spec]
    if not out or any(len(b) != 4 or b[2] <= b[0] or b[3] <= b[1] for b in out):
        raise InputError(f"face box must be x0,y0,x1,y1 (x1>x0, y1>y0), got {spec!r}")
    return out


class FaceTracker:
    """Pose of the face region, frame 0 -> frame t (2x3 similarity, or affine).

    Incremental KLT: every step detects FRESH corners in the previous frame inside the face box(es) carried by
    the current pose, tracks them into the new frame (pyramidal LK + forward-backward check), fits the
    frame-to-frame transform with RANSAC and composes it onto the running pose. motion="affine" also models the
    foreshortening of a head that tilts/turns (c05 looks up: similarity put the mark 12 px under the mouth corner,
    affine 4 px; the mouth-corner offset predicted it). Fresh points every frame mean no
    point lives long enough to slide off its feature, and a turning head never strands an old point set
    (measured: a long-lived point set drifted to the jaw on c05 when he raised his head). Use LOCAL boxes
    (eye-nose-mouth-jaw near the mark): ear/hair/headphones move differently when the head turns."""

    MIN_POINTS = 6

    def __init__(self, gray0: np.ndarray, box, exclude: tuple[float, float, float], motion: str = "similarity"):
        if motion not in ("similarity", "affine"):
            raise InputError(f"motion must be similarity or affine, got {motion!r}")
        self.motion = motion
        self.boxes = boxes(box)
        self.exclude = exclude
        self.M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.prev = gray0
        pts = self._detect(gray0, self.M)
        if pts is None or len(pts) < self.MIN_POINTS:
            raise InputError(f"face box {box}: only {0 if pts is None else len(pts)} trackable corners")
        self.npts = len(pts)

    def _detect(self, gray: np.ndarray, M: np.ndarray, avoid=()) -> np.ndarray | None:
        import cv2

        h, w = gray.shape
        mask = np.zeros((h, w), np.uint8)
        for b in self.boxes:
            corners = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float64)
            cv2.fillConvexPoly(mask, (corners @ M[:, :2].T + M[:, 2]).astype(np.int32), 255)
        ex, ey, er = self.exclude
        cx, cy = M @ np.array([ex, ey, 1.0])
        cv2.circle(mask, (int(round(cx)), int(round(cy))), int(round(er * _scale(M))), 0, -1)
        for ax, ay, ar in avoid:  # the model's own (sliding) mark must not anchor the face
            cv2.circle(mask, (int(round(ax)), int(round(ay))), int(round(2.5 * ar)), 0, -1)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=400, qualityLevel=0.01, minDistance=4, mask=mask,
                                      blockSize=7)
        return None if pts is None else pts.reshape(-1, 2).astype(np.float32)

    def step(self, gray: np.ndarray, avoid=()) -> np.ndarray:
        """Advance to `gray`. `avoid`: (x, y, r) circles in the PREVIOUS frame to keep out of the anchors."""
        import cv2

        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        dM = None
        pts = self._detect(self.prev, self.M, avoid)
        self.npts = 0 if pts is None else len(pts)
        if pts is not None and len(pts) >= self.MIN_POINTS:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts.reshape(-1, 1, 2), None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **lk)
            nxt, back = nxt.reshape(-1, 2), back.reshape(-1, 2)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - pts, axis=1) < 0.5)
            if ok.sum() >= self.MIN_POINTS:
                fit = cv2.estimateAffinePartial2D if self.motion == "similarity" else cv2.estimateAffine2D
                dM, _ = fit(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=3000,
                            confidence=0.995, refineIters=20)
        if dM is not None:  # else hold the pose (no evidence of motion) rather than jump
            self.M = (np.vstack([dM, [0.0, 0.0, 1.0]]) @ np.vstack([self.M, [0.0, 0.0, 1.0]]))[:2]
        self.prev = gray
        return self.M


def _scale(M: np.ndarray) -> float:
    return float(math.sqrt(abs(np.linalg.det(M[:, :2]))))


# ----------------------------------------------------------------- mark detection / erase / draw
@dataclass
class Blob:
    x: float
    y: float
    r: float
    mask: np.ndarray  # full-frame bool mask of the blob's dark pixels
    dist: float       # to the expected position


def find_blobs(rgb: np.ndarray, cx: float, cy: float, r: float, search: float) -> list[Blob]:
    """Dark round blobs of ~mark size within `search` px of (cx, cy), nearest first. Line art (mouth, jaw, eye
    lines) is removed by an opening wider than the line weight; pupils/piercings fail the size gate."""
    import cv2

    h, w = rgb.shape[:2]
    x0, y0 = max(0, int(cx - search - 2 * r)), max(0, int(cy - search - 2 * r))
    x1, y1 = min(w, int(cx + search + 2 * r) + 1), min(h, int(cy + search + 2 * r) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    lum = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    skin = float(np.percentile(lum, 70))
    dark = (lum < 0.55 * skin).astype(np.uint8)
    k = max(1, int(round(0.55 * r)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, disk)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)
    area0 = math.pi * r * r
    out: list[Blob] = []
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        if bx == 0 or by == 0 or bx + bw >= x1 - x0 or by + bh >= y1 - y0:
            continue  # cut by the window: a slice of something bigger (headphone pad, hair), not a mark
        if not (0.3 * area0 <= area <= 2.6 * area0) or not (0.55 <= bw / max(bh, 1) <= 1.8):
            continue
        if area / float(bw * bh) < 0.55:
            continue
        comp = (labels == i).astype(np.uint8)
        grown = cv2.dilate(comp, disk) & dark  # restore the soft rim the opening shaved off
        # darkness-weighted centroid of the whole mark: the opened component alone is biased ~1 px on small marks
        core = cv2.dilate(comp, np.ones((3, 3), np.uint8))  # 1 px only: a mouth line touching the rim must not pull it
        wgt = np.where(core > 0, np.clip(skin - lum, 0, None), 0.0)
        yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
        gx, gy = float((wgt * xx).sum() / wgt.sum()) + x0, float((wgt * yy).sum() / wgt.sum()) + y0
        d = math.hypot(gx - cx, gy - cy)
        if d > search:
            continue
        full = np.zeros((h, w), bool)
        full[y0:y1, x0:x1] = grown.astype(bool)
        out.append(Blob(float(gx), float(gy), math.sqrt(area / math.pi), full, d))
    return sorted(out, key=lambda b: b.dist)


def erase(rgb: np.ndarray, blobs: list[Blob], pad: int = 3) -> np.ndarray:
    import cv2

    if not blobs:
        return rgb
    mask = np.zeros(rgb.shape[:2], np.uint8)
    for b in blobs:
        mask[b.mask] = 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
    return cv2.inpaint(rgb, mask, 5, cv2.INPAINT_TELEA)


def draw_disc(rgb: np.ndarray, cx: float, cy: float, r: float, color: tuple[int, int, int]) -> np.ndarray:
    """Anti-aliased filled disc: per-pixel coverage from SS x SS subsamples."""
    h, w = rgb.shape[:2]
    x0, x1 = max(0, int(math.floor(cx - r - 2))), min(w, int(math.ceil(cx + r + 2)) + 1)
    y0, y1 = max(0, int(math.floor(cy - r - 2))), min(h, int(math.ceil(cy + r + 2)) + 1)
    if x1 <= x0 or y1 <= y0:
        return rgb
    off = (np.arange(SS) + 0.5) / SS
    ys = (np.arange(y0, y1)[:, None] + off[None, :]).reshape(-1)       # pixel centres at +0.5
    xs = (np.arange(x0, x1)[:, None] + off[None, :]).reshape(-1)
    inside = ((xs[None, :] - (cx + 0.5)) ** 2 + (ys[:, None] - (cy + 0.5)) ** 2) <= r * r
    cov = inside.reshape(y1 - y0, SS, x1 - x0, SS).mean(axis=(1, 3))[..., None]
    out = rgb.copy()
    patch = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(patch * (1 - cov) + np.array(color, np.float32) * cov + 0.5, 0, 255).astype(np.uint8)
    return out


def parse_color(spec: str | tuple[int, int, int] | None) -> tuple[int, int, int] | None:
    """'#3a2420' | (r, g, b) | 'auto' / None (= sampled from the frame-0 mark)."""
    if spec is None or spec == "auto":
        return None
    if isinstance(spec, tuple):
        return spec
    s = spec.lstrip("#")
    if len(s) != 6:
        raise InputError(f"color must be #rrggbb or auto, got {spec!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


# ----------------------------------------------------------------- the two entry points
def _start(first: np.ndarray, x: float, y: float, radius: float, face_box, refine: bool, search0: float,
           motion: str = "similarity"):
    if refine:
        found = find_blobs(first, x, y, radius, search0)
        if not found:
            raise InputError(f"no mark of radius ~{radius} px near ({x:.0f}, {y:.0f}) in frame 0")
        b = found[0]
        x, y, radius = b.x, b.y, b.r
    tracker = FaceTracker(_gray(first), face_box, (x, y, 2.5 * radius), motion)
    return x, y, radius, tracker


def _summary(drifts: list[float | None]) -> dict[str, Any]:
    seen = [d for d in drifts if d is not None]
    return {"frames": len(drifts), "present_frames": len(seen),
            "present_pct": round(100.0 * len(seen) / max(1, len(drifts)), 1),
            "max_drift_px": round(max(seen), 2) if seen else None,
            "mean_drift_px": round(float(np.mean(seen)), 2) if seen else None,
            "missing_frames": [i for i, d in enumerate(drifts) if d is None]}


def measure_mark(video: Path, x: float, y: float, radius: float, face_box, search: float | None = None,
                 refine: bool = True, motion: str = "similarity") -> dict[str, Any]:
    """Per-frame drift of the mark relative to the tracked face (px) and presence, at the native frame rate."""
    it = frames(video)
    first = next(it, None)
    if first is None:
        raise InputError(f"{video}: no frames")
    x, y, radius, tracker = _start(first, x, y, radius, face_box, refine, search or 4 * radius, motion)
    search = search or 4 * radius
    drifts: list[float | None] = []
    track: list[dict[str, Any]] = []
    avoid: list[tuple[float, float, float]] = []
    for t, rgb in enumerate(_chain(first, it)):
        M = tracker.M if t == 0 else tracker.step(_gray(rgb), avoid)
        ex, ey = M @ np.array([x, y, 1.0])
        found = find_blobs(rgb, ex, ey, radius * _scale(M), search * _scale(M))
        avoid = [(b.x, b.y, b.r) for b in found]
        drifts.append(found[0].dist if found else None)
        track.append({"t": t, "expected": [round(float(ex), 2), round(float(ey), 2)],
                      "found": [round(found[0].x, 2), round(found[0].y, 2)] if found else None})
    return {"mark": {"x": round(x, 2), "y": round(y, 2), "r": round(radius, 2)}, **_summary(drifts),
            "track": track}


def _chain(first: np.ndarray, rest: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
    yield first
    yield from rest


def pin_mark(src: Path, dst: Path, x: float, y: float, radius: float, face_box,
             color: str | tuple[int, int, int] | None = "auto", search: float | None = None, refine: bool = True,
             crf: float = 12.0, motion: str = "similarity", draw: bool = True,
             draw_radius: float | None = None, follow: bool = False) -> dict[str, Any]:
    """Erase the model's mark and redraw it glued to the tracked face. Writes `dst` (caller makes it unique).
    draw=False only ERASES (a mark the model put on the wrong cheek, e.g. d02 showed Dani's right cheek).
    follow=True redraws on the mark FOUND in each frame (tracked position only when it is missing): resizes an oversized
    mark that already rides the face well, when a head turn makes the face anchor unreliable. draw_radius = new size.
    Returns the 'before' drift stats of the model's mark plus the parameters used."""
    if dst.exists():
        raise InputError(f"{dst} exists: never overwrite a take")
    w, h, fps = probe(src)
    it = frames(src)
    first = next(it, None)
    if first is None:
        raise InputError(f"{src}: no frames")
    x, y, radius, tracker = _start(first, x, y, radius, face_box, refine, search or 4 * radius, motion)
    search = search or 4 * radius
    col = parse_color(color)
    if col is None:  # the frame-0 mark's own core colour (lighting-matched: blue-lit c03 vs warm a08)
        yy, xx = np.mgrid[0:h, 0:w]
        core = (xx - x) ** 2 + (yy - y) ** 2 <= (0.5 * radius) ** 2
        col = tuple(int(v) for v in np.median(first[core], axis=0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", fps, "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
                            "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "copy",
                            "-shortest", str(dst)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    drifts: list[float | None] = []
    n = 0
    try:
        avoid: list[tuple[float, float, float]] = []
        for t, rgb in enumerate(_chain(first, it)):
            M = tracker.M if t == 0 else tracker.step(_gray(rgb), avoid)
            s = _scale(M)
            ex, ey = M @ np.array([x, y, 1.0])
            found = find_blobs(rgb, ex, ey, radius * s, search * s)
            avoid = [(b.x, b.y, b.r) for b in found]
            drifts.append(found[0].dist if found else None)
            out = erase(rgb, found)
            if draw:
                px, py = (found[0].x, found[0].y) if follow and found else (float(ex), float(ey))
                out = draw_disc(out, px, py, (draw_radius or radius) * s, col)
            enc.stdin.write(out.tobytes())
            n += 1
    finally:
        enc.stdin.close()
        err = enc.stderr.read().decode(errors="replace")
        enc.wait()
    if enc.returncode != 0 or not n:
        raise InputError(f"pin-mark encode failed ({n} frames): {err[-600:]}")
    return {"frames": n, "mark": {"x": round(x, 2), "y": round(y, 2), "r": round(radius, 2)}, "color": list(col),
            "face_box": [list(b) for b in boxes(face_box)], "search": round(search, 1), "motion": motion, "draw": draw,
            "before": _summary(drifts)}
