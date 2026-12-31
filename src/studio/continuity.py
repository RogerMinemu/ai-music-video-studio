"""Shot continuity + visual QC of cuts.

Failures seen in review (una-peticion-especial, cut v04 -> v05):
  * a DOOR appeared in the bedroom: v05's keyframe was generated from v04's *keyframe* (= the FIRST frame of
    v04), so Qwen re-imagined the room instead of continuing what the viewer had just seen;
  * the phone FLIPPED: in v04 we see its back (correct), in v05 the screen faces the camera while the boy
    reads it — the image model "cheated" to show the screen content.
Fix: shots of the same `location` are chained through the previous clip's LAST frame, readable props get
an orientation sentence, and every CUT (not only every clip) is inspected on a sheet.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .errors import InputError

CONTINUITY_SUFFIX = (" Continuity: image {n} is the previous shot of this same location. Keep its room layout, "
                     "furniture, props, lighting and wardrobe; show only what this camera angle would see of that "
                     "same place. Do not add doors, windows, furniture, objects or people that are not in image {n}.")

# Staging rule (una-peticion-especial a02->a03): for a new angle on the SAME moment Qwen turned
# Minemi sideways and re-staged the room (a lamp appeared) instead of moving the camera. Consecutive shots of the
# same location = same moment: the actors are frozen in their staging and only the camera moves.
STAGING_SUFFIX = (" Same moment as image {n}: every character keeps exactly the same pose, seat, position and facing "
                  "direction in the room as in image {n}, and the furniture stays where it is; ONLY THE CAMERA moves "
                  "to the new angle (e.g. behind her shoulder, closer, higher, from the side), keeping screen direction "
                  "(180-degree rule).")

# Handheld-screen rule: a phone/tablet faces whoever is using it. Only HANDHELD devices: a TV or a letter
# on a desk may legitimately be seen by the camera. To SHOW the content, write an over-the-shoulder / insert
# / POV shot explicitly (then the rule is not injected).
_HANDHELD = re.compile(r"\b(phone|smartphone|mobile phone|cellphone|tablet)s?\b", re.I)
_SHOWS_CONTENT = re.compile(r"over[- ]the[- ]shoulder|\binsert\b|screen faces the camera|shows? the screen to|"
                            r"\bpov\b|point of view", re.I)
PROPS_KEYFRAME = (" Prop orientation: a phone held by someone faces that person; while they look at it the camera "
                  "sees the BACK of the phone, not its screen.")
PROPS_VIDEO = " The phone keeps facing the person holding it and never turns its screen toward the camera."


# "no phone", "never a phone or hands", "without a phone": a NEGATED mention must not trigger the rule — the rule's
# sentence DESCRIBES a held phone, so it made Qwen draw phantom phones+hands (measured: bridge b02/b03, 3 attempts).
_NEGATED = re.compile(r"\b(?:no|without|not|never|nor)\b[^.,;:]{0,40}?\b(?:phone|smartphone|mobile phone|cellphone|"
                      r"tablet)s?\b", re.I)


def needs_prop_rule(*texts: str) -> bool:
    text = _NEGATED.sub(" ", " ".join(t for t in texts if t))
    return bool(_HANDHELD.search(text)) and not _SHOWS_CONTENT.search(text)


# ----------------------------------------------------------------- last frame of a clip
def sharpness(img: Image.Image) -> float:
    """Variance of the Laplacian (higher = sharper; motion blur lowers it)."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def pick_end_frame(scores: list[float], tolerance: float = 0.85) -> int:
    """Index (time order) of the LATEST frame whose sharpness >= tolerance x the sharpest: prefers the real
    end of the shot, but skips a motion-blurred last frame."""
    if not scores:
        raise ValueError("no frames")
    best = max(scores)
    return max(i for i, sc in enumerate(scores) if sc >= tolerance * best)


def last_frame(video: Path, out: Path, end_at: float | None = None, window: int = 4) -> Path:
    """Write the frame the viewer last sees of `video` (cut point `end_at` s, default = end of file)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="_lastframe_", dir=out.parent))
    try:
        seek = ["-sseof", "-1"] if end_at is None else ["-ss", f"{max(0.0, end_at - 1.0):.3f}", "-to",
                                                          f"{end_at:.3f}"]
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *seek, "-i", str(video),
                               str(tmp / "f_%04d.png")], capture_output=True, text=True)
        frames = sorted(tmp.glob("f_*.png"))[-window:]
        if not frames:
            raise InputError(f"could not read the last frames of {video}: {proc.stderr.strip()[-500:]}")
        scores = []
        for f in frames:
            with Image.open(f) as im:
                scores.append(sharpness(im))
        shutil.copyfile(frames[pick_end_frame(scores)], out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def _grab(src: Path, t: float, last: bool, dst: Path) -> Path:
    if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        return src
    if last:
        args = ["-ss", f"{max(0.0, t - 0.5):.3f}", "-to", f"{t:.3f}", "-i", str(src), "-update", "1"]
    else:
        args = ["-ss", f"{t:.3f}", "-i", str(src), "-frames:v", "1"]
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args, str(dst)], capture_output=True)
    if not dst.exists():
        raise InputError(f"could not grab a frame of {src} at {t:.2f}s")
    return dst


# ----------------------------------------------------------------- cut sheet
@dataclass
class Cut:
    label: str
    a: Path          # outgoing clip (or still)
    a_out: float     # edit-out time inside a (s)
    b: Path          # incoming clip (or still)
    b_in: float      # edit-in time inside b (s)
    same_location: bool


SAME_COLOR, OTHER_COLOR = (255, 140, 0), (70, 70, 70)


def cut_sheets(cuts: list[Cut], out_stem: Path, tile_w: int = 400, per_row: int = 3, rows: int = 3) -> list[Path]:
    """Sheets of [last frame of A | first frame of B] per cut, 9 cuts per page. Same-location cuts are
    framed in orange: check props, doors/windows, people and left/right placement there first."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    tile_h = tile_w * 9 // 16
    band, gap, pad = 26, 4, 10
    cell_w, cell_h = 2 * tile_w + gap + 2 * pad, tile_h + band + 2 * pad
    font = ImageFont.load_default(size=17)
    pages: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="_cuts_", dir=out_stem.parent) as td:
        tmp = Path(td)
        per_page = per_row * rows
        for p in range(0, len(cuts), per_page):
            chunk = cuts[p:p + per_page]
            n_rows = (len(chunk) + per_row - 1) // per_row
            sheet = Image.new("RGB", (per_row * cell_w, n_rows * cell_h), (16, 16, 16))
            draw = ImageDraw.Draw(sheet)
            for i, c in enumerate(chunk):
                x0, y0 = (i % per_row) * cell_w, (i // per_row) * cell_h
                color = SAME_COLOR if c.same_location else OTHER_COLOR
                draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=color, width=4)
                draw.text((x0 + pad, y0 + pad - 2), c.label, fill=color, font=font)
                for j, (src, t, last) in enumerate(((c.a, c.a_out, True), (c.b, c.b_in, False))):
                    f = _grab(src, t, last, tmp / f"{p + i}_{j}.png")
                    with Image.open(f) as im:
                        tile = ImageOps.pad(im.convert("RGB"), (tile_w, tile_h), color=(0, 0, 0))
                    sheet.paste(tile, (x0 + pad + j * (tile_w + gap), y0 + pad + band))
            path = out_stem.with_name(f"{out_stem.name}_{p // per_page + 1:02d}.png")
            sheet.save(path)
            pages.append(path)
    return pages
