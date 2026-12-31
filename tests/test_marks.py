"""studio.marks: a mark pinned in post stays glued to a moving face while the model's own mark slides away."""
import shutil
import subprocess

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

from studio import marks  # noqa: E402

W, H, N, FPS = 320, 240, 30, 24
P0 = (175.0, 150.0)   # mark centre in frame 0 (pixel-index coordinates)
R = 5.0
SKIN = (235, 180, 150)


def _pose(t: int) -> np.ndarray:
    """Similarity: slow rotation + zoom about the face centre + drift (a head moving in a held shot)."""
    M = cv2.getRotationMatrix2D((160.0, 120.0), 0.4 * t, 1.0 + 0.004 * t)
    M[0, 2] += 1.2 * t
    M[1, 2] -= 0.6 * t
    return M


def _face() -> np.ndarray:
    img = np.full((H, W, 3), (60, 70, 90), np.uint8)
    line = (30, 20, 20)
    cv2.fillPoly(img, [np.array([[70, 95], [100, 20], [160, 8], [230, 25], [252, 95], [212, 52], [160, 44],
                                 [108, 56]])], (25, 20, 30))
    cv2.ellipse(img, (160, 125), (88, 100), 0, 0, 360, SKIN, -1)
    cv2.ellipse(img, (160, 125), (88, 100), 0, 0, 360, line, 2)
    for ex in (125, 195):
        cv2.ellipse(img, (ex, 95), (14, 9), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (ex, 95), (14, 9), 0, 0, 360, line, 2)
        cv2.circle(img, (ex, 96), 6, (60, 40, 30), -1)
        cv2.line(img, (ex - 16, 76), (ex + 14, 71), line, 3)
    cv2.polylines(img, [np.array([[160, 105], [151, 133], [164, 136]])], False, line, 2)
    cv2.line(img, (138, 162), (178, 157), line, 2)
    cv2.line(img, (178, 157), (183, 152), line, 2)
    return img


def _make_clip(path, drift_per_frame: float) -> None:
    """The 'model' draws the mark sliding down the cheek (drift in face coordinates), like H3 did on c03."""
    face = _face()
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p",
                            str(path)], stdin=subprocess.PIPE)
    for t in range(N):
        M = _pose(t)
        frame = cv2.warpAffine(face, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(60, 70, 90))
        mx, my = M @ np.array([P0[0], P0[1] + drift_per_frame * t, 1.0])
        frame = marks.draw_disc(frame, mx, my, R * marks._scale(M), (0x3A, 0x24, 0x20))
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0


@pytest.mark.parametrize("motion", ["similarity", "affine"])
def test_pin_mark_stays_on_the_moving_face(tmp_path, motion):
    src, dst = tmp_path / "model.mp4", tmp_path / "pinned.mp4"
    _make_clip(src, drift_per_frame=0.5)
    meta = marks.pin_mark(src, dst, P0[0], P0[1], R, (75, 15, 250, 225), color="#3a2420", motion=motion)
    assert meta["frames"] == N
    assert meta["before"]["max_drift_px"] > 10          # the model's mark really slid (~14.5 px)
    for t, frame in enumerate(marks.frames(dst)):
        M = _pose(t)
        ex, ey = M @ np.array([P0[0], P0[1], 1.0])
        found = marks.find_blobs(frame, ex, ey, R, search=6)
        assert found, f"frame {t}: mark missing"
        assert found[0].dist <= 1.5, f"frame {t}: pinned mark {found[0].dist:.2f} px off"
        if t >= 20:  # the model's slid mark is gone: skin where it was (>= 10 px below the pinned one)
            ox, oy = M @ np.array([P0[0], P0[1] + 0.5 * t, 1.0])
            lum = cv2.cvtColor(frame[int(oy) - 1:int(oy) + 2, int(ox) - 1:int(ox) + 2], cv2.COLOR_RGB2GRAY)
            assert lum.mean() > 0.8 * (0.299 * SKIN[0] + 0.587 * SKIN[1] + 0.114 * SKIN[2])


def test_measure_mark_reports_drift_and_presence(tmp_path):
    src = tmp_path / "model.mp4"
    _make_clip(src, drift_per_frame=0.5)
    rep = marks.measure_mark(src, P0[0], P0[1], R, (75, 15, 250, 225))
    assert rep["present_pct"] == 100.0
    assert 12.0 <= rep["max_drift_px"] <= 17.0            # true slide at t=29: 14.5 px (x scale)
    assert rep["track"][0]["found"] is not None


def test_pin_mark_never_overwrites(tmp_path):
    src = tmp_path / "model.mp4"
    _make_clip(src, drift_per_frame=0.0)
    with pytest.raises(Exception):
        marks.pin_mark(src, src, P0[0], P0[1], R, (75, 15, 250, 225))


def test_erase_only_removes_the_mark(tmp_path):
    """d02: the model drew the mole on the wrong cheek -> remove it, draw nothing."""
    src, dst = tmp_path / "model.mp4", tmp_path / "erased.mp4"
    _make_clip(src, drift_per_frame=0.3)
    meta = marks.pin_mark(src, dst, P0[0], P0[1], R, (75, 15, 250, 225), draw=False)
    assert meta["before"]["present_pct"] == 100.0
    for t, frame in enumerate(marks.frames(dst)):
        ex, ey = _pose(t) @ np.array([P0[0], P0[1] + 0.3 * t, 1.0])
        assert not marks.find_blobs(frame, ex, ey, R, search=8), f"frame {t}: mark still there"


def test_follow_resizes_the_mark_in_place(tmp_path):
    """o02: the model's mole rode the face but was twice the size -> same place, smaller."""
    src, dst = tmp_path / "model.mp4", tmp_path / "small.mp4"
    _make_clip(src, drift_per_frame=0.3)
    marks.pin_mark(src, dst, P0[0], P0[1], R, (75, 15, 250, 225), color="#3a2420", draw_radius=3.5, follow=True)
    for t, (before, after) in enumerate(zip(marks.frames(src), marks.frames(dst))):
        ex, ey = _pose(t) @ np.array([P0[0], P0[1] + 0.3 * t, 1.0])
        old, new = marks.find_blobs(before, ex, ey, R, 8), marks.find_blobs(after, ex, ey, 3.5, 8)
        assert old and new, f"frame {t}: mark lost"
        # contract of follow: redrawn on the mark that was FOUND (the synthetic one brushes the mouth line), smaller
        assert np.hypot(new[0].x - old[0].x, new[0].y - old[0].y) <= 0.5 and new[0].r < 4.2, f"frame {t}"
