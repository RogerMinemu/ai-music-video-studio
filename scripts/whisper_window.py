"""What is really sung in a window? Transcribes the ORIGINAL MIX and the vocal stem side by side (word times in song time).

    .venv/Scripts/python scripts/whisper_window.py <slug> <start_s> <duration_s> [--language es]

Use it when the stem is silent where the lyrics expect a line: the separator can lose a phrase that the mix still has
(measured: chorus 2 of "Una petición especial", 94.7-99.6 s). Then set the scene's `vocals_at` to the same line elsewhere.
Short windows make Whisper hallucinate ("¡Suscríbete al canal!", measured with 8 s): the window is widened to >= 15 s with
the sung lines around it. Trust words that match the known lyrics with a probability > 0.5; ignore the rest.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studio.env import bootstrap_env  # noqa: E402

bootstrap_env()
import numpy as np  # noqa: E402

import studio.audio.analyze as analyze  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug"), ap.add_argument("start", type=float), ap.add_argument("duration", type=float)
    ap.add_argument("--language", default="es")
    a = ap.parse_args()
    pad = max(3.0, (15.0 - a.duration) / 2)
    a.start, a.duration = max(0.0, a.start - pad), a.duration + 2 * pad
    proj = ROOT / "projects" / a.slug
    song = next(p for p in sorted((proj / "input/song").iterdir()) if p.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a"))
    model = analyze._whisper(a.language)
    for name, src in (("mix", song), ("stem", proj / "audio/vocals.wav")):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a.start), "-t", str(a.duration), "-i", str(src), "-ac", "1", "-ar",
                              "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
        res = model.transcribe(np.frombuffer(raw, np.float32).copy(), language=a.language, word_timestamps=True, vad=False)
        print(f"## {name} ({src.name})")
        for seg in res.segments:
            print("  ", " ".join(f"{w.word.strip()}[{a.start + w.start:.2f}-{a.start + w.end:.2f}|{w.probability:.2f}]" for w in seg.words))


if __name__ == "__main__":
    main()
