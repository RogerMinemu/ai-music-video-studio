"""Music analysis -> music_analysis.json (the contract every storyboard is built on).

Tools (all local): beat_this (beats/downbeats), librosa (energy, onsets, spectra, novelty),
stable-ts + faster-whisper large-v3 (forced alignment of KNOWN lyrics; transcription fallback).
Sections come from Suno lyric tags when available (aligned + snapped to downbeats) — far more
reliable than unsupervised structure detection; novelty segmentation is the fallback.
Honesty rule: anything not measured is reported as such (e.g. instrument recognition).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import config, log
from . import lyrics as lyr

_log = log.get("audio.analyze")
SR = 22050
HOP = 512


def _r(x: float, n: int = 3) -> float:
    return round(float(x), n)


def duration_of(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


# ------------------------------------------------------------------ rhythm
def beats_downbeats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from beat_this.inference import File2Beats

    f2b = File2Beats(checkpoint_path="final0", device="cuda" if torch.cuda.is_available() else "cpu", dbn=False)
    beats, downbeats = f2b(str(path))
    del f2b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def tempo_info(beats: np.ndarray, downbeats: np.ndarray) -> dict[str, Any]:
    ibi = np.diff(beats)
    bpm = 60.0 / np.median(ibi) if len(ibi) else 0.0
    # Stability from inter-beat intervals (robust); per-bar values are noisy when a downbeat is missed.
    spread = float((np.percentile(ibi, 90) - np.percentile(ibi, 10)) / np.median(ibi)) if len(ibi) > 4 else 1.0
    per_bar = []
    counts = []
    for a, b in zip(downbeats[:-1], downbeats[1:]):
        inside = beats[(beats >= a - 1e-3) & (beats < b - 1e-3)]
        counts.append(len(inside))
        per_bar.append({"t": _r(a), "bpm": _r(60.0 * len(inside) / (b - a), 1) if b > a else None})
    meter = int(np.bincount(counts).argmax()) if counts else 4
    irregular = [p["t"] for p, c in zip(per_bar, counts) if c != meter]
    return {"bpm": _r(bpm, 2), "bpm_double_time": _r(2 * bpm, 2), "bpm_half_time": _r(bpm / 2, 2),
            "beat_level_note": "beat_this tracks the felt pulse; half/double-time readings are equally valid "
                               "(compare with the Suno style box)",
            "beats_per_bar": meter, "time_signature": f"{meter}/4",
            "tempo_stable": spread < 0.12, "ibi_spread": _r(spread, 3),
            "irregular_bars": irregular, "tempo_curve": per_bar}


# ------------------------------------------------------------------ energy / onsets / silences
def energy_features(y: np.ndarray) -> dict[str, Any]:
    import librosa

    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    times = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=HOP)
    lo, hi = np.percentile(rms, 5), np.percentile(rms, 95)
    norm = np.clip((rms - lo) / max(hi - lo, 1e-9), 0, 1)
    # 2 Hz curve
    step = int(0.5 * SR / HOP)
    curve = [{"t": _r(times[i]), "e": _r(norm[i:i + step].mean(), 3)} for i in range(0, len(norm), step)]
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    peaks = librosa.util.peak_pick(onset, pre_max=8, post_max=8, pre_avg=20, post_avg=20, delta=0.3, wait=10)
    thr = np.percentile(onset[peaks], 85) if len(peaks) else np.inf
    accents = [{"t": _r(times[p]), "strength": _r(onset[p] / onset.max(), 3)} for p in peaks if onset[p] >= thr]
    # silences: < -40 dB from peak for >= 0.4 s
    silent = db < -40
    silences, start = [], None
    for i, s in enumerate(silent):
        if s and start is None:
            start = i
        if (not s or i == len(silent) - 1) and start is not None:
            if times[i] - times[start] >= 0.4:
                silences.append({"start": _r(times[start]), "end": _r(times[i])})
            start = None
    return {"times": times, "norm": norm, "curve": curve, "accents": accents, "silences": silences}


def spectral_balance(y: np.ndarray, a: float, b: float) -> dict[str, float]:
    import librosa

    seg = y[int(a * SR):int(b * SR)]
    if len(seg) < SR // 4:
        return {}
    spec = np.abs(librosa.stft(seg, n_fft=2048, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    bands = {"low": (20, 250), "mid": (250, 4000), "high": (4000, 11000)}
    tot = spec.sum() + 1e-9
    return {k: _r(spec[(freqs >= lo) & (freqs < hi)].sum() / tot, 3) for k, (lo, hi) in bands.items()}


def vocal_activity(vocals: Path) -> list[dict[str, float]]:
    import librosa

    v, _ = librosa.load(str(vocals), sr=SR, mono=True)
    rms = librosa.feature.rms(y=v, frame_length=2048, hop_length=HOP)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    t = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=HOP)
    active = db > -35
    segs: list[list[float]] = []
    for i, on in enumerate(active):
        if on:
            if segs and t[i] - segs[-1][1] < 0.3:
                segs[-1][1] = t[i]
            else:
                segs.append([t[i], t[i]])
    return [{"start": _r(a), "end": _r(b)} for a, b in segs if b - a >= 0.2]


# ------------------------------------------------------------------ lyrics
def _whisper(language: str):
    import stable_whisper
    import torch

    root = config.load().models_dir / "whisper"
    root.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.is_available()
    return stable_whisper.load_faster_whisper("large-v3", device="cuda" if gpu else "cpu",
                                              compute_type="float16" if gpu else "int8",
                                              download_root=str(root))


def align_lyrics(audio: Path, sections: list[lyr.Section], language: str) -> dict[str, Any]:
    model = _whisper(language)
    lines = [(si, line) for si, s in enumerate(sections) for line in s.lines]
    text = "\n".join(line for _, line in lines)
    result = model.align(str(audio), text, language=language, original_split=True)
    segs = result.segments
    out_lines = []
    if len(segs) != len(lines):
        _log.warning("segment/line count mismatch; mapping words sequentially", segments=len(segs), lines=len(lines))
        words = [w for s in segs for w in s.words]
        idx = 0
        for si, line in lines:
            n = len(line.split())
            chunk = words[idx: idx + n]
            idx += n
            out_lines.append(_line(si, line, chunk))
    else:
        for (si, line), seg in zip(lines, segs):
            out_lines.append(_line(si, line, seg.words))
    uncertain = [ln for ln in out_lines if ln["confidence"] is not None and ln["confidence"] < 0.45]
    return {"source": "provided+forced_alignment", "model": "faster-whisper large-v3 + stable-ts",
            "lines": out_lines, "uncertain_lines": [u["text"] for u in uncertain]}


def _line(si: int, text: str, words, offset: float = 0.0) -> dict[str, Any]:
    ws = [{"w": w.word.strip(), "start": _r(w.start + offset), "end": _r(w.end + offset),
           "p": _r(getattr(w, "probability", 0) or 0, 3)} for w in words if w.end > w.start]
    probs = [w["p"] for w in ws if w["p"]]
    return {"section_index": si, "text": text, "start": ws[0]["start"] if ws else None,
            "end": ws[-1]["end"] if ws else None, "confidence": _r(np.mean(probs), 3) if probs else None,
            "words": ws}


def verify_uncertain(audio: Path, lyrics_data: dict[str, Any], language: str, threshold: float = 0.45) -> list[dict]:
    """Suno often sings different words than the lyric box. For each run of low-confidence lines,
    transcribe the window between the surrounding confident lines and report what is actually heard."""
    import soundfile as sf

    lines = lyrics_data["lines"]
    weak = [i for i, ln in enumerate(lines) if (ln["confidence"] or 0) < threshold]
    if not weak:
        return []
    runs, cur = [], [weak[0]]
    for i in weak[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    data, sr = sf.read(str(audio), always_2d=True)
    mono = data.mean(axis=1)
    model = _whisper(language)
    out = []
    for run in runs:
        a = next((lines[j]["end"] for j in range(run[0] - 1, -1, -1) if lines[j]["end"] and
                  (lines[j]["confidence"] or 0) >= threshold), 0.0) or 0.0
        b = next((lines[j]["start"] for j in range(run[-1] + 1, len(lines)) if lines[j]["start"] and
                  (lines[j]["confidence"] or 0) >= threshold), len(mono) / sr)
        seg = mono[int(a * sr):int(b * sr)].astype(np.float32)
        if len(seg) < sr // 2:
            continue
        import librosa
        seg16 = librosa.resample(seg, orig_sr=sr, target_sr=16000)
        res = model.transcribe(seg16, language=language, word_timestamps=True, vad=True)
        heard = " ".join(s.text.strip() for s in res.segments).strip()
        expected = [lines[j]["text"] for j in run]
        sim = _similarity(" ".join(expected), heard)
        if not heard or any(h in heard.lower() for h in _HALLUCINATIONS) or sim < 0.3:
            status = "unintelligible (vocal chops / effects; Whisper output discarded)"
        elif sim >= 0.6:
            status = "matches lyrics"
            local = model.align(seg16, "\n".join(expected), language=language, original_split=True)
            if local is not None and len(local.segments) == len(run):
                improved = 0
                for j, lseg in zip(run, local.segments):
                    cand = _line(lines[j]["section_index"], lines[j]["text"], lseg.words, offset=a)
                    if (cand["confidence"] or 0) > (lines[j]["confidence"] or 0):
                        lines[j] = cand
                        improved += 1
                status = f"matches lyrics; locally re-aligned {improved}/{len(run)} lines"
        else:
            status = "differs from lyrics (Suno may have changed words) — check 'heard'"
        out.append({"start": _r(a), "end": _r(b), "expected": expected,
                    "heard": heard if not status.startswith("unintelligible") else "",
                    "similarity": _r(sim, 2), "status": status})
    lyrics_data["uncertain_lines"] = [ln["text"] for ln in lines if (ln["confidence"] or 0) < threshold]
    return out


_HALLUCINATIONS = ("gracias por ver", "subtítulos", "subtitulos", "suscríbete", "thanks for watching",
                   "amara.org", "thank you for watching")


def _similarity(a: str, b: str) -> float:
    import re
    from difflib import SequenceMatcher

    norm = lambda s: re.sub(r"[^\wáéíóúüñ ]+", "", s.lower())  # noqa: E731
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


# Sung-F0 median bands. Measured on "Una petición especial": male lines 108-147 Hz, female 233-584 Hz.
# <85 Hz or >650 Hz were pYIN octave errors / whispers / chop layers -> "unknown" (never trusted).
MALE_MIN_HZ, MALE_MAX_HZ, FEMALE_MIN_HZ, FEMALE_MAX_HZ = 85.0, 185.0, 225.0, 650.0


def voice_profile(vocals: Path, lines: list[dict]) -> None:
    """Annotate each aligned lyric line with its median sung F0 and a voice guess (male/female/unknown).
    Used to stop lip-sync shots where a character mouths someone else's voice (e.g. Minemi on Hugo's lines)."""
    import librosa

    y, sr = librosa.load(str(vocals), sr=16000, mono=True)
    for ln in lines:
        if ln.get("start") is None or ln.get("end") is None:
            ln["voice"], ln["f0_median"] = "unknown", None
            continue
        seg = y[int(ln["start"] * sr):int(ln["end"] * sr)]
        if len(seg) < sr // 4:
            ln["voice"], ln["f0_median"] = "unknown", None
            continue
        f0, voiced, _ = librosa.pyin(seg, fmin=65, fmax=1000, sr=sr, frame_length=1024, hop_length=320)
        vals = f0[voiced & np.isfinite(f0)]
        if len(vals) < 5:
            ln["voice"], ln["f0_median"] = "unknown", None
            continue
        med = float(np.median(vals))
        ln["f0_median"] = _r(med, 1)
        ln["voice"] = ("male" if MALE_MIN_HZ <= med <= MALE_MAX_HZ else
                       "female" if FEMALE_MIN_HZ <= med <= FEMALE_MAX_HZ else "unknown")


def transcribe(audio: Path, language: str) -> dict[str, Any]:
    model = _whisper(language)
    result = model.transcribe(str(audio), language=language, word_timestamps=True, vad=True)
    lines = []
    for seg in result.segments:
        ln = _line(0, seg.text.strip(), seg.words)
        lines.append(ln)
    return {"source": "transcribed (verify!)", "model": "faster-whisper large-v3 + stable-ts", "lines": lines,
            "uncertain_lines": [ln["text"] for ln in lines if (ln["confidence"] or 0) < 0.6]}


# ------------------------------------------------------------------ structure
def _snap(t: float, downbeats: np.ndarray, lo: float, hi: float) -> float:
    cands = downbeats[(downbeats >= lo) & (downbeats <= hi)]
    return float(cands[np.argmin(np.abs(cands - t))]) if len(cands) else t


def sections_from_lyrics(sections: list[lyr.Section], lines: list[dict], downbeats: np.ndarray,
                         duration: float) -> list[dict[str, Any]]:
    spans: list[list[float | None]] = [[None, None] for _ in sections]
    for ln in lines:
        if ln["start"] is None:
            continue
        sp = spans[ln["section_index"]]
        sp[0] = ln["start"] if sp[0] is None else min(sp[0], ln["start"])
        sp[1] = ln["end"] if sp[1] is None else max(sp[1], ln["end"])
    # boundaries: a sung section starts at the downbeat nearest (within -2 bars/+0.3 s) its first word
    starts: list[float | None] = []
    prev_end = 0.0
    for (s, e), sec in zip(spans, sections):
        if s is None:
            starts.append(None)
            continue
        bar = float(np.median(np.diff(downbeats))) if len(downbeats) > 1 else 2.0
        st = _snap(s, downbeats, max(prev_end - 0.2, s - 2 * bar), s + 0.3)
        starts.append(min(st, s))
        prev_end = e
    # instrumental (lyric-less) sections: fill the gap after the previous section's last word
    for i, st in enumerate(starts):
        if st is not None:
            continue
        prev_e = next((spans[j][1] for j in range(i - 1, -1, -1) if spans[j][1] is not None), 0.0)
        nxt = next((starts[j] for j in range(i + 1, len(starts)) if starts[j] is not None), duration)
        starts[i] = _snap(prev_e, downbeats, prev_e, nxt) if i > 0 else 0.0
    out = []
    first = starts[0] if starts else 0.0
    if first and sections and sections[0].kind == "intro":
        starts[0] = first = 0.0  # a tagged [Intro] owns the lead-in
    if first and first > 0.5:
        out.append({"label": "intro", "tag": "(instrumental intro)", "kind": "intro", "cue": "", "start": 0.0,
                    "end": _r(first), "lyrics": []})
    for i, sec in enumerate(sections):
        st = float(starts[i] or 0.0)
        en = float(starts[i + 1]) if i + 1 < len(starts) and starts[i + 1] is not None else duration
        if sec.kind == "end" or en - st < 0.05:
            if out:
                out[-1]["end"] = _r(max(out[-1]["end"], en))
            continue
        out.append({"label": f"{sec.kind}_{sum(1 for o in out if o['kind'] == sec.kind) + 1}", "tag": sec.tag,
                    "kind": sec.kind, "cue": sec.cue, "start": _r(st), "end": _r(en), "lyrics": sec.lines})
    if out:
        out[-1]["end"] = _r(duration)
    return out


def sections_by_novelty(y: np.ndarray, beats: np.ndarray, downbeats: np.ndarray, duration: float) -> list[dict]:
    import librosa
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, hop_length=HOP, n_mfcc=13)
    frames = librosa.time_to_frames(downbeats, sr=SR, hop_length=HOP)
    feat = librosa.util.sync(np.vstack([librosa.util.normalize(chroma), librosa.util.normalize(mfcc)]), frames)
    ssm = np.corrcoef(feat.T)
    k = 4
    kern = np.kron(np.array([[1, -1], [-1, 1]]), np.ones((k, k)))
    nov = np.array([np.sum(ssm[i - k:i + k, i - k:i + k] * kern) if k <= i < len(ssm) - k else 0
                    for i in range(len(ssm))])
    nov = gaussian_filter1d(np.maximum(nov, 0), 1)
    peaks, _ = find_peaks(nov, distance=8, prominence=np.percentile(nov, 75) if nov.any() else None)
    bounds = [0.0] + [float(downbeats[min(p, len(downbeats) - 1)]) for p in peaks] + [duration]
    return [{"label": f"section_{i + 1}", "tag": "", "kind": "section", "cue": "", "start": _r(a), "end": _r(b),
             "lyrics": []} for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])) if b - a > 1.0]


# ------------------------------------------------------------------ main
def analyze(mix: Path, out: Path, lyrics: str | None = None, vocals: str | None = None,
            language: str = "es") -> Path:
    import librosa

    t0 = time.perf_counter()
    mix = Path(mix)
    duration = duration_of(mix)
    y, _ = librosa.load(str(mix), sr=SR, mono=True)
    beats, downbeats = beats_downbeats(mix)
    tempo = tempo_info(beats, downbeats)
    en = energy_features(y)
    vocal_path = Path(vocals) if vocals else None

    lyrics_data: dict[str, Any] | None = None
    lyric_sections: list[lyr.Section] = []
    if lyrics:
        lyric_sections = lyr.load(Path(lyrics))
        if any(s.lines for s in lyric_sections):
            lyrics_data = align_lyrics(vocal_path or mix, lyric_sections, language)
            lyrics_data["verification"] = verify_uncertain(vocal_path or mix, lyrics_data, language)
            if vocal_path:
                voice_profile(vocal_path, lyrics_data["lines"])
    elif vocal_path:
        lyrics_data = transcribe(vocal_path, language)

    tagged = lyric_sections and any(s.kind not in ("lyrics", "other") for s in lyric_sections)
    if tagged and lyrics_data:
        sections = sections_from_lyrics(lyric_sections, lyrics_data["lines"], downbeats, duration)
        structure_source = "lyric tags + forced alignment, snapped to downbeats"
    else:
        sections = sections_by_novelty(y, beats, downbeats, duration)
        structure_source = "novelty segmentation (no tagged lyrics) — labels are generic"

    times, norm = en["times"], en["norm"]
    for s in sections:
        m = (times >= s["start"]) & (times < s["end"])
        s["energy"] = _r(norm[m].mean(), 3) if m.any() else None
        s["duration"] = _r(s["end"] - s["start"])
        s["bars"] = int(((downbeats >= s["start"]) & (downbeats < s["end"])).sum())
        s["spectral_balance"] = spectral_balance(y, s["start"], s["end"])
    # intensity changes bar to bar
    bar_e = []
    for a, b in zip(downbeats[:-1], downbeats[1:]):
        m = (times >= a) & (times < b)
        bar_e.append((float(a), float(norm[m].mean()) if m.any() else 0.0))
    changes = []
    for (t1, e1), (t2, e2) in zip(bar_e[:-1], bar_e[1:]):
        if abs(e2 - e1) >= 0.25:
            changes.append({"t": _r(t2), "delta": _r(e2 - e1), "type": "lift" if e2 > e1 else "drop"})
    late = [s for s in sections if s["start"] >= duration * 0.4 and s["energy"] is not None]
    # A build-up is high-energy preparation; the payoff (climax) is a chorus/drop after it.
    payoff = [s for s in late if s["kind"] in ("chorus", "drop", "post_chorus", "section")]
    climax = max(payoff or late or sections, key=lambda s: s["energy"] or 0) if sections else None

    result = {
        "schema": "studio.music_analysis/v1",
        "file": str(mix),
        "duration": _r(duration),
        "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tempo": {k: v for k, v in tempo.items() if k != "tempo_curve"},
        "tempo_curve": tempo["tempo_curve"],
        "beats": [_r(b) for b in beats],
        "downbeats": [_r(b) for b in downbeats],
        "structure_source": structure_source,
        "sections": sections,
        "climax": {"label": climax["label"], "start": climax["start"], "end": climax["end"]} if climax else None,
        "intensity_changes": changes,
        "energy_curve": en["curve"],
        "accents": en["accents"],
        "silences": en["silences"],
        "vocal_activity": vocal_activity(vocal_path) if vocal_path else None,
        "lyrics": lyrics_data,
        "instruments": "not analyzed: no reliable local instrument classifier installed; see spectral_balance",
        "tools": {"beats": "beat_this final0", "lyrics": "faster-whisper large-v3 + stable-ts",
                  "features": "librosa"},
        "seconds": _r(time.perf_counter() - t0, 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    _log.info("analysis written", out=str(out), sections=len(sections), seconds=result["seconds"])
    return out
