"""Vocal / instrumental separation with python-audio-separator (BS-RoFormer, SDR 12.97 vocals).

The original mix is never modified; stems are analysis / lip-sync inputs only.
Model file is a .ckpt from the audio-separator model zoo (loaded by the library with
weights_only where supported). Stored under models/audio_separator (NOT the system temp dir).
"""

from __future__ import annotations

from pathlib import Path

from .. import config, log

_log = log.get("audio.separate")
DEFAULT_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def separate(audio: Path, out_dir: Path, model: str | None = None) -> dict[str, Path]:
    from audio_separator.separator import Separator

    cfg = config.load()
    model = model or DEFAULT_MODEL
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals, inst = out_dir / "vocals.wav", out_dir / "instrumental.wav"
    if vocals.exists() and inst.exists():
        _log.info("stems cached", dir=str(out_dir))
        return {"vocals": vocals, "instrumental": inst}
    sep = Separator(model_file_dir=str(cfg.models_dir / "audio_separator"), output_dir=str(out_dir),
                    output_format="WAV", sample_rate=48000)
    sep.load_model(model_filename=model)
    files = sep.separate(str(audio), {"Vocals": "vocals", "Instrumental": "instrumental"})
    produced = {Path(f).stem.lower(): out_dir / Path(f).name for f in files}
    _log.info("separated", model=model, files=list(produced))
    return {"vocals": produced.get("vocals", vocals), "instrumental": produced.get("instrumental", inst)}
