"""Model registry: configs/models.yaml is the single source of truth for every weight file.

Each entry:
  id:
    role: video.i2v | video.animate | lipsync | image.edit | upscale | ...
    repo: HF repo id            file: path inside the repo
    dest: ComfyUI model folder (diffusion_models, text_encoders, vae, loras, ...) or 'tool/<name>'
    size_gb: float              license: spdx-ish       group: core | optional | gated
    sha256: optional expected hash (pinned once verified)

Install = hf_hub_download into models/.staging (same drive) + atomic rename into models/<dest>/.
Provenance (repo, revision, sha256, size, date) is appended to models/installed.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import config, log
from ..errors import ConfigError, InputError, MissingModel

_log = log.get("models")
SAFE_SUFFIXES = {".safetensors", ".json", ".yaml", ".txt", ".model", ".onnx"}


@dataclass
class ModelSpec:
    id: str
    role: str
    repo: str
    file: str
    dest: str
    size_gb: float
    license: str
    group: str
    allow_unsafe: bool = False
    sha256: str | None = None
    note: str = ""
    url: str = ""        # direct download (e.g. a GitHub release) instead of an HF repo; sha256 REQUIRED
    convert: str = ""    # "safetensors": source .pth loaded with weights_only=True, saved as safetensors

    @property
    def filename(self) -> str:
        return Path(self.file).name

    def local_path(self, models_dir: Path) -> Path:
        return models_dir / self.dest / self.filename


def specs() -> dict[str, ModelSpec]:
    raw = config.models_registry().get("models", {})
    out: dict[str, ModelSpec] = {}
    for mid, d in raw.items():
        try:
            out[mid] = ModelSpec(id=mid, **d)
        except TypeError as exc:
            raise ConfigError(f"models.yaml entry '{mid}': {exc}") from exc
    return out


def get(mid: str) -> ModelSpec:
    all_specs = specs()
    if mid not in all_specs:
        raise InputError(f"unknown model id '{mid}'")
    return all_specs[mid]


def status(spec: ModelSpec, models_dir: Path) -> dict[str, Any]:
    p = spec.local_path(models_dir)
    exists = p.exists()
    size = p.stat().st_size if exists else 0
    expected = spec.size_gb * 1e9
    # size_gb is rounded to 2 decimals in models.yaml: allow 2 % or 6 MB, whichever is larger
    size_ok = exists and (expected == 0 or abs(size - expected) < max(0.02 * expected, 6e6))
    return {
        "id": spec.id,
        "role": spec.role,
        "group": spec.group,
        "installed": exists,
        "size_ok": size_ok,
        "size_gb": round(size / 1e9, 2) if exists else spec.size_gb,
        "path": str(p),
        "license": spec.license,
    }


def require(model_ids: list[str], models_dir: Path) -> None:
    missing = [m for m in model_ids if not get(m).local_path(models_dir).exists()]
    if missing:
        raise MissingModel(f"missing models {missing}. Run: studio models install {' '.join(missing)}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install(spec: ModelSpec, models_dir: Path, verify_hash: bool = False, token: str | None = None) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    suffix = Path(spec.file).suffix.lower()
    if suffix not in SAFE_SUFFIXES and not spec.allow_unsafe:
        raise InputError(
            f"{spec.id}: refusing non-safetensors file '{spec.file}'. "
            "Set allow_unsafe: true in models.yaml only after reviewing the source."
        )
    final = spec.local_path(models_dir)
    if final.exists() and status(spec, models_dir)["size_ok"]:
        _log.info("already installed", id=spec.id)
        return final

    free_gb = shutil.disk_usage(models_dir).free / 1e9
    if free_gb < spec.size_gb + 10:
        raise InputError(f"{spec.id}: needs {spec.size_gb} GB, only {free_gb:.0f} GB free (10 GB safety margin)")

    staging = models_dir / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    if spec.url:
        return _install_url(spec, models_dir, staging, final)
    _log.info("downloading", id=spec.id, repo=spec.repo, file=spec.file, size_gb=spec.size_gb)
    t0 = time.perf_counter()
    info = HfApi(token=token).model_info(spec.repo, files_metadata=False)
    tmp = Path(
        hf_hub_download(
            repo_id=spec.repo,
            filename=spec.file,
            revision=info.sha,
            local_dir=staging / spec.id,
            token=token,
        )
    )
    digest = _sha256(tmp) if (verify_hash or spec.sha256) else None
    if spec.sha256 and digest != spec.sha256:
        tmp.unlink(missing_ok=True)
        raise InputError(f"{spec.id}: sha256 mismatch (expected {spec.sha256}, got {digest})")
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, final)
    shutil.rmtree(staging / spec.id, ignore_errors=True)
    secs = time.perf_counter() - t0
    _record(models_dir, spec, info.sha, digest, final)
    _log.info("installed", id=spec.id, seconds=round(secs), path=str(final))
    return final


def _install_url(spec: ModelSpec, models_dir: Path, staging: Path, final: Path) -> Path:
    """Direct-URL install (non-HF sources). The source hash is pinned in models.yaml; a pickled .pth is only
    accepted with convert: safetensors, and is read with torch.load(weights_only=True) (no code execution)."""
    import urllib.request

    if not spec.sha256:
        raise InputError(f"{spec.id}: url installs need a pinned sha256 in models.yaml")
    src_suffix = Path(spec.url.split("?")[0]).suffix.lower()
    if src_suffix not in SAFE_SUFFIXES and spec.convert != "safetensors" and not spec.allow_unsafe:
        raise InputError(f"{spec.id}: '{src_suffix}' source needs convert: safetensors")
    tmp = staging / spec.id / Path(spec.url.split("?")[0]).name
    tmp.parent.mkdir(parents=True, exist_ok=True)
    _log.info("downloading", id=spec.id, url=spec.url, size_gb=spec.size_gb)
    t0 = time.perf_counter()
    urllib.request.urlretrieve(spec.url, tmp)  # noqa: S310 - URL comes from the reviewed registry
    digest = _sha256(tmp)
    if digest != spec.sha256:
        shutil.rmtree(staging / spec.id, ignore_errors=True)
        raise InputError(f"{spec.id}: sha256 mismatch (expected {spec.sha256}, got {digest})")
    final.parent.mkdir(parents=True, exist_ok=True)
    if spec.convert == "safetensors" and src_suffix != ".safetensors":
        import torch
        from safetensors.torch import save_file

        sd = torch.load(tmp, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and ("params_ema" in sd or "params" in sd):  # BasicSR checkpoints
            sd = sd.get("params_ema", sd.get("params"))
        save_file({k: v.contiguous() for k, v in sd.items()}, str(staging / spec.id / final.name))
        os.replace(staging / spec.id / final.name, final)
    else:
        os.replace(tmp, final)
    shutil.rmtree(staging / spec.id, ignore_errors=True)
    _record(models_dir, spec, None, digest, final)
    _log.info("installed", id=spec.id, seconds=round(time.perf_counter() - t0), path=str(final))
    return final


def _record(models_dir: Path, spec: ModelSpec, revision: str | None, digest: str | None, path: Path) -> None:
    manifest = models_dir / "installed.json"
    data: dict[str, Any] = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    data[spec.id] = {
        "repo": spec.repo or spec.url,
        "file": spec.file,
        **({"converted": spec.convert, "source_sha256": digest} if spec.convert else {}),
        "revision": revision,
        "sha256": digest,
        "bytes": path.stat().st_size,
        "path": str(path.relative_to(models_dir)),
        "license": spec.license,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
