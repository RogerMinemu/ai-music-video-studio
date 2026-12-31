"""Externalized configuration: configs/studio.yaml, configs/models.yaml, configs/profiles.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from .env import studio_root
from .errors import ConfigError


class ComfyConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8188
    root: str = "backends/ComfyUI"
    python: str = "backends/ComfyUI/.venv/Scripts/python.exe"
    extra_args: list[str] = Field(default_factory=list)
    startup_timeout_s: int = 240
    job_timeout_s: int = 7200

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class JobsConfig(BaseModel):
    max_attempts: int = 3
    oom_max_attempts: int = 2


class PathsConfig(BaseModel):
    models: str = "models"
    projects: str = "projects"
    logs: str = "logs"
    benchmarks: str = "benchmarks"
    workflows: str = "workflows/comfy"
    templates: str = "templates"


class VideoConfig(BaseModel):
    """MiniMax H3 is the default engine but stays locked until the operator accepts its territorial license (D20):
    set allow_restricted_models: true in configs/studio.yaml, or per project in project.json. A scene can pick wan/ltx."""
    default_engine: Literal["wan", "ltx", "h3"] = "h3"
    allow_restricted_models: bool = False


class StudioConfig(BaseModel):
    root: Path
    paths: PathsConfig = Field(default_factory=PathsConfig)
    comfy: ComfyConfig = Field(default_factory=ComfyConfig)
    jobs: JobsConfig = Field(default_factory=JobsConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"

    def path(self, rel: str | Path) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (self.root / p)

    @property
    def models_dir(self) -> Path:
        return self.path(self.paths.models)

    @property
    def projects_dir(self) -> Path:
        return self.path(self.paths.projects)

    @property
    def logs_dir(self) -> Path:
        return self.path(self.paths.logs)

    @property
    def workflows_dir(self) -> Path:
        return self.path(self.paths.workflows)

    @property
    def comfy_root(self) -> Path:
        return self.path(self.comfy.root)

    @property
    def comfy_python(self) -> Path:
        return self.path(self.comfy.python)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"missing config file: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc


@lru_cache(maxsize=1)
def load() -> StudioConfig:
    root = studio_root()
    data = _read_yaml(root / "configs" / "studio.yaml")
    return StudioConfig(root=root, **data)


@lru_cache(maxsize=1)
def models_registry() -> dict[str, Any]:
    return _read_yaml(load().root / "configs" / "models.yaml")


@lru_cache(maxsize=1)
def profiles() -> dict[str, Any]:
    return _read_yaml(load().root / "configs" / "profiles.yaml")
