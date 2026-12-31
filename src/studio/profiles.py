"""DRAFT / PRODUCTION / CINEMATIC inference profiles (configs/profiles.yaml)."""

from __future__ import annotations

from typing import Any

from . import config
from .errors import InputError

PROFILES = ("draft", "production", "cinematic")


def resolve(task: str, profile: str) -> dict[str, Any]:
    profile = profile.lower()
    if profile not in PROFILES:
        raise InputError(f"profile must be one of {PROFILES}, got '{profile}'")
    table = config.profiles().get(task)
    if table is None:
        raise InputError(f"no profiles for task '{task}'. Known: {sorted(config.profiles())}")
    return dict(table.get(profile, {}))
