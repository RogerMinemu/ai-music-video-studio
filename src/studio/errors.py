"""Typed errors. The job runner decides retry policy from the error type."""

from __future__ import annotations

import re

_OOM_PATTERNS = re.compile(
    r"(out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|"
    r"Allocation on device|cudaErrorMemoryAllocation|not enough memory)",
    re.IGNORECASE,
)


class StudioError(Exception):
    """Base error. `retryable` tells the runner whether a retry can help; `max_retries` caps it."""

    retryable = False
    max_retries = 99


class InputError(StudioError):
    """Bad user/agent input. Never retried."""


class ConfigError(StudioError):
    """Broken or missing configuration. Never retried."""


class BackendUnavailable(StudioError):
    """ComfyUI (or another backend) is not reachable."""

    retryable = True


class WorkflowError(StudioError):
    """ComfyUI rejected the graph (validation) — retrying the same graph is pointless."""


class ExecutionError(StudioError):
    """A node failed while executing."""

    retryable = True


class Interrupted(StudioError):
    """Execution interrupted by an operator (POST /interrupt). Never retried."""


class BackendCrashed(ExecutionError):
    """ComfyUI died while executing this graph (native abort / segfault). Usually deterministic
    (e.g. a CUDA kernel without an image for this GPU), so retry only once."""

    max_retries = 1


class OutOfMemory(ExecutionError):
    """CUDA / host OOM. Runner frees VRAM and retries with a lighter fallback."""


class MissingModel(StudioError):
    """A required model file is not installed."""


def is_oom(text: str | None) -> bool:
    return bool(text) and bool(_OOM_PATTERNS.search(text))
