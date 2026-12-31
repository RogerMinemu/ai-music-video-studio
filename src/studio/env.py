"""Process bootstrap: resolve STUDIO_ROOT and keep every cache off the system drive.

Must run before importing torch / huggingface_hub / librosa, because those libraries
read their cache locations at import time.
"""

from __future__ import annotations

import os
from pathlib import Path

_CACHE_VARS = {
    "UV_CACHE_DIR": "uv",
    "PIP_CACHE_DIR": "pip",
    "HF_HOME": "huggingface",
    "TORCH_HOME": "torch",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "CUDA_CACHE_PATH": "nv",
    "NUMBA_CACHE_DIR": "numba",
    "MPLCONFIGDIR": "matplotlib",
}


def studio_root() -> Path:
    env = os.environ.get("STUDIO_ROOT")
    if env:
        return Path(env).resolve()
    # src/studio/env.py -> repository root
    return Path(__file__).resolve().parents[2]


def bootstrap_env() -> Path:
    root = studio_root()
    cache = root / ".cache"
    os.environ.setdefault("STUDIO_ROOT", str(root))
    os.environ.setdefault("STUDIO_CACHE", str(cache))
    for var, sub in _CACHE_VARS.items():
        path = cache / sub
        os.environ.setdefault(var, str(path))
        path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    _register_cuda12_dlls()
    return root


def _register_cuda12_dlls() -> None:
    """Expose pip-installed CUDA 12 cuBLAS/cuDNN DLLs (nvidia-*-cu12 wheels) to CTranslate2 on Windows."""
    import sys

    if sys.platform != "win32":
        return
    import site

    for base in site.getsitepackages():
        nvidia = Path(base) / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in nvidia.glob("*/bin"):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            try:
                os.add_dll_directory(str(bin_dir))
            except (OSError, AttributeError):
                pass
