"""`studio doctor`: verify the whole environment and point at the fix for each failure."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import StudioConfig


def _check(name: str, ok: bool, detail: str, fix: str = "") -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail + (f"  -> fix: {fix}" if (fix and not ok) else "")}


def run_checks(cfg: StudioConfig) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # GPU / driver
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,compute_cap",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        checks.append(_check("gpu", bool(out), out or "nvidia-smi returned nothing", "install/update NVIDIA driver"))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("gpu", False, str(exc), "install NVIDIA driver"))

    # disks
    for label, path, need in (("disk.studio", cfg.root, 40), ("disk.system", Path(os.environ.get("SystemDrive", "C:") + "\\"), 2)):
        free = shutil.disk_usage(path).free / 1e9
        checks.append(_check(label, free >= need, f"{free:.0f} GB free on {path}", f"free space (need >= {need} GB)"))

    # cache redirection (weights and caches stay on the studio drive)
    hf = os.environ.get("HF_HOME", "")
    checks.append(_check("caches", str(cfg.root.drive).lower() in hf.lower(), f"HF_HOME={hf}",
                         "run via `studio` (bootstraps env) or source scripts/env.sh"))

    # tools
    for tool in ("ffmpeg", "ffprobe"):
        p = shutil.which(tool)
        checks.append(_check(tool, bool(p), p or "not found", "winget install Gyan.FFmpeg (or scoop install ffmpeg)"))

    # ComfyUI install
    py = cfg.comfy_python
    if py.exists():
        code = ("import torch,sys;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(),"
                "torch.cuda.get_device_capability() if torch.cuda.is_available() else '')\n"
                "import importlib.util as u;print('sage' , bool(u.find_spec('sageattention')),"
                "'kitchen', bool(u.find_spec('comfy_kitchen')))")
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=120)
        ok = r.returncode == 0 and "True" in r.stdout.splitlines()[0] if r.stdout else False
        checks.append(_check("comfy.torch", ok, r.stdout.strip().replace("\n", " | ") or r.stderr[-300:],
                             "bash scripts/install_comfy.sh"))
    else:
        checks.append(_check("comfy.venv", False, f"{py} missing", "bash scripts/install_comfy.sh"))

    # ComfyUI server
    from .comfy.server import client, running_pid

    c = client(cfg)
    alive = c.alive()
    detail = f"{cfg.comfy.url} pid={running_pid(cfg)}"
    if alive:
        st = c.system_stats()
        dev = (st.get("devices") or [{}])[0]
        detail += f" comfyui={st.get('system', {}).get('comfyui_version')} vram_free={dev.get('vram_free', 0) / 2**30:.1f}GB"
    checks.append(_check("comfy.server", alive, detail, "studio comfy start  (not fatal: started on demand)"))

    # models
    from .models import registry

    rows = [registry.status(s, cfg.models_dir) for s in registry.specs().values()]
    core = [r for r in rows if r["group"] == "core"]
    bad = [r["id"] for r in core if not (r["installed"] and r["size_ok"])]
    checks.append(_check("models.core", not bad, f"{len(core) - len(bad)}/{len(core)} installed" +
                         (f", missing/corrupt: {bad}" if bad else ""), "studio models install --group core"))
    ltx = [r for r in rows if r["group"] == "ltx"]
    checks.append({"name": "models.ltx", "ok": True,
                   "detail": f"{sum(r['installed'] for r in ltx)}/{len(ltx)} installed (optional family)"})

    # flows import
    try:
        from .flows.base import REGISTRY, get

        get("wan22_i2v")
        checks.append(_check("flows", True, ", ".join(sorted(REGISTRY))))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("flows", False, str(exc)))

    critical = {"gpu", "disk.studio", "ffmpeg", "comfy.torch", "comfy.venv", "models.core", "flows"}
    ok = all(c["ok"] for c in checks if c["name"] in critical)
    return {"ok": ok, "checks": checks}
