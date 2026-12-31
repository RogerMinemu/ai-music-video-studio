"""Start/stop the ComfyUI backend as a background process (headless)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .. import log
from ..config import StudioConfig
from ..errors import BackendUnavailable, ConfigError
from .client import ComfyClient

_log = log.get("comfy.server")


def _pid_file(cfg: StudioConfig) -> Path:
    return cfg.logs_dir / "comfyui.pid"


def client(cfg: StudioConfig) -> ComfyClient:
    return ComfyClient(cfg.comfy.url, cfg.comfy_root, cfg.comfy.job_timeout_s)


def running_pid(cfg: StudioConfig) -> int | None:
    pf = _pid_file(cfg)
    if not pf.exists():
        return None
    try:
        pid = int(pf.read_text().strip())
    except ValueError:
        return None
    return pid if psutil.pid_exists(pid) else None


def start(cfg: StudioConfig, extra_args: list[str] | None = None, wait: bool = True) -> int:
    c = client(cfg)
    if c.alive():
        pid = running_pid(cfg) or -1
        _log.info("ComfyUI already running", url=cfg.comfy.url, pid=pid)
        return pid
    py = cfg.comfy_python
    if not py.exists():
        raise ConfigError(f"ComfyUI python not found: {py}. Run scripts/install_comfy.sh")
    args = [
        str(py), "main.py",
        "--listen", cfg.comfy.host,
        "--port", str(cfg.comfy.port),
        "--disable-auto-launch",
        *cfg.comfy.extra_args,
        *(extra_args or []),
    ]
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.logs_dir / "comfyui.log"
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS  # survive the CLI
    with log_path.open("ab") as fh:
        proc = subprocess.Popen(
            args, cwd=cfg.comfy_root, stdout=fh, stderr=subprocess.STDOUT, env=env, creationflags=flags
        )
    _pid_file(cfg).write_text(str(proc.pid))
    _log.info("ComfyUI starting", pid=proc.pid, args=" ".join(args[2:]), log=str(log_path))
    if wait:
        deadline = time.monotonic() + cfg.comfy.startup_timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise BackendUnavailable(f"ComfyUI exited with code {proc.returncode}; see {log_path}")
            if c.alive():
                _log.info("ComfyUI ready", url=cfg.comfy.url)
                return proc.pid
            time.sleep(2)
        raise BackendUnavailable(f"ComfyUI not ready after {cfg.comfy.startup_timeout_s}s; see {log_path}")
    return proc.pid


def stop(cfg: StudioConfig) -> bool:
    pid = running_pid(cfg)
    if pid is None:
        return False
    try:
        proc = psutil.Process(pid)
        for child in proc.children(recursive=True):
            child.terminate()
        proc.terminate()
        proc.wait(timeout=30)
    except psutil.NoSuchProcess:
        pass
    except psutil.TimeoutExpired:
        proc.kill()
    _pid_file(cfg).unlink(missing_ok=True)
    _log.info("ComfyUI stopped", pid=pid)
    return True


def ensure(cfg: StudioConfig) -> ComfyClient:
    c = client(cfg)
    if not c.alive():
        start(cfg)
    return c
