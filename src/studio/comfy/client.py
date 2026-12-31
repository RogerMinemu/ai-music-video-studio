"""Thin, dependency-light ComfyUI HTTP + WebSocket client.

ComfyUI's own queue lives in memory and dies with the process; durability is the
job store's responsibility (studio.jobs). This client submits ONE graph and waits.
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests
import websocket  # websocket-client

from .. import log
from ..errors import (BackendCrashed, BackendUnavailable, ExecutionError, Interrupted, OutOfMemory, WorkflowError,
                      is_oom)

_log = log.get("comfy")

ProgressFn = Callable[[dict[str, Any]], None]


@dataclass
class RunResult:
    prompt_id: str
    outputs: dict[str, Any]
    files: list[Path] = field(default_factory=list)
    seconds: float = 0.0                 # wall time submit -> done (includes queue wait)
    exec_seconds: float | None = None    # ComfyUI execution_start -> execution_success (queue-independent)
    cached_nodes: list[str] = field(default_factory=list)


class ComfyClient:
    def __init__(self, base_url: str, comfy_root: Path, timeout_s: int = 7200):
        self.base = base_url.rstrip("/")
        self.root = comfy_root
        self.timeout_s = timeout_s
        self.client_id = uuid.uuid4().hex

    # ---------------------------------------------------------------- basics
    def _get(self, path: str, **kw) -> Any:
        try:
            r = requests.get(self.base + path, timeout=kw.pop("timeout", 30), **kw)
        except requests.RequestException as exc:
            raise BackendUnavailable(f"ComfyUI not reachable at {self.base}: {exc}") from exc
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, payload: dict | None = None, timeout: int = 30) -> requests.Response:
        try:
            return requests.post(self.base + path, json=payload or {}, timeout=timeout)
        except requests.RequestException as exc:
            raise BackendUnavailable(f"ComfyUI not reachable at {self.base}: {exc}") from exc

    def alive(self) -> bool:
        try:
            self._get("/system_stats", timeout=3)
            return True
        except Exception:
            return False

    def system_stats(self) -> dict[str, Any]:
        return self._get("/system_stats")

    def object_info(self, node_class: str | None = None) -> dict[str, Any]:
        return self._get(f"/object_info/{node_class}" if node_class else "/object_info", timeout=120)

    def free(self, unload_models: bool = True) -> None:
        self._post("/free", {"unload_models": unload_models, "free_memory": True})

    def interrupt(self) -> None:
        self._post("/interrupt")

    def queue_remaining(self) -> int:
        q = self._get("/queue")
        return len(q.get("queue_running", [])) + len(q.get("queue_pending", []))

    # ---------------------------------------------------------------- inputs
    def stage_input(self, src: Path, subfolder: str = "studio") -> str:
        """Copy a local file into ComfyUI/input/<subfolder>/ and return the name LoadX nodes expect.

        Same machine, so a file copy beats multipart upload (videos can be GBs).
        The name is content-addressed so re-staging the same file is free.
        """
        src = Path(src)
        if not src.is_file():
            raise FileNotFoundError(src)
        import hashlib

        h = hashlib.sha1()
        with src.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        name = f"{src.stem[:40]}_{h.hexdigest()[:12]}{src.suffix.lower()}"
        dst_dir = self.root / "input" / subfolder
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / name
        if not dst.exists():
            shutil.copy2(src, dst)
        return f"{subfolder}/{name}"

    # ---------------------------------------------------------------- execution
    def submit(self, graph: dict[str, Any]) -> str:
        r = self._post("/prompt", {"prompt": graph, "client_id": self.client_id}, timeout=60)
        if r.status_code != 200:
            try:
                body = r.json()
            except ValueError:
                body = {"error": r.text}
            raise WorkflowError(f"ComfyUI rejected graph: {json.dumps(body)[:4000]}")
        return r.json()["prompt_id"]

    def run(self, graph: dict[str, Any], on_progress: ProgressFn | None = None) -> RunResult:
        t0 = time.perf_counter()
        ws = self._connect_ws()
        prompt_id = self.submit(graph)
        _log.info("queued", prompt_id=prompt_id, nodes=len(graph))
        cached: list[str] = []
        try:
            if ws is not None:
                cached = self._wait_ws(ws, prompt_id, on_progress)
            else:
                self._wait_poll(prompt_id)
            hist = self._history(prompt_id)
        except BackendUnavailable as exc:  # it was alive at submit time -> it died executing our graph
            raise BackendCrashed(f"ComfyUI crashed while executing prompt {prompt_id}; see logs/comfyui.log "
                                 f"('Fatal Python error' / 'Windows fatal exception'): {exc}") from exc
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
        self._raise_on_error(hist)
        outputs = hist.get("outputs", {})
        return RunResult(
            prompt_id=prompt_id,
            outputs=outputs,
            files=self._collect_files(outputs),
            seconds=time.perf_counter() - t0,
            exec_seconds=self._exec_seconds(hist),
            cached_nodes=cached,
        )

    @staticmethod
    def _exec_seconds(hist: dict[str, Any]) -> float | None:
        ts = {kind: data.get("timestamp") for kind, data in hist.get("status", {}).get("messages", [])
              if isinstance(data, dict)}
        start, end = ts.get("execution_start"), ts.get("execution_success")
        return round((end - start) / 1000.0, 2) if start and end else None

    def _connect_ws(self):
        url = self.base.replace("http", "ws", 1) + f"/ws?clientId={self.client_id}"
        try:
            ws = websocket.create_connection(url, timeout=10)
            ws.settimeout(30)
            return ws
        except Exception as exc:  # fall back to polling
            _log.warning("websocket unavailable, polling instead", error=str(exc))
            return None

    def _wait_ws(self, ws, prompt_id: str, on_progress: ProgressFn | None) -> list[str]:
        deadline = time.monotonic() + self.timeout_s
        cached: list[str] = []
        while time.monotonic() < deadline:
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                if self._history(prompt_id).get("status", {}).get("completed"):
                    return cached
                continue
            except (websocket.WebSocketConnectionClosedException, OSError):
                _log.warning("websocket dropped, polling", prompt_id=prompt_id)
                self._wait_poll(prompt_id, deadline)
                return cached
            if isinstance(raw, bytes):  # binary preview frames
                continue
            msg = json.loads(raw)
            mtype, data = msg.get("type"), msg.get("data", {})
            if data.get("prompt_id") not in (None, prompt_id):
                continue
            if mtype == "progress" and on_progress:
                on_progress(data)
            elif mtype == "execution_cached":
                cached = list(data.get("nodes", []))
            elif mtype == "execution_error":
                self._raise_exec_error(data)
            elif mtype == "execution_interrupted":
                raise Interrupted(f"execution interrupted by operator (prompt {prompt_id})")
            elif mtype == "execution_success":
                return cached
            elif mtype == "executing" and data.get("node") is None:
                return cached
        self.interrupt()
        raise ExecutionError(f"timeout after {self.timeout_s}s (prompt {prompt_id})")

    def _wait_poll(self, prompt_id: str, deadline: float | None = None) -> None:
        deadline = deadline or (time.monotonic() + self.timeout_s)
        while time.monotonic() < deadline:
            status = self._history(prompt_id).get("status", {})
            if status.get("completed") or status.get("status_str") == "error":
                return
            time.sleep(2)
        self.interrupt()
        raise ExecutionError(f"timeout after {self.timeout_s}s (prompt {prompt_id})")

    def _history(self, prompt_id: str) -> dict[str, Any]:
        return self._get(f"/history/{prompt_id}").get(prompt_id, {})

    def _raise_on_error(self, hist: dict[str, Any]) -> None:
        status = hist.get("status", {})
        if status.get("status_str") != "error":
            return
        for kind, data in status.get("messages", []):
            if kind == "execution_error":
                self._raise_exec_error(data)
        raise ExecutionError(f"execution failed: {json.dumps(status)[:2000]}")

    @staticmethod
    def _raise_exec_error(data: dict[str, Any]) -> None:
        text = f"{data.get('exception_type')}: {data.get('exception_message')}"
        where = f"node {data.get('node_id')} ({data.get('node_type')})"
        if is_oom(text) or is_oom("".join(data.get("traceback", []) or [])):
            raise OutOfMemory(f"OOM in {where}: {text}")
        raise ExecutionError(f"{where} failed: {text}")

    def _collect_files(self, outputs: dict[str, Any]) -> list[Path]:
        files: list[Path] = []
        for node_out in outputs.values():
            for key in ("images", "gifs", "videos", "video", "audio", "files"):
                for item in node_out.get(key, []) or []:
                    if not isinstance(item, dict) or "filename" not in item:
                        continue
                    base = self.root / ("temp" if item.get("type") == "temp" else "output")
                    files.append(base / item.get("subfolder", "") / item["filename"])
        return files
