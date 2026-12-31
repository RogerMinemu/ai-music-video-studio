"""Structured logging: JSON lines to logs/studio.jsonl, concise human output to stderr."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "data", None)
        if extra:
            payload["data"] = extra
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class HumanFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        extra = getattr(record, "data", None)
        if extra:
            kv = " ".join(f"{k}={v}" for k, v in extra.items())
            msg = f"{msg} [{kv}]"
        return f"{record.levelname[0]} {record.name}: {msg}"


def setup(log_dir: Path, verbose: bool = False) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("studio")
    root.setLevel(logging.DEBUG)
    fh = logging.FileHandler(log_dir / "studio.jsonl", encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    fh.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(HumanFormatter())
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.addHandler(fh)
    root.addHandler(sh)
    _CONFIGURED = True


def get(name: str) -> logging.LoggerAdapter:
    return _DataAdapter(logging.getLogger(f"studio.{name}"), {})


class _DataAdapter(logging.LoggerAdapter):
    """logger.info("msg", k=v) -> structured `data` field."""

    def process(self, msg, kwargs):
        reserved = {"exc_info", "stack_info", "stacklevel", "extra"}
        data = {k: kwargs.pop(k) for k in list(kwargs) if k not in reserved}
        if data:
            kwargs.setdefault("extra", {})["data"] = data
        return msg, kwargs
