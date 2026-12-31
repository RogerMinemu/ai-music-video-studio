"""Job execution with bounded retries, OOM recovery and result caching.

Handlers are plain functions `handler(params: dict, ctx: RunContext) -> HandlerResult`.
They never decide retry policy; they raise typed errors (studio.errors) and the runner decides.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import log
from ..errors import OutOfMemory, StudioError
from .store import Job, JobStore

_log = log.get("jobs")


@dataclass
class RunContext:
    attempt: int = 1
    oom_level: int = 0           # how many OOM fallbacks to apply (cumulative)
    job_key: str = ""


@dataclass
class HandlerResult:
    outputs: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[dict[str, Any], RunContext], HandlerResult]
_HANDLERS: dict[str, Handler] = {}
_ON_OOM: list[Callable[[], None]] = []


def handler(kind: str) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        _HANDLERS[kind] = fn
        return fn

    return deco


def on_oom(fn: Callable[[], None]) -> None:
    """Register a VRAM-release hook (e.g. ComfyUI /free) called before an OOM retry."""
    _ON_OOM.append(fn)


def run_job(store: JobStore, job: Job, max_attempts: int = 3, oom_max_attempts: int = 2) -> Job:
    if job.status == "done":
        return job
    hit = store.cached(job.cache_key)
    if hit is not None and hit.key != job.key:
        store.done(job.key, hit.outputs, {**hit.meta, "cache_hit_from": hit.key})
        _log.info("cache hit", key=job.key, source=hit.key)
        return store.get(job.key)  # type: ignore[return-value]

    fn = _HANDLERS.get(job.kind)
    if fn is None:
        store.fail(job.key, f"no handler for kind '{job.kind}'", final=True)
        return store.get(job.key)  # type: ignore[return-value]

    ctx = RunContext(job_key=job.key)
    generic_failures = 0
    while True:
        claimed = store.claim(job.key)
        ctx.attempt = claimed.attempts
        t0 = time.perf_counter()
        try:
            _log.info("job start", key=job.key, kind=job.kind, attempt=ctx.attempt, oom_level=ctx.oom_level)
            res = fn(claimed.params, ctx)
            meta = {**res.meta, "seconds": round(time.perf_counter() - t0, 2), "attempt": ctx.attempt,
                    "oom_level": ctx.oom_level}
            store.done(job.key, res.outputs, meta)
            _log.info("job done", key=job.key, seconds=meta["seconds"], outputs=len(res.outputs))
            return store.get(job.key)  # type: ignore[return-value]
        except OutOfMemory as exc:
            ctx.oom_level += 1
            final = ctx.oom_level > oom_max_attempts
            _log.warning("OOM", key=job.key, oom_level=ctx.oom_level, final=final, error=str(exc)[:300])
            store.fail(job.key, f"OOM: {exc}", final=final)
            if final:
                return store.get(job.key)  # type: ignore[return-value]
            for hook in _ON_OOM:
                try:
                    hook()
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    pass
            time.sleep(3)
        except StudioError as exc:
            generic_failures += 1
            final = (not exc.retryable) or generic_failures >= min(max_attempts, exc.max_retries + 1)
            _log.warning("job error", key=job.key, final=final, error=str(exc)[:500])
            store.fail(job.key, f"{type(exc).__name__}: {exc}", final=final)
            if final:
                return store.get(job.key)  # type: ignore[return-value]
            time.sleep(min(60, 5 * 2 ** (generic_failures - 1)))
        except Exception as exc:  # noqa: BLE001 - unexpected bug: record, don't loop
            store.fail(job.key, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", final=True)
            _log.error("job crashed", key=job.key, error=str(exc))
            return store.get(job.key)  # type: ignore[return-value]


def run_pending(store: JobStore, group: str | None = None, **kw: Any) -> dict[str, int]:
    """Run every pending job (in priority order). Safe to call again after a crash."""
    recovered = store.recover()
    if recovered:
        _log.info("recovered interrupted jobs", count=recovered)
    stats = {"done": 0, "failed": 0}
    for job in store.pending(group):
        result = run_job(store, job, **kw)
        stats["done" if result.status == "done" else "failed"] += 1
    return stats
