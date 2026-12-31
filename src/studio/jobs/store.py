"""Durable job queue on SQLite (stdlib only).

Jobs have a stable `key` chosen by the caller (e.g. "scene-012/video/take-1"), so re-running
a render never duplicates work: an existing done job with the same cache_key is skipped,
and a job whose params changed gets a new cache_key and is re-queued.

State machine: pending -> running -> done | failed.  `recover()` turns `running` rows left by
a crash/reboot back into `pending`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    key          TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    grp          TEXT,
    priority     INTEGER NOT NULL DEFAULT 100,
    cache_key    TEXT NOT NULL,
    params       TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',
    attempts     INTEGER NOT NULL DEFAULT 0,
    outputs      TEXT,
    meta         TEXT,
    error        TEXT,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    started_at   REAL,
    finished_at  REAL
);
CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs(status, priority, created_at);
CREATE INDEX IF NOT EXISTS ix_jobs_cache ON jobs(cache_key, status);
CREATE TABLE IF NOT EXISTS events (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts    REAL NOT NULL,
    key   TEXT NOT NULL,
    event TEXT NOT NULL,
    data  TEXT
);
"""


def cache_key(kind: str, params: dict[str, Any], salt: str = "") -> str:
    canonical = json.dumps({"kind": kind, "params": params, "salt": salt}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass
class Job:
    key: str
    kind: str
    group: str | None
    priority: int
    cache_key: str
    params: dict[str, Any]
    status: str
    attempts: int
    outputs: list[str]
    meta: dict[str, Any]
    error: str | None
    created_at: float
    updated_at: float
    started_at: float | None
    finished_at: float | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Job":
        return cls(
            key=row["key"],
            kind=row["kind"],
            group=row["grp"],
            priority=row["priority"],
            cache_key=row["cache_key"],
            params=json.loads(row["params"]),
            status=row["status"],
            attempts=row["attempts"],
            outputs=json.loads(row["outputs"] or "[]"),
            meta=json.loads(row["meta"] or "{}"),
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class JobStore:
    def __init__(self, db_path: Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        try:
            yield conn
        finally:
            conn.close()

    def _event(self, c: sqlite3.Connection, key: str, event: str, data: Any = None) -> None:
        c.execute(
            "INSERT INTO events(ts, key, event, data) VALUES (?,?,?,?)",
            (time.time(), key, event, json.dumps(data, default=str) if data is not None else None),
        )

    # ------------------------------------------------------------------ write
    def put(
        self,
        key: str,
        kind: str,
        params: dict[str, Any],
        group: str | None = None,
        priority: int = 100,
        salt: str = "",
    ) -> Job:
        """Insert or update a job. Unchanged done jobs stay done (idempotent re-planning)."""
        ck = cache_key(kind, params, salt)
        now = time.time()
        with self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE key=?", (key,)).fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO jobs(key, kind, grp, priority, cache_key, params, status, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?, 'pending', ?, ?)",
                    (key, kind, group, priority, ck, json.dumps(params, default=str), now, now),
                )
                self._event(c, key, "created")
            elif row["cache_key"] != ck:
                c.execute(
                    "UPDATE jobs SET kind=?, grp=?, priority=?, cache_key=?, params=?, status='pending',"
                    " attempts=0, error=NULL, updated_at=? WHERE key=?",
                    (kind, group, priority, ck, json.dumps(params, default=str), now, key),
                )
                self._event(c, key, "params_changed", {"previous_outputs": json.loads(row["outputs"] or "[]")})
            row = c.execute("SELECT * FROM jobs WHERE key=?", (key,)).fetchone()
        return Job.from_row(row)

    def claim(self, key: str) -> Job:
        now = time.time()
        with self._conn() as c:
            c.execute(
                "UPDATE jobs SET status='running', attempts=attempts+1, started_at=?, updated_at=? WHERE key=?",
                (now, now, key),
            )
            self._event(c, key, "started")
            return Job.from_row(c.execute("SELECT * FROM jobs WHERE key=?", (key,)).fetchone())

    def done(self, key: str, outputs: list[str], meta: dict[str, Any]) -> None:
        now = time.time()
        with self._conn() as c:
            c.execute(
                "UPDATE jobs SET status='done', outputs=?, meta=?, error=NULL, finished_at=?, updated_at=? WHERE key=?",
                (json.dumps(outputs), json.dumps(meta, default=str), now, now, key),
            )
            self._event(c, key, "done", {"outputs": outputs})

    def fail(self, key: str, error: str, final: bool) -> None:
        now = time.time()
        status = "failed" if final else "pending"
        with self._conn() as c:
            c.execute(
                "UPDATE jobs SET status=?, error=?, updated_at=?, finished_at=? WHERE key=?",
                (status, error[:8000], now, now if final else None, key),
            )
            self._event(c, key, "failed" if final else "retry", {"error": error[:2000]})

    def reset(self, key: str) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE jobs SET status='pending', attempts=0, error=NULL, updated_at=? WHERE key=?",
                (time.time(), key),
            )
            self._event(c, key, "reset")

    def recover(self) -> int:
        """Crash recovery: jobs stuck in 'running' go back to 'pending'."""
        with self._conn() as c:
            n = c.execute(
                "UPDATE jobs SET status='pending', updated_at=? WHERE status='running'", (time.time(),)
            ).rowcount
            if n:
                self._event(c, "*", "recovered", {"count": n})
            return n

    # ------------------------------------------------------------------ read
    def get(self, key: str) -> Job | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE key=?", (key,)).fetchone()
            return Job.from_row(row) if row else None

    def cached(self, ck: str) -> Job | None:
        """A done job with identical inputs whose outputs still exist on disk."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM jobs WHERE cache_key=? AND status='done' ORDER BY finished_at DESC", (ck,)
            ).fetchall()
        for row in rows:
            job = Job.from_row(row)
            if job.outputs and all(Path(p).exists() for p in job.outputs):
                return job
        return None

    def pending(self, group: str | None = None) -> list[Job]:
        q = "SELECT * FROM jobs WHERE status='pending'"
        args: tuple = ()
        if group:
            q += " AND (grp=? OR grp LIKE ?)"
            args = (group, f"{group}/%")
        q += " ORDER BY priority, created_at"
        with self._conn() as c:
            return [Job.from_row(r) for r in c.execute(q, args).fetchall()]

    def all(self, status: str | None = None, group: str | None = None) -> list[Job]:
        q, args = "SELECT * FROM jobs WHERE 1=1", []
        if status:
            q += " AND status=?"
            args.append(status)
        if group:
            q += " AND (grp=? OR grp LIKE ?)"
            args += [group, f"{group}/%"]
        q += " ORDER BY priority, created_at"
        with self._conn() as c:
            return [Job.from_row(r) for r in c.execute(q, args).fetchall()]

    def summary(self) -> dict[str, int]:
        with self._conn() as c:
            return {r["status"]: r["n"] for r in c.execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status")}
