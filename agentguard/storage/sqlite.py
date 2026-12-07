"""SQLite-backed :class:`RunRepository`.

Design notes
------------
* stdlib ``sqlite3`` only — no server, trivially portable into CI caches/artifacts.
* A new connection per operation: safe from any thread (the API serves requests
  concurrently) and no long-lived handles to leak. WAL mode keeps readers (the
  dashboard) from blocking the writer (a CI run).
* Every statement is parameterized; refs are never interpolated into SQL.
* Schema changes are versioned in ``schema_migrations`` and applied in order, so an
  existing database upgrades in place.
* Each case result is stored whole as JSON (lossless, replayable) next to a few
  indexed columns for listing/filtering.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentguard.core.harness import HarnessResult
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.storage.redaction import redact
from agentguard.storage.repository import NotFoundError, StoredRun, SuiteRunSummary

logger = logging.getLogger("agentguard.storage")

DEFAULT_DB_PATH = Path(".agentguard") / "agentguard.db"

_MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE suite_runs (
            id TEXT PRIMARY KEY,
            agent TEXT NOT NULL,
            label TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            num_cases INTEGER NOT NULL,
            num_passed INTEGER NOT NULL,
            options_json TEXT NOT NULL
        );
        CREATE INDEX idx_suite_runs_created ON suite_runs(created_at DESC);
        CREATE INDEX idx_suite_runs_agent ON suite_runs(agent);

        CREATE TABLE runs (
            id TEXT PRIMARY KEY,
            suite_run_id TEXT NOT NULL REFERENCES suite_runs(id) ON DELETE CASCADE,
            scenario TEXT NOT NULL,
            verdict TEXT NOT NULL,
            tool_calls INTEGER NOT NULL,
            faults INTEGER NOT NULL,
            duration_seconds REAL,
            created_at REAL NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX idx_runs_suite ON runs(suite_run_id);
        CREATE INDEX idx_runs_scenario ON runs(scenario);

        CREATE TABLE baselines (
            name TEXT PRIMARY KEY,
            suite_run_id TEXT NOT NULL REFERENCES suite_runs(id) ON DELETE RESTRICT,
            note TEXT NOT NULL DEFAULT '',
            set_at REAL NOT NULL
        );

        CREATE TABLE replays (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            outcome TEXT NOT NULL,
            created_at REAL NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX idx_replays_run ON replays(run_id);
        """,
    ),
]


def resolve_db_path(path: str | os.PathLike[str] | None = None) -> Path:
    """``path`` > ``$AGENTGUARD_DB`` > ``.agentguard/agentguard.db``."""
    if path is not None:
        return Path(path)
    env = os.environ.get("AGENTGUARD_DB")
    return Path(env) if env else DEFAULT_DB_PATH


class SQLiteRunRepository:
    def __init__(
        self, path: str | os.PathLike[str] | None = None, *, redact_secrets: bool = True
    ) -> None:
        self.path = resolve_db_path(path)
        self.redact_secrets = redact_secrets
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: sqlite3.Connection | None = None
        if str(self.path) == ":memory:":
            # A private in-memory DB lives only as long as its connection; keep one.
            self._memory_conn = self._open()
        self._migrate()

    # -- connection management ---------------------------------------------------

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if str(self.path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
        return conn

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._memory_conn or self._open()
        try:
            with conn:  # commit on success, roll back on error
                yield conn
        finally:
            if self._memory_conn is None:
                conn.close()

    def _migrate(self) -> None:
        with self._conn() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
            )
            applied = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations")}
            for version, script in _MIGRATIONS:
                if version in applied:
                    continue
                logger.info("applying storage migration %d", version)
                conn.executescript(script)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (version, time.time()),
                )

    @property
    def schema_version(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
        return int(row["v"] or 0)

    # -- suite runs --------------------------------------------------------------

    def save_suite_run(self, run: SuiteRun) -> None:
        data = run.to_dict()
        if self.redact_secrets:
            data = redact(data)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO suite_runs"
                "(id, agent, label, created_at, num_cases, num_passed, options_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET agent=excluded.agent, label=excluded.label, "
                "created_at=excluded.created_at, num_cases=excluded.num_cases, "
                "num_passed=excluded.num_passed, options_json=excluded.options_json",
                (
                    run.id,
                    run.agent,
                    run.label,
                    run.created_at,
                    len(run.results),
                    run.num_passed,
                    json.dumps(data["options"]),
                ),
            )
            conn.execute("DELETE FROM runs WHERE suite_run_id = ?", (run.id,))
            conn.executemany(
                "INSERT INTO runs(id, suite_run_id, scenario, verdict, tool_calls, faults, "
                "duration_seconds, created_at, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        result.trajectory.id,
                        run.id,
                        result.trajectory.scenario_name,
                        result.verdict,
                        result.metrics.num_tool_calls,
                        result.metrics.num_faults_injected,
                        result.metrics.duration_seconds,
                        run.created_at,
                        json.dumps(payload),
                    )
                    for result, payload in zip(run.results, data["results"], strict=True)
                ],
            )
        logger.info("saved suite run %s (%d cases)", run.id, len(run.results))

    def _resolve_suite_run_id(self, conn: sqlite3.Connection, ref: str) -> str:
        if ref == "latest":
            row = conn.execute(
                "SELECT id FROM suite_runs ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise NotFoundError("No suite runs have been recorded yet")
            return str(row["id"])
        rows = conn.execute(
            "SELECT id FROM suite_runs WHERE id = ? OR id LIKE ? ESCAPE '\\' LIMIT 2",
            (ref, _escape_like(ref) + "%"),
        ).fetchall()
        exact = [r["id"] for r in rows if r["id"] == ref]
        if exact:
            return str(exact[0])
        if not rows:
            raise NotFoundError(f"No suite run matching {ref!r}")
        if len(rows) > 1:
            raise NotFoundError(f"Suite run reference {ref!r} is ambiguous; use more characters")
        return str(rows[0]["id"])

    def get_suite_run(self, ref: str) -> SuiteRun:
        with self._conn() as conn:
            suite_run_id = self._resolve_suite_run_id(conn, ref)
            head = conn.execute("SELECT * FROM suite_runs WHERE id = ?", (suite_run_id,)).fetchone()
            rows = conn.execute(
                "SELECT payload_json FROM runs WHERE suite_run_id = ? ORDER BY rowid",
                (suite_run_id,),
            ).fetchall()
        return SuiteRun(
            id=head["id"],
            agent=head["agent"],
            label=head["label"],
            created_at=head["created_at"],
            options=json.loads(head["options_json"]),
            results=[HarnessResult.from_dict(json.loads(r["payload_json"])) for r in rows],
        )

    def list_suite_runs(self, limit: int = 50, agent: str | None = None) -> list[SuiteRunSummary]:
        query = "SELECT * FROM suite_runs"
        params: list[Any] = []
        if agent:
            query += " WHERE agent = ?"
            params.append(agent)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(limit, 1000)))
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            SuiteRunSummary(
                id=r["id"],
                agent=r["agent"],
                label=r["label"],
                created_at=r["created_at"],
                num_cases=r["num_cases"],
                num_passed=r["num_passed"],
                options=json.loads(r["options_json"]),
            )
            for r in rows
        ]

    # -- individual runs ----------------------------------------------------------

    def get_run(self, run_id: str) -> StoredRun:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT suite_run_id, payload_json FROM runs WHERE id = ? OR id LIKE ? ESCAPE '\\' "
                "LIMIT 2",
                (run_id, _escape_like(run_id) + "%"),
            ).fetchall()
        if not rows:
            raise NotFoundError(f"No run matching {run_id!r}")
        if len(rows) > 1:
            exact = [r for r in rows if json.loads(r["payload_json"])["trajectory"]["id"] == run_id]
            if not exact:
                raise NotFoundError(f"Run reference {run_id!r} is ambiguous; use more characters")
            rows = exact
        row = rows[0]
        return StoredRun(
            suite_run_id=row["suite_run_id"],
            result=HarnessResult.from_dict(json.loads(row["payload_json"])),
        )

    # -- baselines ----------------------------------------------------------------

    def set_baseline(self, name: str, suite_run_id: str, note: str = "") -> None:
        with self._conn() as conn:
            resolved = self._resolve_suite_run_id(conn, suite_run_id)
            conn.execute(
                "INSERT INTO baselines(name, suite_run_id, note, set_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET suite_run_id=excluded.suite_run_id, "
                "note=excluded.note, set_at=excluded.set_at",
                (name, resolved, note, time.time()),
            )

    def get_baseline(self, name: str) -> SuiteRun:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT suite_run_id FROM baselines WHERE name = ?", (name,)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"No baseline named {name!r}")
        return self.get_suite_run(row["suite_run_id"])

    def list_baselines(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT name, suite_run_id, note, set_at FROM baselines ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]

    # -- replays ------------------------------------------------------------------

    def save_replay(self, run_id: str, payload: dict[str, Any]) -> str:
        replay_id = uuid.uuid4().hex[:12]
        data = redact(payload) if self.redact_secrets else payload
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO replays(id, run_id, outcome, created_at, payload_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (replay_id, run_id, str(payload.get("outcome", "")), time.time(), json.dumps(data)),
            )
        return replay_id

    def list_replays(self, run_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT id, run_id, outcome, created_at, payload_json FROM replays"
        params: list[Any] = []
        if run_id:
            query += " WHERE run_id = ?"
            params.append(run_id)
        query += " ORDER BY created_at DESC, rowid DESC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            {
                "id": r["id"],
                "run_id": r["run_id"],
                "outcome": r["outcome"],
                "created_at": r["created_at"],
                **json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    # -- maintenance --------------------------------------------------------------

    def prune(self, keep: int) -> int:
        if keep < 0:
            raise ValueError("keep must be >= 0")
        with self._conn() as conn:
            doomed = conn.execute(
                "SELECT id FROM suite_runs WHERE id NOT IN (SELECT suite_run_id FROM baselines) "
                "ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?",
                (keep,),
            ).fetchall()
            ids = [r["id"] for r in doomed]
            conn.executemany("DELETE FROM suite_runs WHERE id = ?", [(i,) for i in ids])
        return len(ids)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
