"""SQLite persistence layer for EvalPulse benchmark runs and per-case results."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import uuid

DEFAULT_DB_PATH = "evalpulse_runs.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid TEXT NOT NULL UNIQUE,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    suite_name TEXT NOT NULL,
    suite_path TEXT NOT NULL,
    suite_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    passed_cases INTEGER NOT NULL,
    failed_cases INTEGER NOT NULL,
    error_cases INTEGER NOT NULL,
    pass_rate REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    p95_latency_ms REAL NOT NULL,
    total_prompt_tokens INTEGER NOT NULL,
    total_completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS case_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    case_id TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    system_prompt TEXT,
    response_text TEXT,
    passed INTEGER NOT NULL,
    score REAL NOT NULL,
    grader TEXT NOT NULL,
    reason TEXT NOT NULL,
    details_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    error TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(provider, model, created_at);
CREATE INDEX IF NOT EXISTS idx_case_results_run ON case_results(run_id);
"""


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute a linearly interpolated percentile (0-100)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    clamped = max(0.0, min(100.0, float(percentile)))
    rank = (len(ordered) - 1) * (clamped / 100.0)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return round(ordered[low], 2)
    weight = rank - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * weight, 2)


def compute_category_stats(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate pass/fail counts, pass rate, and average latency per category."""
    buckets: dict[str, dict[str, Any]] = {}
    for item in results:
        cat = str(item.get("category", "unknown"))
        entry = buckets.setdefault(
            cat,
            {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "latencies": [],
                "scores": [],
            },
        )
        entry["total"] += 1
        if item.get("passed"):
            entry["passed"] += 1
        else:
            entry["failed"] += 1
        entry["latencies"].append(float(item.get("latency_ms", 0.0)))
        entry["scores"].append(float(item.get("score", 0.0)))

    stats: dict[str, dict[str, Any]] = {}
    for cat, entry in buckets.items():
        total = entry["total"]
        latencies = entry["latencies"]
        scores = entry["scores"]
        stats[cat] = {
            "total": total,
            "passed": entry["passed"],
            "failed": entry["failed"],
            "pass_rate": round((entry["passed"] / total) * 100.0, 2) if total else 0.0,
            "avg_score": round((sum(scores) / total) * 100.0, 2) if total else 0.0,
            "avg_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
        }
    return stats


class EvalStorage:
    """SQLite storage backend for historical model benchmark comparisons."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if self.db_path.parent and str(self.db_path.parent) not in ("", "."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def save_run(
        self,
        provider: str,
        model: str,
        suite_name: str,
        suite_path: str,
        suite_version: str,
        results: list[dict[str, Any]],
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a benchmark run and all per-case results, returning run summary."""
        timestamp = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        run_uid = uuid.uuid4().hex[:12]

        total_cases = len(results)
        passed_cases = sum(1 for r in results if r.get("passed"))
        error_cases = sum(1 for r in results if r.get("error"))
        failed_cases = total_cases - passed_cases
        pass_rate = round((passed_cases / total_cases) * 100.0, 2) if total_cases else 0.0

        latencies = [float(r.get("latency_ms", 0.0)) for r in results if not r.get("error")]
        if not latencies:
            latencies = [float(r.get("latency_ms", 0.0)) for r in results]
        avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        p95_latency_ms = compute_percentile(latencies, 95.0)

        total_prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in results)
        total_completion_tokens = sum(int(r.get("completion_tokens", 0)) for r in results)
        total_tokens = sum(int(r.get("total_tokens", 0)) for r in results)

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO runs (
                    run_uid, provider, model, suite_name, suite_path, suite_version,
                    created_at, total_cases, passed_cases, failed_cases, error_cases,
                    pass_rate, avg_latency_ms, p95_latency_ms,
                    total_prompt_tokens, total_completion_tokens, total_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_uid,
                    provider,
                    model,
                    suite_name,
                    suite_path,
                    suite_version,
                    timestamp,
                    total_cases,
                    passed_cases,
                    failed_cases,
                    error_cases,
                    pass_rate,
                    avg_latency_ms,
                    p95_latency_ms,
                    total_prompt_tokens,
                    total_completion_tokens,
                    total_tokens,
                ),
            )
            run_id = int(cursor.lastrowid)

            rows = [
                (
                    run_id,
                    str(r["case_id"]),
                    str(r["category"]),
                    str(r.get("title", r["case_id"])),
                    str(r.get("prompt", "")),
                    r.get("system_prompt"),
                    r.get("response_text", ""),
                    1 if r.get("passed") else 0,
                    float(r.get("score", 0.0)),
                    str(r.get("grader", r["category"])),
                    str(r.get("reason", "")),
                    json.dumps(r.get("details", {}), ensure_ascii=False),
                    float(r.get("latency_ms", 0.0)),
                    int(r.get("prompt_tokens", 0)),
                    int(r.get("completion_tokens", 0)),
                    int(r.get("total_tokens", 0)),
                    r.get("error"),
                )
                for r in results
            ]
            conn.executemany(
                """
                INSERT INTO case_results (
                    run_id, case_id, category, title, prompt, system_prompt,
                    response_text, passed, score, grader, reason, details_json,
                    latency_ms, prompt_tokens, completion_tokens, total_tokens, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        return {
            "id": run_id,
            "run_uid": run_uid,
            "provider": provider,
            "model": model,
            "suite_name": suite_name,
            "suite_path": suite_path,
            "suite_version": suite_version,
            "created_at": timestamp,
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "failed_cases": failed_cases,
            "error_cases": error_cases,
            "pass_rate": pass_rate,
            "avg_latency_ms": avg_latency_ms,
            "p95_latency_ms": p95_latency_ms,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "category_stats": compute_category_stats(results),
        }

    def list_runs(self, limit: int = 50, suite_name: str | None = None) -> list[dict[str, Any]]:
        """Return recent runs ordered newest first."""
        with self._connect() as conn:
            if suite_name:
                rows = conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE suite_name = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (suite_name, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM runs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_run_results(self, run_id: int) -> list[dict[str, Any]]:
        """Fetch all per-case results for a given run_id."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM case_results
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["passed"] = bool(item["passed"])
            try:
                item["details"] = json.loads(item.get("details_json") or "{}")
            except json.JSONDecodeError:
                item["details"] = {}
            results.append(item)
        return results

    def get_latest_runs_by_model(self, suite_name: str | None = None) -> list[dict[str, Any]]:
        """Return the latest run for each unique (provider, model), sorted by score."""
        all_runs = self.list_runs(limit=500, suite_name=suite_name)
        seen: set[tuple[str, str]] = set()
        latest: list[dict[str, Any]] = []
        for run in all_runs:
            key = (run["provider"], run["model"])
            if key in seen:
                continue
            seen.add(key)
            results = self.get_run_results(int(run["id"]))
            enriched = dict(run)
            enriched["results"] = results
            enriched["category_stats"] = compute_category_stats(results)
            latest.append(enriched)

        latest.sort(
            key=lambda r: (
                -float(r.get("pass_rate", 0.0)),
                float(r.get("avg_latency_ms", 0.0)),
            )
        )
        return latest

    def get_runs_with_results(
        self, limit: int = 30, suite_name: str | None = None
    ) -> list[dict[str, Any]]:
        """Fetch recent runs enriched with their per-case results and category stats."""
        runs = self.list_runs(limit=limit, suite_name=suite_name)
        enriched: list[dict[str, Any]] = []
        for run in runs:
            results = self.get_run_results(int(run["id"]))
            item = dict(run)
            item["results"] = results
            item["category_stats"] = compute_category_stats(results)
            enriched.append(item)
        return enriched
