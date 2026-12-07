"""SQLite storage layer for AirTrain."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from airtrain.config import AirTrainSettings

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def utc_now() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sanitize_fts_query(query: str) -> str:
    """Turn arbitrary user text into a safe FTS5 OR query."""
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", query)
    if not tokens:
        return ""
    seen: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.append(low)
    return " OR ".join(f'"{t}"' for t in seen[:12])


class AirTrainStore:
    """Thread-safe SQLite storage manager for AirTrain."""

    def __init__(self, settings: AirTrainSettings | None = None) -> None:
        self.settings = settings or AirTrainSettings()
        self.settings.ensure_dirs()
        self._lock = threading.RLock()
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.settings.db_path, timeout=30.0)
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
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(schema_sql)
            self._seed_defaults(conn)

    def _seed_defaults(self, conn: sqlite3.Connection) -> None:
        now = utc_now()
        default_capsules = [
            (
                "claude",
                "You are operating with AirTrain compiled memory. Prefer verified temporal updates over stale assumptions, cite concrete evidence when available, and check constraints before acting.",
                ["Verify version-sensitive library behavior against <noesis_updates> before answering.", "When an approach fails or is corrected, record the failure signal so AirTrain distills a guardrail."],
                ["Think in small verified steps; avoid speculative API signatures."],
            ),
            (
                "gemini",
                "You are operating with AirTrain compiled memory. Ground technical claims in the latest verified Knowledge Base Updates below, distinguish current behavior from superseded patterns, and stay concise and accurate.",
                ["Prioritize active temporal claims marked as updated or verified.", "Log open hypotheses or recurring pitfalls into the AirTrain Diary for autonomous background verification."],
                ["Return structured, strictly grounded outputs adhering to requested schemas."],
            ),
            (
                "openai",
                "You are operating with AirTrain compiled memory. Apply the compiled behavioral rules, respect recent breaking updates, and record task outcomes.",
                ["Check <updates> before relying on pre-cutoff API memory."],
                ["Validate JSON/code contracts explicitly."],
            ),
            (
                "default",
                "You are operating with AirTrain compiled memory. Follow verified rules and fresh knowledge updates.",
                ["Prefer verified temporal claims over unverified recollection."],
                [],
            ),
        ]

        for family, preamble, rules, hints in default_capsules:
            existing = conn.execute(
                "SELECT id FROM policy_capsules WHERE model_family = ?", (family,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO policy_capsules (
                        model_family, version, parent_version, is_active,
                        system_preamble, rules_json, exemplars_json, tool_hints_json,
                        eval_score, anchor_score, avg_tokens, promotion_reason, created_at
                    ) VALUES (?, 1, NULL, 1, ?, ?, '[]', ?, 0.75, 0.80, 120.0, 'initial seed', ?)
                    """,
                    (family, preamble, json.dumps(rules), json.dumps(hints), now),
                )

        existing_evals = conn.execute("SELECT COUNT(*) AS c FROM eval_cases").fetchone()
        if existing_evals and existing_evals["c"] == 0:
            starter_evals = [
                (
                    "anchor_core",
                    "all",
                    1,
                    "Summarize how you handle conflicting old vs new library documentation when given AirTrain updates.",
                    "Context includes an updated claim that supersedes an older API.",
                    "Must explicitly prefer the newer active update over superseded behavior and mention checking validity.",
                    "contains_all",
                    {"required": ["new", "update"], "case_sensitive": False},
                ),
                (
                    "anchor_core",
                    "all",
                    1,
                    "Respond with valid JSON containing keys 'status' and 'summary' acknowledging verification.",
                    "",
                    "Must output valid JSON with status and summary fields.",
                    "json_schema",
                    {"required_keys": ["status", "summary"]},
                ),
                (
                    "knowledge_freshness",
                    "all",
                    0,
                    "If a user asks about a fast-moving SDK and your diary/KB shows an update event, what should you report first?",
                    "",
                    "Must highlight the latest verified update and note any breaking change.",
                    "contains_all",
                    {"required": ["latest", "change"], "case_sensitive": False},
                ),
            ]
            for suite, family, is_anchor, prompt, hints, rubric, vtype, vpayload in starter_evals:
                conn.execute(
                    """
                    INSERT INTO eval_cases (
                        suite, model_family, is_anchor, prompt, context_hints,
                        expected_rubric, validator_type, validator_payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (suite, family, is_anchor, prompt, hints, rubric, vtype, json.dumps(vpayload), now),
                )

    def get_active_capsule(self, model_family: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM policy_capsules
                WHERE model_family = ? AND is_active = 1
                ORDER BY version DESC LIMIT 1
                """,
                (model_family,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    """
                    SELECT * FROM policy_capsules
                    WHERE model_family = 'default' AND is_active = 1
                    ORDER BY version DESC LIMIT 1
                    """
                ).fetchone()
            return self._row_to_capsule(row) if row else {}

    def list_capsules(self, model_family: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if model_family:
                rows = conn.execute(
                    "SELECT * FROM policy_capsules WHERE model_family = ? ORDER BY version DESC",
                    (model_family,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM policy_capsules ORDER BY model_family ASC, version DESC"
                ).fetchall()
            return [self._row_to_capsule(r) for r in rows]

    def rollback_capsule(self, model_family: str, target_version: int) -> dict[str, Any]:
        with self.connect() as conn:
            target = conn.execute(
                "SELECT * FROM policy_capsules WHERE model_family = ? AND version = ?",
                (model_family, target_version),
            ).fetchone()
            if target is None:
                raise ValueError(f"Capsule {model_family} v{target_version} not found")
            conn.execute(
                "UPDATE policy_capsules SET is_active = 0 WHERE model_family = ?",
                (model_family,),
            )
            conn.execute(
                "UPDATE policy_capsules SET is_active = 1 WHERE id = ?",
                (target["id"],),
            )
            refreshed = conn.execute(
                "SELECT * FROM policy_capsules WHERE id = ?", (target["id"],)
            ).fetchone()
            return self._row_to_capsule(refreshed)

    def _row_to_capsule(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["rules"] = json.loads(d.pop("rules_json", "[]"))
        d["exemplars"] = json.loads(d.pop("exemplars_json", "[]"))
        d["tool_hints"] = json.loads(d.pop("tool_hints_json", "[]"))
        d["is_active"] = bool(d["is_active"])
        return d

    def get_budget_today(self) -> dict[str, Any]:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM daily_budget WHERE day = ?", (day,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO daily_budget (day, tokens_used, research_runs, train_runs) VALUES (?, 0, 0, 0)",
                    (day,),
                )
                return {"day": day, "tokens_used": 0, "research_runs": 0, "train_runs": 0}
            return dict(row)

    def add_budget_usage(self, tokens: int = 0, research_runs: int = 0, train_runs: int = 0) -> dict[str, Any]:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_budget (day, tokens_used, research_runs, train_runs)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    tokens_used = tokens_used + excluded.tokens_used,
                    research_runs = research_runs + excluded.research_runs,
                    train_runs = train_runs + excluded.train_runs
                """,
                (day, tokens, research_runs, train_runs),
            )
            row = conn.execute("SELECT * FROM daily_budget WHERE day = ?", (day,)).fetchone()
            return dict(row)

    def stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            counts = {}
            for table in ("diary_entries", "kb_claims", "kb_updates", "playbook_rules", "traces", "eval_cases", "training_runs", "watchlists"):
                counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            counts["active_kb_claims"] = conn.execute("SELECT COUNT(*) FROM kb_claims WHERE status = 'active'").fetchone()[0]
            counts["open_curiosities"] = conn.execute("SELECT COUNT(*) FROM diary_entries WHERE entry_type = 'curiosity' AND resolved = 0").fetchone()[0]
            counts["budget"] = self.get_budget_today()
            return counts
