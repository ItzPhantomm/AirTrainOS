"""Outcome attribution and playbook rule management for AirTrain."""

from __future__ import annotations

import json
from typing import Any, Literal

from airtrain.db.store import AirTrainStore, sanitize_fts_query, utc_now
from airtrain.memory.embeddings import (
    EmbeddingProvider,
    cosine_similarity,
    decode_vector,
    encode_vector,
    get_embedding_provider,
)

OutcomeType = Literal["success", "failure", "corrected", "unknown"]


class AttributionService:
    """Tracks trace outcomes and updates utility weights of injected rules/claims."""

    def __init__(self, store: AirTrainStore, embedder: EmbeddingProvider | None = None) -> None:
        self.store = store
        self.embedder = embedder or get_embedding_provider(store.settings)

    def log_trace(
        self,
        provider: str,
        model: str,
        model_family: str,
        request_summary: str,
        response_summary: str = "",
        compiled_context: str = "",
        injected_kb_ids: list[int] | None = None,
        injected_rule_ids: list[int] | None = None,
        project_scope: str = "global",
        task_type: str = "general",
        latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        outcome: OutcomeType = "unknown",
        feedback_text: str = "",
    ) -> int:
        now = utc_now()
        with self.store.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO traces (
                    created_at, provider, model, model_family, project_scope, task_type,
                    request_summary, compiled_context, injected_kb_ids_json, injected_rule_ids_json,
                    response_summary, latency_ms, tokens_in, tokens_out, outcome, feedback_text, consolidated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    now,
                    provider,
                    model,
                    model_family,
                    project_scope,
                    task_type,
                    request_summary[:2000],
                    compiled_context[:6000],
                    json.dumps(injected_kb_ids or []),
                    json.dumps(injected_rule_ids or []),
                    response_summary[:2000],
                    latency_ms,
                    tokens_in,
                    tokens_out,
                    outcome,
                    feedback_text[:2000],
                ),
            )
            trace_id = int(cur.lastrowid)

        if outcome in ("success", "failure", "corrected"):
            self._apply_attribution(injected_kb_ids or [], injected_rule_ids or [], outcome)
        return trace_id

    def record_outcome(self, trace_id: int, outcome: OutcomeType, feedback: str = "") -> dict[str, Any]:
        with self.store.connect() as conn:
            row = conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
            if row is None:
                raise ValueError(f"Trace #{trace_id} not found")
            prev_outcome = row["outcome"]
            conn.execute(
                "UPDATE traces SET outcome = ?, feedback_text = ? WHERE id = ?",
                (outcome, feedback.strip(), trace_id),
            )
            kb_ids = json.loads(row["injected_kb_ids_json"] or "[]")
            rule_ids = json.loads(row["injected_rule_ids_json"] or "[]")
            updated = dict(conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone())

        if prev_outcome == "unknown" and outcome in ("success", "failure", "corrected"):
            self._apply_attribution(kb_ids, rule_ids, outcome)
        return updated

    def _apply_attribution(self, kb_ids: list[int], rule_ids: list[int], outcome: OutcomeType) -> None:
        win_inc = 1 if outcome == "success" else 0
        loss_inc = 1 if outcome in ("failure", "corrected") else 0
        with self.store.connect() as conn:
            for kid in kb_ids:
                conn.execute(
                    """
                    UPDATE kb_claims
                    SET impressions = impressions + 1,
                        wins = wins + ?,
                        losses = losses + ?
                    WHERE id = ?
                    """,
                    (win_inc, loss_inc, kid),
                )
            for rid in rule_ids:
                conn.execute(
                    """
                    UPDATE playbook_rules
                    SET impressions = impressions + 1,
                        wins = wins + ?,
                        losses = losses + ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (win_inc, loss_inc, utc_now(), rid),
                )

    async def add_playbook_rule(
        self,
        trigger_pattern: str,
        instruction: str,
        anti_pattern: str = "",
        model_family: str = "default",
        scope: str = "global",
        status: str = "active",
        source_trace_id: int | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        vec = await self.embedder.embed(f"{trigger_pattern} {instruction} {anti_pattern}")
        blob = encode_vector(vec)
        with self.store.connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM playbook_rules
                WHERE model_family = ? AND scope = ? AND LOWER(instruction) = LOWER(?)
                """,
                (model_family, scope, instruction.strip()),
            ).fetchone()
            if existing:
                row = conn.execute("SELECT * FROM playbook_rules WHERE id = ?", (existing["id"],)).fetchone()
                return self._row_to_rule(row)
            cur = conn.execute(
                """
                INSERT INTO playbook_rules (
                    model_family, scope, trigger_pattern, instruction, anti_pattern,
                    wins, losses, impressions, status, source_trace_id, embedding_blob,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?, ?, ?)
                """,
                (
                    model_family,
                    scope,
                    trigger_pattern.strip(),
                    instruction.strip(),
                    anti_pattern.strip(),
                    status,
                    source_trace_id,
                    blob,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM playbook_rules WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_to_rule(row)

    async def query_playbook_rules(
        self,
        query: str,
        model_family: str = "default",
        scope: str | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        q_vec = await self.embedder.embed(query)
        fts = sanitize_fts_query(query)
        bm25_scores: dict[int, float] = {}
        with self.store.connect() as conn:
            if fts:
                rows = conn.execute(
                    """
                    SELECT r.id, bm25(playbook_fts) AS rank
                    FROM playbook_fts
                    JOIN playbook_rules r ON r.id = playbook_fts.rowid
                    WHERE playbook_fts MATCH ?
                      AND r.status = 'active'
                      AND (r.model_family = ? OR r.model_family = 'default')
                    LIMIT 40
                    """,
                    (fts, model_family),
                ).fetchall()
                for fr in rows:
                    raw_pos = max(0.0, -float(fr["rank"]))
                    bm25_scores[fr["id"]] = raw_pos / (1.0 + raw_pos) if raw_pos > 0 else 0.25

            candidates = conn.execute(
                """
                SELECT * FROM playbook_rules
                WHERE status = 'active'
                  AND (model_family = ? OR model_family = 'default')
                  AND (? IS NULL OR scope = ? OR scope = 'global')
                ORDER BY id DESC LIMIT 150
                """,
                (model_family, scope, scope),
            ).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for row in candidates:
            item = self._row_to_rule(row)
            cos = max(0.0, cosine_similarity(q_vec, decode_vector(row["embedding_blob"])))
            bm25 = bm25_scores.get(item["id"], 0.0)
            ucb = (item["wins"] + 1.0) / (item["impressions"] + 2.0)
            score = 0.40 * bm25 + 0.35 * cos + 0.25 * ucb
            if score > 0.12 or bm25 > 0.0 or item["wins"] > item["losses"]:
                item["score"] = round(score, 4)
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def list_traces(self, limit: int = 30, outcome: str | None = None) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            if outcome:
                rows = conn.execute(
                    "SELECT * FROM traces WHERE outcome = ? ORDER BY id DESC LIMIT ?",
                    (outcome, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _row_to_rule(row: Any) -> dict[str, Any]:
        d = dict(row)
        d.pop("embedding_blob", None)
        return d
