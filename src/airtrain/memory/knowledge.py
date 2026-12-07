"""Temporal Knowledge Base of Updates with supersession & contradiction resolution."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from airtrain.db.store import AirTrainStore, sanitize_fts_query, utc_now
from airtrain.memory.embeddings import (
    EmbeddingProvider,
    cosine_similarity,
    decode_vector,
    encode_vector,
    get_embedding_provider,
)

NEGATION_WORDS = {"not", "never", "no", "deprecated", "removed", "replaced", "instead", "avoid", "broken"}


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_.-]{2,}", text.lower()))


class KnowledgeService:
    """Manages provenance-backed temporal claims and breaking update chains."""

    def __init__(self, store: AirTrainStore, embedder: EmbeddingProvider | None = None) -> None:
        self.store = store
        self.embedder = embedder or get_embedding_provider(store.settings)

    async def assert_claim(
        self,
        subject: str,
        claim_text: str,
        predicate: str = "fact",
        scope: str = "global",
        source_type: str = "manual",
        source_url: str = "",
        confidence: float = 0.85,
        freshness_ttl_days: int = 30,
        supersede_matching: bool = True,
    ) -> dict[str, Any]:
        now = utc_now()
        clean_subject = subject.strip()
        clean_claim = claim_text.strip()
        clean_pred = predicate.strip() or "fact"
        vec = await self.embedder.embed(f"{clean_subject} {clean_pred} {clean_claim}")
        blob = encode_vector(vec)

        with self.store.connect() as conn:
            # Find active claims in same subject/scope to detect duplicates or updates
            existing_rows = conn.execute(
                """
                SELECT * FROM kb_claims
                WHERE status = 'active'
                  AND LOWER(subject) = LOWER(?)
                  AND (scope = ? OR scope = 'global')
                ORDER BY id DESC
                """,
                (clean_subject, scope),
            ).fetchall()

            duplicate_id: int | None = None
            supersede_target_id: int | None = None
            new_tokens = _token_set(clean_claim)

            for row in existing_rows:
                old_claim = row["claim_text"]
                if old_claim.strip().lower() == clean_claim.lower():
                    duplicate_id = row["id"]
                    break
                old_vec = decode_vector(row["embedding_blob"])
                sim = cosine_similarity(vec, old_vec)
                old_tokens = _token_set(old_claim)
                jaccard = len(new_tokens & old_tokens) / max(1, len(new_tokens | old_tokens))
                same_predicate = row["predicate"].lower() == clean_pred.lower()
                if supersede_matching and (same_predicate or sim >= 0.45 or jaccard >= 0.30):
                    supersede_target_id = row["id"]
                    break

            if duplicate_id is not None:
                conn.execute(
                    """
                    UPDATE kb_claims
                    SET verified_at = ?,
                        confidence = MIN(1.0, MAX(confidence, ?)),
                        source_url = CASE WHEN ? != '' THEN ? ELSE source_url END
                    WHERE id = ?
                    """,
                    (now, confidence, source_url, source_url, duplicate_id),
                )
                row = conn.execute("SELECT * FROM kb_claims WHERE id = ?", (duplicate_id,)).fetchone()
                res = self._row_to_dict(row)
                res["resolution"] = "refreshed"
                return res

            cur = conn.execute(
                """
                INSERT INTO kb_claims (
                    subject, predicate, claim_text, scope, source_type, source_url,
                    confidence, freshness_ttl_days, valid_from, valid_until, supersedes_id,
                    status, embedding_blob, created_at, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 'active', ?, ?, ?)
                """,
                (
                    clean_subject,
                    clean_pred,
                    clean_claim,
                    scope,
                    source_type,
                    source_url,
                    max(0.0, min(1.0, confidence)),
                    max(1, freshness_ttl_days),
                    now,
                    supersede_target_id,
                    blob,
                    now,
                    now,
                ),
            )
            new_id = int(cur.lastrowid)

            if supersede_target_id is not None:
                old_row = conn.execute(
                    "SELECT claim_text FROM kb_claims WHERE id = ?", (supersede_target_id,)
                ).fetchone()
                conn.execute(
                    "UPDATE kb_claims SET status = 'superseded', valid_until = ? WHERE id = ?",
                    (now, supersede_target_id),
                )
                conn.execute(
                    """
                    INSERT INTO kb_edges (src_claim_id, relation, dst_claim_id, reason, created_at)
                    VALUES (?, 'SUPERSEDES', ?, 'Updated knowledge for same subject/predicate', ?)
                    """,
                    (new_id, supersede_target_id, now),
                )
                summary = f"[{clean_subject}] Updated ({clean_pred}): '{clean_claim[:120]}' supersedes '{old_row['claim_text'][:100]}'"
                conn.execute(
                    """
                    INSERT INTO kb_updates (claim_id, previous_claim_id, change_type, summary, source_url, created_at)
                    VALUES (?, ?, 'superseded', ?, ?, ?)
                    """,
                    (new_id, supersede_target_id, summary, source_url, now),
                )
                resolution = "superseded"
            else:
                summary = f"[{clean_subject}] Added ({clean_pred}): {clean_claim[:140]}"
                conn.execute(
                    """
                    INSERT INTO kb_updates (claim_id, previous_claim_id, change_type, summary, source_url, created_at)
                    VALUES (?, NULL, 'added', ?, ?, ?)
                    """,
                    (new_id, summary, source_url, now),
                )
                resolution = "added"

            row = conn.execute("SELECT * FROM kb_claims WHERE id = ?", (new_id,)).fetchone()
            res = self._row_to_dict(row)
            res["resolution"] = resolution
            return res

    async def query_claims(
        self,
        query: str = "",
        scope: str | None = None,
        include_superseded: bool = False,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        status_clause = "1=1" if include_superseded else "c.status = 'active'"
        scope_clause = "(c.scope = ? OR c.scope = 'global')" if scope else "1=1"

        with self.store.connect() as conn:
            if not query.strip():
                params: list[Any] = [scope] if scope else []
                params.append(limit)
                rows = conn.execute(
                    f"""
                    SELECT c.* FROM kb_claims c
                    WHERE {status_clause} AND {scope_clause}
                    ORDER BY c.verified_at DESC, c.id DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]

            q_vec = await self.embedder.embed(query)
            fts = sanitize_fts_query(query)
            bm25_scores: dict[int, float] = {}
            if fts:
                fts_rows = conn.execute(
                    f"""
                    SELECT c.id, bm25(kb_fts) AS rank
                    FROM kb_fts
                    JOIN kb_claims c ON c.id = kb_fts.rowid
                    WHERE kb_fts MATCH ? AND {status_clause} AND {scope_clause}
                    LIMIT 60
                    """,
                    ([fts, scope] if scope else [fts]),
                ).fetchall()
                for fr in fts_rows:
                    # bm25() in SQLite FTS5 is negative (more negative = stronger match)
                    raw_pos = max(0.0, -float(fr["rank"]))
                    bm25_scores[fr["id"]] = raw_pos / (1.0 + raw_pos) if raw_pos > 0 else 0.25

            all_params: list[Any] = [scope] if scope else []
            candidates = conn.execute(
                f"SELECT * FROM kb_claims c WHERE {status_clause} AND {scope_clause} ORDER BY c.id DESC LIMIT 300",
                all_params,
            ).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        now_dt = datetime.now(timezone.utc)
        for row in candidates:
            item = self._row_to_dict(row)
            vec = decode_vector(row["embedding_blob"])
            cos = max(0.0, cosine_similarity(q_vec, vec))
            bm25 = bm25_scores.get(item["id"], 0.0)
            freshness = self._freshness_score(item["verified_at"], item["freshness_ttl_days"], now_dt)
            impr = item["impressions"]
            utility = (item["wins"] + 1.0) / (impr + 2.0)
            score = 0.42 * bm25 + 0.38 * cos + 0.12 * freshness + 0.08 * utility
            if row["status"] == "active" and (score > 0.08 or bm25 > 0.0):
                item["score"] = round(score, 4)
                scored.append((score, item))
            elif include_superseded and score > 0.08:
                item["score"] = round(score, 4)
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def list_updates(self, limit: int = 25) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT u.*, c.subject, c.predicate, c.scope, c.status AS current_status
                FROM kb_updates u
                JOIN kb_claims c ON c.id = u.claim_id
                ORDER BY u.id DESC
                LIMIT ?
                """,
                (max(1, min(200, limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _freshness_score(verified_at: str, ttl_days: int, now_dt: datetime) -> float:
        try:
            dt = datetime.fromisoformat(verified_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now_dt - dt).total_seconds() / 86400.0)
            return max(0.1, 1.0 - (age_days / max(1.0, float(ttl_days) * 2.0)))
        except Exception:
            return 0.5

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        d = dict(row)
        d.pop("embedding_blob", None)
        return d
