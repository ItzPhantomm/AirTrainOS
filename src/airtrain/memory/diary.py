"""Living model diary service with SQLite FTS5 + Markdown vault mirroring."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from airtrain.db.store import AirTrainStore, sanitize_fts_query, utc_now

DiaryEntryType = Literal["reflection", "curiosity", "experiment", "preference", "dream", "training"]


class DiaryService:
    """Allows pre-trained models to maintain a persistent reflective diary."""

    def __init__(self, store: AirTrainStore) -> None:
        self.store = store

    def _diary_markdown_path(self, project_scope: str) -> Path:
        now = datetime.now(timezone.utc)
        month_dir = self.store.settings.diary_dir / now.strftime("%Y") / now.strftime("%m")
        month_dir.mkdir(parents=True, exist_ok=True)
        safe_scope = "".join(c if c.isalnum() or c in "-_" else "_" for c in project_scope)[:40] or "global"
        return month_dir / f"{now.strftime('%Y-%m-%d')}-{safe_scope}.md"

    def _append_markdown(
        self,
        path: Path,
        entry_id: int,
        created_at: str,
        author_model: str,
        entry_type: str,
        title: str,
        content: str,
        tags: list[str],
        project_scope: str,
    ) -> None:
        is_new = not path.exists()
        lines: list[str] = []
        if is_new:
            lines.append(f"# AirTrain Model Diary ({project_scope})\n\n")
        tag_str = " ".join(f"`#{t}`" for t in tags) if tags else "`#untagged`"
        lines.extend(
            [
                f"## [{entry_type.upper()}] {title} (#{entry_id})\n",
                f"- **Time:** {created_at}\n",
                f"- **Author:** `{author_model}` | **Scope:** `{project_scope}` | **Tags:** {tag_str}\n\n",
                f"{content.strip()}\n\n---\n\n",
            ]
        )
        with path.open("a", encoding="utf-8") as f:
            f.writelines(lines)

    def write_entry(
        self,
        title: str,
        content: str,
        entry_type: DiaryEntryType = "reflection",
        author_model: str = "unknown",
        session_id: str = "",
        project_scope: str = "global",
        tags: list[str] | None = None,
        confidence: float = 0.85,
    ) -> dict[str, Any]:
        now = utc_now()
        clean_tags = [t.strip().lower() for t in (tags or []) if t.strip()]
        md_path = self._diary_markdown_path(project_scope)

        with self.store.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO diary_entries (
                    created_at, author_model, session_id, project_scope,
                    entry_type, title, content, tags_json, confidence,
                    resolved, resolution_notes, markdown_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)
                """,
                (
                    now,
                    author_model,
                    session_id,
                    project_scope,
                    entry_type,
                    title.strip(),
                    content.strip(),
                    json.dumps(clean_tags),
                    max(0.0, min(1.0, confidence)),
                    0 if entry_type == "curiosity" else 1,
                    str(md_path),
                ),
            )
            entry_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM diary_entries WHERE id = ?", (entry_id,)).fetchone()

        self._append_markdown(
            path=md_path,
            entry_id=entry_id,
            created_at=now,
            author_model=author_model,
            entry_type=entry_type,
            title=title.strip(),
            content=content.strip(),
            tags=clean_tags,
            project_scope=project_scope,
        )
        return self._row_to_dict(row)

    def list_entries(
        self,
        entry_type: str | None = None,
        project_scope: str | None = None,
        only_open_curiosities: bool = False,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if entry_type:
            clauses.append("entry_type = ?")
            params.append(entry_type)
        if project_scope:
            clauses.append("(project_scope = ? OR project_scope = 'global')")
            params.append(project_scope)
        if only_open_curiosities:
            clauses.append("entry_type = 'curiosity' AND resolved = 0")
        params.append(max(1, min(200, limit)))
        sql = f"SELECT * FROM diary_entries WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?"
        with self.store.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def search_entries(
        self,
        query: str,
        project_scope: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        fts = sanitize_fts_query(query)
        if not fts:
            return self.list_entries(project_scope=project_scope, limit=limit)
        with self.store.connect() as conn:
            if project_scope:
                rows = conn.execute(
                    """
                    SELECT d.*, bm25(diary_fts) AS rank
                    FROM diary_fts
                    JOIN diary_entries d ON d.id = diary_fts.rowid
                    WHERE diary_fts MATCH ? AND (d.project_scope = ? OR d.project_scope = 'global')
                    ORDER BY rank ASC, d.id DESC
                    LIMIT ?
                    """,
                    (fts, project_scope, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT d.*, bm25(diary_fts) AS rank
                    FROM diary_fts
                    JOIN diary_entries d ON d.id = diary_fts.rowid
                    WHERE diary_fts MATCH ?
                    ORDER BY rank ASC, d.id DESC
                    LIMIT ?
                    """,
                    (fts, limit),
                ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def resolve_curiosity(self, entry_id: int, resolution_notes: str) -> dict[str, Any]:
        with self.store.connect() as conn:
            conn.execute(
                "UPDATE diary_entries SET resolved = 1, resolution_notes = ? WHERE id = ?",
                (resolution_notes.strip(), entry_id),
            )
            row = conn.execute("SELECT * FROM diary_entries WHERE id = ?", (entry_id,)).fetchone()
            if row is None:
                raise ValueError(f"Diary entry #{entry_id} not found")
            return self._row_to_dict(row)

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json", "[]"))
        d["resolved"] = bool(d["resolved"])
        return d
