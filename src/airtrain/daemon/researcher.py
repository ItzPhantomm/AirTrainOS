"""Autonomous web/docs researcher for keeping AirTrain's Knowledge Base fresh."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from typing import Any, Awaitable, Callable

import httpx

from airtrain.db.store import AirTrainStore, utc_now
from airtrain.memory.diary import DiaryService
from airtrain.memory.knowledge import KnowledgeService
from airtrain.trainer.llm_driver import LLMDriver

FetchFunc = Callable[[str, str, str], Awaitable[dict[str, Any]]]


class AutonomousResearcher:
    """Fetches updates for watchlists and resolves open Diary curiosities."""

    def __init__(
        self,
        store: AirTrainStore,
        knowledge: KnowledgeService | None = None,
        diary: DiaryService | None = None,
        driver: LLMDriver | None = None,
        custom_fetcher: FetchFunc | None = None,
    ) -> None:
        self.store = store
        self.knowledge = knowledge or KnowledgeService(store)
        self.diary = diary or DiaryService(store)
        self.driver = driver or LLMDriver(store)
        self.custom_fetcher = custom_fetcher

    def add_watchlist(
        self,
        topic: str,
        query: str = "",
        url: str = "",
        source_kind: str = "wander",
        scope: str = "global",
        cadence_hours: int = 12,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.store.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO watchlists (topic, query, url, source_kind, scope, cadence_hours, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (topic.strip(), (query or topic).strip(), url.strip(), source_kind, scope, max(1, cadence_hours), now),
            )
            row = conn.execute("SELECT * FROM watchlists WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return dict(row)

    def list_watchlists(self) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute("SELECT * FROM watchlists ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    async def run_cycle(self) -> dict[str, Any]:
        limit = self.store.settings.max_research_jobs_per_cycle
        budget = self.store.get_budget_today()
        if budget["tokens_used"] >= self.store.settings.max_daily_tokens:
            return {"skipped": "daily token budget reached", "watchlists_checked": 0, "curiosities_resolved": 0}

        watchlists_checked = 0
        curiosities_resolved = 0
        updates_added: list[dict[str, Any]] = []

        with self.store.connect() as conn:
            due_watches = conn.execute(
                """
                SELECT * FROM watchlists
                WHERE enabled = 1
                ORDER BY COALESCE(last_checked_at, '') ASC, id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        for w in due_watches:
            raw = await self._fetch_source(w["source_kind"], w["query"] or w["topic"], w["url"])
            if raw.get("content"):
                claim_text = await self._distill_claim(w["topic"], raw["content"])
                res = await self.knowledge.assert_claim(
                    subject=w["topic"],
                    predicate="latest_update",
                    claim_text=claim_text,
                    scope=w["scope"],
                    source_type=f"daemon_{w['source_kind']}",
                    source_url=raw.get("url", w["url"]),
                    confidence=0.82,
                )
                updates_added.append(res)
                with self.store.connect() as conn:
                    conn.execute(
                        "UPDATE watchlists SET last_checked_at = ?, last_digest = ? WHERE id = ?",
                        (utc_now(), claim_text[:300], w["id"]),
                    )
                watchlists_checked += 1

        open_curiosities = self.diary.list_entries(only_open_curiosities=True, limit=max(1, limit - watchlists_checked + 2))
        for cur in open_curiosities[:limit]:
            query = f"{cur['title']} {cur['content'][:160]}".strip()
            raw = await self._fetch_source("wander", query, "")
            if raw.get("content"):
                answer = await self._distill_claim(cur["title"], raw["content"])
                res = await self.knowledge.assert_claim(
                    subject=cur["title"],
                    predicate="curiosity_resolution",
                    claim_text=answer,
                    scope=cur["project_scope"],
                    source_type="daemon_curiosity",
                    source_url=raw.get("url", ""),
                    confidence=0.80,
                )
                self.diary.resolve_curiosity(cur["id"], f"{answer} (Source: {raw.get('url', 'wander')})")
                updates_added.append(res)
                curiosities_resolved += 1

        self.store.add_budget_usage(research_runs=1)
        return {
            "watchlists_checked": watchlists_checked,
            "curiosities_resolved": curiosities_resolved,
            "claims_updated": len(updates_added),
        }

    async def _fetch_source(self, source_kind: str, query: str, url: str) -> dict[str, Any]:
        if self.custom_fetcher is not None:
            return await self.custom_fetcher(source_kind, query, url)

        if source_kind == "wander" and shutil.which("wander"):
            proc = await asyncio.create_subprocess_exec(
                "wander",
                "search",
                "--json",
                "-l",
                "4",
                query[:200],
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=25.0)
                if proc.returncode == 0:
                    text = stdout.decode("utf-8", errors="ignore").strip()
                    try:
                        data = json.loads(text)
                        results = data.get("results", data) if isinstance(data, dict) else data
                        if isinstance(results, list) and results:
                            snippets = [
                                f"{r.get('title', '')}: {r.get('snippet', r.get('description', ''))} ({r.get('url', '')})"
                                for r in results[:4]
                            ]
                            return {
                                "content": "\n".join(snippets),
                                "url": results[0].get("url", ""),
                            }
                    except Exception:
                        if text:
                            return {"content": text[:2000], "url": ""}
            except asyncio.TimeoutError:
                proc.kill()

        if url:
            try:
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                    if source_kind == "github_release" and "github.com/" in url:
                        m = re.search(r"github\.com/([^/]+/[^/]+)", url)
                        if m:
                            api_url = f"https://api.github.com/repos/{m.group(1).rstrip('/')}/releases/latest"
                            r = await client.get(api_url, headers={"Accept": "application/vnd.github+json"})
                            r.raise_for_status()
                            d = r.json()
                            return {
                                "content": f"Release {d.get('tag_name', '')}: {d.get('name', '')}\n{str(d.get('body', ''))[:1500]}",
                                "url": d.get("html_url", url),
                            }
                    r = await client.get(url)
                    r.raise_for_status()
                    clean = re.sub(r"<[^>]+>", " ", r.text)
                    clean = re.sub(r"\s+", " ", clean).strip()
                    return {"content": clean[:2500], "url": url}
            except Exception:
                return {"content": "", "url": url}

        return {"content": "", "url": ""}

    async def _distill_claim(self, topic: str, raw_content: str) -> str:
        prompt = (
            f"Distill the single most important verified, up-to-date technical claim about '{topic}' "
            f"from these notes in 1-2 concise sentences:\n\n{raw_content[:2000]}"
        )
        resp = await self.driver.complete(
            prompt=prompt,
            system="Summarize factual updates concisely. Do not invent facts not in the snippet.",
        )
        if resp.provider == "heuristic":
            first_line = " ".join(raw_content.split())[:260]
            return first_line
        return resp.text.strip()[:400]
