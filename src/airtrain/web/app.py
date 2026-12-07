"""Unified FastAPI application hosting AirTrain Proxy, Web Studio, REST API, and MCP."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from airtrain.compiler.attribution import AttributionService
from airtrain.compiler.context_compiler import ContextCompiler
from airtrain.daemon.dreamer import DreamConsolidator
from airtrain.daemon.researcher import AutonomousResearcher
from airtrain.daemon.scheduler import AutonomyDaemon
from airtrain.db.store import AirTrainStore
from airtrain.mcp.server import build_mcp_server
from airtrain.memory.diary import DiaryService
from airtrain.memory.knowledge import KnowledgeService
from airtrain.proxy.server import create_proxy_router
from airtrain.trainer.optimizer import WeightlessOptimizer

STATIC_DIR = Path(__file__).parent / "static"


class DiaryCreateBody(BaseModel):
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    entry_type: Literal["reflection", "curiosity", "experiment", "preference", "dream", "training"] = "reflection"
    author_model: str = "human"
    project_scope: str = "global"
    tags: list[str] = Field(default_factory=list)


class KBCreateBody(BaseModel):
    subject: str = Field(..., min_length=1)
    claim_text: str = Field(..., min_length=1)
    predicate: str = "fact"
    scope: str = "global"
    source_url: str = ""
    freshness_ttl_days: int = 30


class WatchlistCreateBody(BaseModel):
    topic: str = Field(..., min_length=1)
    query: str = ""
    url: str = ""
    source_kind: Literal["wander", "github_release", "rss", "webpage"] = "wander"
    cadence_hours: int = 12


class OutcomeBody(BaseModel):
    outcome: Literal["success", "failure", "corrected"]
    feedback: str = ""


def create_app(
    store: AirTrainStore | None = None,
    enable_daemon: bool = True,
) -> FastAPI:
    st = store or AirTrainStore()
    diary = DiaryService(st)
    kb = KnowledgeService(st)
    attr = AttributionService(st)
    compiler = ContextCompiler(st, knowledge=kb, diary=diary, attribution=attr)
    researcher = AutonomousResearcher(st, knowledge=kb, diary=diary)
    dreamer = DreamConsolidator(st, diary=diary, attribution=attr)
    optimizer = WeightlessOptimizer(st, diary=diary, attribution=attr)
    daemon = AutonomyDaemon(st, researcher=researcher, dreamer=dreamer, optimizer=optimizer)

    mcp_server = build_mcp_server(st)
    mcp_app = mcp_server.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_daemon:
            daemon.start()
        try:
            async with mcp_server.session_manager.run():
                yield
        finally:
            if enable_daemon:
                daemon.stop()

    app = FastAPI(
        title="AirTrain",
        description="Weightless continual training, living diary, and temporal knowledge engine",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.include_router(create_proxy_router(st, compiler=compiler, attribution=attr))
    app.mount("/mcp-http", mcp_app)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/ui")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "autonomy_mode": st.settings.autonomy_mode, "stats": st.stats()}

    @app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
    async def studio_ui() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/overview")
    async def api_overview() -> dict[str, Any]:
        with st.connect() as conn:
            runs = [dict(r) for r in conn.execute("SELECT * FROM training_runs ORDER BY id DESC LIMIT 20").fetchall()]
            rules = [
                {k: v for k, v in dict(r).items() if k != "embedding_blob"}
                for r in conn.execute("SELECT * FROM playbook_rules ORDER BY wins DESC, id DESC LIMIT 30").fetchall()
            ]
        return {
            "stats": st.stats(),
            "capsules": st.list_capsules(),
            "training_runs": runs,
            "playbook_rules": rules,
            "autonomy_mode": st.settings.autonomy_mode,
        }

    @app.get("/api/diary")
    async def api_diary_list(
        q: str = "",
        entry_type: Optional[str] = None,
        only_open_curiosities: bool = False,
        limit: int = 40,
    ) -> dict[str, Any]:
        if q.strip():
            items = diary.search_entries(query=q, limit=limit)
        else:
            items = diary.list_entries(
                entry_type=entry_type or None,
                only_open_curiosities=only_open_curiosities,
                limit=limit,
            )
        return {"entries": items}

    @app.post("/api/diary")
    async def api_diary_create(body: DiaryCreateBody) -> dict[str, Any]:
        return diary.write_entry(
            title=body.title,
            content=body.content,
            entry_type=body.entry_type,
            author_model=body.author_model,
            project_scope=body.project_scope,
            tags=body.tags,
        )

    @app.get("/api/kb")
    async def api_kb_query(q: str = "", include_superseded: bool = False, limit: int = 30) -> dict[str, Any]:
        claims = await kb.query_claims(query=q, include_superseded=include_superseded, limit=limit)
        return {"claims": claims, "updates": kb.list_updates(limit=25)}

    @app.post("/api/kb")
    async def api_kb_assert(body: KBCreateBody) -> dict[str, Any]:
        return await kb.assert_claim(
            subject=body.subject,
            claim_text=body.claim_text,
            predicate=body.predicate,
            scope=body.scope,
            source_url=body.source_url,
            freshness_ttl_days=body.freshness_ttl_days,
        )

    @app.get("/api/watchlists")
    async def api_watchlists_list() -> dict[str, Any]:
        return {"watchlists": researcher.list_watchlists()}

    @app.post("/api/watchlists")
    async def api_watchlists_add(body: WatchlistCreateBody) -> dict[str, Any]:
        return researcher.add_watchlist(
            topic=body.topic,
            query=body.query,
            url=body.url,
            source_kind=body.source_kind,
            cadence_hours=body.cadence_hours,
        )

    @app.post("/api/train/{model_family}")
    async def api_train(model_family: str, dry_run: bool = False) -> dict[str, Any]:
        return await optimizer.train_model_family(model_family=model_family, dry_run=dry_run)

    @app.post("/api/capsules/{model_family}/rollback/{version}")
    async def api_rollback(model_family: str, version: int) -> dict[str, Any]:
        try:
            return st.rollback_capsule(model_family, version)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/traces")
    async def api_traces(limit: int = 30, outcome: Optional[str] = None) -> dict[str, Any]:
        return {"traces": attr.list_traces(limit=limit, outcome=outcome or None)}

    @app.post("/api/traces/{trace_id}/outcome")
    async def api_trace_outcome(trace_id: int, body: OutcomeBody) -> dict[str, Any]:
        try:
            return attr.record_outcome(trace_id, body.outcome, body.feedback)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/daemon/run/{job}")
    async def api_daemon_run(job: str = "all") -> dict[str, Any]:
        return await daemon.run_once(job=job)

    return app
