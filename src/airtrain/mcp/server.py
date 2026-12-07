"""Model Context Protocol (MCP) server for AirTrain."""

from __future__ import annotations

import json
from typing import Literal, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field

from airtrain.compiler.attribution import AttributionService
from airtrain.compiler.context_compiler import ContextCompiler, detect_model_family
from airtrain.daemon.researcher import AutonomousResearcher
from airtrain.db.store import AirTrainStore
from airtrain.memory.diary import DiaryService
from airtrain.memory.knowledge import KnowledgeService
from airtrain.trainer.optimizer import WeightlessOptimizer


class RecallInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(..., min_length=1, description="Task or question to compile memory for")
    model_name: str = Field(default="claude", description="Target model or family (claude, gemini, openai)")
    project_scope: str = Field(default="global", description="Project identifier or 'global'")
    max_tokens: Optional[int] = Field(default=None, ge=150, le=8000)


class DiaryWriteInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=12000)
    entry_type: Literal["reflection", "curiosity", "experiment", "preference", "dream", "training"] = "reflection"
    author_model: str = Field(default="agent")
    project_scope: str = Field(default="global")
    tags: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class DiaryReadInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(default="")
    entry_type: Optional[str] = Field(default=None)
    project_scope: Optional[str] = Field(default=None)
    only_open_curiosities: bool = Field(default=False)
    limit: int = Field(default=15, ge=1, le=100)


class KBAssertInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    subject: str = Field(..., min_length=1, max_length=160)
    claim_text: str = Field(..., min_length=1, max_length=4000)
    predicate: str = Field(default="fact")
    scope: str = Field(default="global")
    source_type: str = Field(default="agent_verified")
    source_url: str = Field(default="")
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    freshness_ttl_days: int = Field(default=30, ge=1, le=3650)


class KBQueryInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(default="")
    scope: Optional[str] = Field(default=None)
    include_superseded: bool = Field(default=False)
    limit: int = Field(default=12, ge=1, le=100)


class OutcomeInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    trace_id: Optional[int] = Field(default=None)
    outcome: Literal["success", "failure", "corrected"]
    feedback: str = Field(default="")
    task_summary: str = Field(default="")
    model_name: str = Field(default="claude")
    project_scope: str = Field(default="global")


class WatchlistInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    topic: str = Field(..., min_length=1, max_length=200)
    query: str = Field(default="")
    url: str = Field(default="")
    source_kind: Literal["wander", "github_release", "rss", "webpage"] = "wander"
    scope: str = Field(default="global")
    cadence_hours: int = Field(default=12, ge=1, le=720)


class TrainInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    model_family: Literal["claude", "gemini", "openai", "default"] = "claude"
    dry_run: bool = Field(default=False)


def build_mcp_server(store: AirTrainStore | None = None) -> FastMCP:
    """Construct the AirTrain FastMCP server wired to the provided store."""
    st = store or AirTrainStore()
    diary = DiaryService(st)
    kb = KnowledgeService(st)
    attr = AttributionService(st)
    compiler = ContextCompiler(st, knowledge=kb, diary=diary, attribution=attr)
    researcher = AutonomousResearcher(st, knowledge=kb, diary=diary)
    optimizer = WeightlessOptimizer(st, diary=diary, attribution=attr)

    mcp = FastMCP("airtrain_mcp")

    @mcp.tool(
        name="airtrain_recall_context",
        annotations={"title": "Compile AirTrain Context", "readOnlyHint": True, "idempotentHint": True},
    )
    async def airtrain_recall_context(params: RecallInput) -> str:
        """Compile model-native policy rules, active KB updates, and diary notes for a task."""
        compiled = await compiler.compile(
            query=params.query,
            model_name=params.model_name,
            project_scope=params.project_scope,
            max_tokens=params.max_tokens,
        )
        return json.dumps(
            {
                "model_family": compiled.model_family,
                "capsule_version": compiled.capsule_version,
                "token_estimate": compiled.token_estimate,
                "kb_ids": compiled.kb_ids,
                "rule_ids": compiled.rule_ids,
                "diary_ids": compiled.diary_ids,
                "compiled_text": compiled.text,
            },
            indent=2,
        )

    @mcp.tool(
        name="airtrain_diary_write",
        annotations={"title": "Write Model Diary Entry", "readOnlyHint": False, "destructiveHint": False},
    )
    async def airtrain_diary_write(params: DiaryWriteInput) -> str:
        """Write a reflection, curiosity, experiment, or preference to the model's persistent Diary."""
        entry = diary.write_entry(
            title=params.title,
            content=params.content,
            entry_type=params.entry_type,
            author_model=params.author_model,
            project_scope=params.project_scope,
            tags=params.tags,
            confidence=params.confidence,
        )
        return json.dumps(entry, indent=2)

    @mcp.tool(
        name="airtrain_diary_read",
        annotations={"title": "Search or List Model Diary", "readOnlyHint": True, "idempotentHint": True},
    )
    async def airtrain_diary_read(params: DiaryReadInput) -> str:
        """Search or list entries from the model's Diary (including open curiosities)."""
        if params.query and not params.only_open_curiosities and not params.entry_type:
            items = diary.search_entries(query=params.query, project_scope=params.project_scope, limit=params.limit)
        else:
            items = diary.list_entries(
                entry_type=params.entry_type,
                project_scope=params.project_scope,
                only_open_curiosities=params.only_open_curiosities,
                limit=params.limit,
            )
        return json.dumps({"count": len(items), "entries": items}, indent=2)

    @mcp.tool(
        name="airtrain_kb_assert",
        annotations={"title": "Assert Temporal Knowledge Claim", "readOnlyHint": False, "destructiveHint": False},
    )
    async def airtrain_kb_assert(params: KBAssertInput) -> str:
        """Assert a verified knowledge claim; automatically supersedes older conflicting claims."""
        res = await kb.assert_claim(
            subject=params.subject,
            claim_text=params.claim_text,
            predicate=params.predicate,
            scope=params.scope,
            source_type=params.source_type,
            source_url=params.source_url,
            confidence=params.confidence,
            freshness_ttl_days=params.freshness_ttl_days,
        )
        return json.dumps(res, indent=2)

    @mcp.tool(
        name="airtrain_kb_query",
        annotations={"title": "Query Temporal Knowledge Base", "readOnlyHint": True, "idempotentHint": True},
    )
    async def airtrain_kb_query(params: KBQueryInput) -> str:
        """Search active (or historical) temporal claims using hybrid FTS5 + vector + freshness scoring."""
        claims = await kb.query_claims(
            query=params.query,
            scope=params.scope,
            include_superseded=params.include_superseded,
            limit=params.limit,
        )
        return json.dumps({"count": len(claims), "claims": claims}, indent=2)

    @mcp.tool(
        name="airtrain_kb_updates",
        annotations={"title": "List Knowledge Base Changelog", "readOnlyHint": True, "idempotentHint": True},
    )
    async def airtrain_kb_updates(limit: int = 20) -> str:
        """Return recent additions, updates, and supersessions in the Knowledge Base."""
        updates = kb.list_updates(limit=limit)
        return json.dumps({"count": len(updates), "updates": updates}, indent=2)

    @mcp.tool(
        name="airtrain_record_outcome",
        annotations={"title": "Record Task Outcome Signal", "readOnlyHint": False, "destructiveHint": False},
    )
    async def airtrain_record_outcome(params: OutcomeInput) -> str:
        """Record success/failure/correction to drive utility attribution and weightless training."""
        if params.trace_id is not None:
            res = attr.record_outcome(params.trace_id, params.outcome, params.feedback)
            return json.dumps(res, indent=2)
        tid = attr.log_trace(
            provider="mcp",
            model=params.model_name,
            model_family=detect_model_family(params.model_name),
            request_summary=params.task_summary or "MCP reported task",
            project_scope=params.project_scope,
            outcome=params.outcome,
            feedback_text=params.feedback,
        )
        return json.dumps({"trace_id": tid, "outcome": params.outcome}, indent=2)

    @mcp.tool(
        name="airtrain_watchlist_add",
        annotations={"title": "Add Autonomous Research Watchlist", "readOnlyHint": False},
    )
    async def airtrain_watchlist_add(params: WatchlistInput) -> str:
        """Register a library, topic, repo, or URL for autonomous freshness monitoring."""
        item = researcher.add_watchlist(
            topic=params.topic,
            query=params.query,
            url=params.url,
            source_kind=params.source_kind,
            scope=params.scope,
            cadence_hours=params.cadence_hours,
        )
        return json.dumps(item, indent=2)

    @mcp.tool(
        name="airtrain_train_run",
        annotations={"title": "Run Weightless Behavioral Training", "readOnlyHint": False},
    )
    async def airtrain_train_run(params: TrainInput) -> str:
        """Run critic + shadow mutation + Pareto regression gate for a target model family."""
        res = await optimizer.train_model_family(model_family=params.model_family, dry_run=params.dry_run)
        return json.dumps(res, indent=2)

    @mcp.tool(
        name="airtrain_status",
        annotations={"title": "Get AirTrain Engine Status", "readOnlyHint": True, "idempotentHint": True},
    )
    async def airtrain_status() -> str:
        """Return active policy capsule versions, memory/diary counts, and daily budget usage."""
        capsules = {f: st.get_active_capsule(f) for f in ("claude", "gemini", "openai", "default")}
        return json.dumps({"stats": st.stats(), "active_capsules": capsules}, indent=2)

    return mcp


def main() -> None:
    mcp = build_mcp_server()
    mcp.run(transport="stdio")
