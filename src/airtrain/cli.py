"""Typer CLI for AirTrain."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from airtrain.config import AirTrainSettings
from airtrain.daemon.scheduler import AutonomyDaemon
from airtrain.db.store import AirTrainStore
from airtrain.mcp.server import build_mcp_server
from airtrain.memory.diary import DiaryService
from airtrain.memory.knowledge import KnowledgeService
from airtrain.trainer.evaluator import EvalHarness
from airtrain.trainer.optimizer import WeightlessOptimizer
from airtrain.web.app import create_app

app = typer.Typer(name="airtrain", help="Weightless continual training & living memory for Claude, Gemini, and OpenAI.")
diary_app = typer.Typer(help="Manage the model's living diary.")
kb_app = typer.Typer(help="Manage the temporal knowledge base of updates.")
watch_app = typer.Typer(help="Manage autonomous research watchlists.")
daemon_app = typer.Typer(help="Control autonomous research, dream, and training cycles.")

app.add_typer(diary_app, name="diary")
app.add_typer(kb_app, name="kb")
app.add_typer(watch_app, name="watch")
app.add_typer(daemon_app, name="daemon")

console = Console()


def _store() -> AirTrainStore:
    return AirTrainStore(AirTrainSettings())


@app.command()
def init() -> None:
    """Initialize ~/.airtrain database, Markdown vault, and starter model capsules."""
    st = _store()
    console.print(f"[green]Initialized AirTrain at[/green] {st.settings.home_dir}")
    console.print(f"Database: {st.settings.db_path}")
    console.print(f"Vault:    {st.settings.vault_dir}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8787, help="Bind port"),
    no_daemon: bool = typer.Option(False, help="Disable background autonomy scheduler"),
) -> None:
    """Start the AirTrain Proxy, Web Studio (/ui), MCP HTTP (/mcp-http), and Autonomy Daemon."""
    settings = AirTrainSettings(proxy_host=host, proxy_port=port)
    st = AirTrainStore(settings)
    fastapi_app = create_app(st, enable_daemon=not no_daemon)
    console.print(f"[bold cyan]AirTrain Studio & Proxy[/bold cyan] -> http://{host}:{port}/ui")
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command()
def mcp() -> None:
    """Run the AirTrain stdio MCP server (for Antigravity, Claude Code, OpenCode, Cursor)."""
    server = build_mcp_server(_store())
    server.run(transport="stdio")


@app.command()
def connect(
    target: str = typer.Option("all", help="antigravity | claude | opencode | all"),
    apply: bool = typer.Option(False, help="Write MCP entry into local config files (otherwise prints snippets)"),
) -> None:
    """Show or register AirTrain MCP & proxy integration for local AI harnesses."""
    airtrain_bin = shutil.which("airtrain") or f"{sys.executable} -m airtrain"
    entry = {"command": airtrain_bin, "args": ["mcp"]} if shutil.which("airtrain") else {
        "command": sys.executable,
        "args": ["-m", "airtrain", "mcp"],
    }
    console.print("[bold]MCP Server Entry:[/bold]")
    console.print_json(json.dumps({"airtrain": entry}, indent=2))
    console.print("\n[bold]Transparent Proxy Environment Exports:[/bold]")
    console.print("  export ANTHROPIC_BASE_URL=http://127.0.0.1:8787")
    console.print("  export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787")
    console.print("  export OPENAI_BASE_URL=http://127.0.0.1:8787/v1")

    if not apply:
        console.print("\n[dim]Pass --apply to register the MCP entry into detected harness configs.[/dim]")
        return

    targets: list[Path] = []
    if target in ("antigravity", "all"):
        p = Path("~/.gemini/antigravity-cli/mcp_config.json").expanduser()
        if p.parent.exists():
            targets.append(p)
    if target in ("claude", "all"):
        p = Path("~/.claude.json").expanduser()
        if p.exists():
            targets.append(p)

    for path in targets:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        backup = path.with_suffix(".json.bak")
        if path.exists():
            backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        if "mcpServers" in data or path.name == ".claude.json":
            data.setdefault("mcpServers", {})["airtrain"] = entry
        else:
            data["airtrain"] = entry
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        console.print(f"[green]Updated[/green] {path} (backup at {backup})")


@app.command()
def train(
    model_family: str = typer.Argument("claude", help="claude | gemini | openai | default"),
    dry_run: bool = typer.Option(False, help="Evaluate candidate without promoting"),
) -> None:
    """Run weightless behavioral training (critic + shadow mutation + Pareto gate)."""
    res = asyncio.run(WeightlessOptimizer(_store()).train_model_family(model_family, dry_run=dry_run))
    console.print_json(json.dumps(res, indent=2))


@app.command("eval")
def eval_cmd(
    model_family: str = typer.Argument("claude", help="claude | gemini | openai | default"),
) -> None:
    """Evaluate active behavioral capsule against anchor and target benchmark suites."""
    st = _store()
    cap = st.get_active_capsule(model_family)
    report = asyncio.run(EvalHarness(st).evaluate_capsule(model_family, cap))
    console.print(
        f"[bold]{model_family} v{report.capsule_version}[/bold] | "
        f"target={report.target_score} | anchor={report.anchor_score} | avg_tokens={report.avg_tokens}"
    )


@app.command()
def rollback(
    model_family: str = typer.Argument(..., help="Model family"),
    version: int = typer.Argument(..., help="Target version number"),
) -> None:
    """Roll back a model family's active policy capsule to a prior snapshot."""
    res = _store().rollback_capsule(model_family, version)
    console.print(f"[green]Rolled back {model_family} to v{res['version']}[/green]")


@diary_app.command("write")
def diary_write(
    title: str = typer.Argument(...),
    content: str = typer.Argument(...),
    entry_type: str = typer.Option("reflection", help="reflection|curiosity|experiment|preference|dream"),
    author: str = typer.Option("cli"),
    scope: str = typer.Option("global"),
) -> None:
    """Write a diary entry."""
    res = DiaryService(_store()).write_entry(
        title=title, content=content, entry_type=entry_type, author_model=author, project_scope=scope  # type: ignore[arg-type]
    )
    console.print_json(json.dumps(res, indent=2))


@diary_app.command("list")
def diary_list(curiosities: bool = typer.Option(False, help="Only open curiosities")) -> None:
    """List recent diary entries."""
    items = DiaryService(_store()).list_entries(only_open_curiosities=curiosities, limit=20)
    for it in items:
        console.print(f"[cyan]#{it['id']} [{it['entry_type']}][/cyan] {it['title']} — {it['content'][:120]}")


@kb_app.command("assert")
def kb_assert(
    subject: str = typer.Argument(...),
    claim_text: str = typer.Argument(...),
    predicate: str = typer.Option("fact"),
    scope: str = typer.Option("global"),
    source_url: str = typer.Option(""),
) -> None:
    """Assert a verified knowledge claim (auto-supersedes outdated claims)."""
    res = asyncio.run(
        KnowledgeService(_store()).assert_claim(
            subject=subject, claim_text=claim_text, predicate=predicate, scope=scope, source_url=source_url
        )
    )
    console.print_json(json.dumps(res, indent=2))


@kb_app.command("query")
def kb_query(query: str = typer.Argument(""), include_superseded: bool = typer.Option(False)) -> None:
    """Query active (or superseded) knowledge claims."""
    items = asyncio.run(KnowledgeService(_store()).query_claims(query=query, include_superseded=include_superseded))
    for c in items:
        console.print(f"[green]#{c['id']} [{c['status']}][/green] {c['subject']} ({c['predicate']}): {c['claim_text']}")


@kb_app.command("updates")
def kb_updates(limit: int = typer.Option(15)) -> None:
    """Show the Knowledge Base Changelog."""
    for u in KnowledgeService(_store()).list_updates(limit=limit):
        console.print(f"[yellow]{u['change_type']}[/yellow] {u['summary']} ({u['created_at']})")


@watch_app.command("add")
def watch_add(
    topic: str = typer.Argument(...),
    query: str = typer.Option(""),
    url: str = typer.Option(""),
    source_kind: str = typer.Option("wander"),
) -> None:
    """Add an autonomous research watchlist item."""
    from airtrain.daemon.researcher import AutonomousResearcher

    res = AutonomousResearcher(_store()).add_watchlist(topic=topic, query=query, url=url, source_kind=source_kind)
    console.print_json(json.dumps(res, indent=2))


@daemon_app.command("run-once")
def daemon_run_once(job: str = typer.Option("all", help="all | research | dream | train")) -> None:
    """Execute one autonomous daemon cycle immediately."""
    res = asyncio.run(AutonomyDaemon(_store()).run_once(job=job))
    console.print_json(json.dumps(res, indent=2))


@app.command()
def doctor() -> None:
    """Verify AirTrain environment, SQLite FTS5, wander CLI, and available AI drivers."""
    st = _store()
    table = Table(title="AirTrain Diagnostics")
    table.add_column("Check")
    table.add_column("Status")
    table.add_row("Home Directory", str(st.settings.home_dir))
    table.add_row("SQLite DB", str(st.settings.db_path))
    table.add_row("wander CLI", shutil.which("wander") or "not found (HTTP fallback active)")
    table.add_row("claude CLI", shutil.which("claude") or "not found")
    table.add_row("gemini CLI", shutil.which("gemini") or "not found")
    table.add_row("opencode CLI", shutil.which("opencode") or "not found")
    table.add_row("Autonomy Mode", st.settings.autonomy_mode)
    console.print(table)
    console.print("Stats:", st.stats())
