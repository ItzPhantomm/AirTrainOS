"""Typer CLI for AirTrainOS."""

from __future__ import annotations

import asyncio
import json
import shutil
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from airtrain.config import AirTrainSettings
from airtrain.daemon.scheduler import AutonomyDaemon
from airtrain.db.store import AirTrainStore
from airtrain.harness import connect_harness, detect_harnesses, verify_mcp_handshake
from airtrain.mcp.server import build_mcp_server
from airtrain.memory.diary import DiaryService
from airtrain.memory.knowledge import KnowledgeService
from airtrain.trainer.evaluator import EvalHarness
from airtrain.trainer.optimizer import WeightlessOptimizer
from airtrain.tui import run_interactive_setup
from airtrain.web.app import create_app

app = typer.Typer(
    name="airtrain",
    help="AirTrainOS: Weightless continual learning, living diary & temporal KB for Claude, Gemini, and OpenAI.",
)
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
    console.print(f"[bold white]Initialized AirTrainOS at[/bold white] {st.settings.home_dir}")
    console.print(f"Database: {st.settings.db_path}")
    console.print(f"Vault:    {st.settings.vault_dir}")


@app.command()
def setup(
    harnesses: Optional[str] = typer.Option(None, help="Comma-separated harness IDs (e.g. antigravity,claude,opencode)"),
    transport: Optional[str] = typer.Option(None, help="MCP transport: stdio | http"),
    autonomy: Optional[str] = typer.Option(None, help="Autonomy mode: full | guided | off"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Accept detected defaults without interactive prompts"),
    dry_run: bool = typer.Option(False, help="Preview without modifying harness config files"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
) -> None:
    """Launch the monochrome interactive setup wizard and connect harnesses via MCP."""
    harness_list = [h.strip() for h in harnesses.split(",") if h.strip()] if harnesses else None
    run_interactive_setup(
        harnesses_override=harness_list,
        transport_override=transport,
        autonomy_override=autonomy,
        yes=yes,
        json_output=json_output,
        dry_run=dry_run,
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8787, help="Bind port"),
    no_daemon: bool = typer.Option(False, help="Disable background autonomy scheduler"),
) -> None:
    """Start the AirTrainOS Proxy, Web Studio (/ui), MCP HTTP (/mcp-http), and Autonomy Daemon."""
    settings = AirTrainSettings(proxy_host=host, proxy_port=port)
    st = AirTrainStore(settings)
    fastapi_app = create_app(st, enable_daemon=not no_daemon)
    console.print(f"[bold white]▲ AirTrainOS Studio & Proxy[/bold white] -> http://{host}:{port}/ui")
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command()
def mcp() -> None:
    """Run the AirTrainOS stdio MCP server (for Antigravity, Claude Code, OpenCode, Cursor, Codex)."""
    server = build_mcp_server(_store())
    server.run(transport="stdio")


@app.command()
def connect(
    target: str = typer.Option("detected", help="detected | all | comma-separated IDs (antigravity,claude,opencode,gemini,cursor,codex,windsurf)"),
    transport: str = typer.Option("stdio", help="stdio | http"),
    apply: bool = typer.Option(False, help="Write MCP entry into target harness configs (otherwise previews)"),
    verify: bool = typer.Option(True, help="Verify live MCP stdio handshake"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
) -> None:
    """Detect installed AI harnesses and automatically wire AirTrainOS MCP configs."""
    all_harnesses = detect_harnesses()
    if target == "all":
        ids = [h.id for h in all_harnesses]
    elif target == "detected":
        ids = [h.id for h in all_harnesses if h.detected] or ["antigravity", "claude"]
    else:
        ids = [t.strip() for t in target.split(",") if t.strip()]

    results = [
        connect_harness(hid, transport=transport, dry_run=not apply)  # type: ignore[arg-type]
        for hid in ids
    ]
    handshake = asyncio.run(verify_mcp_handshake()) if verify else None

    payload = {
        "applied": apply,
        "transport": transport,
        "harnesses": results,
        "mcp_handshake": handshake,
        "proxy_env": {
            "ANTHROPIC_BASE_URL": "http://127.0.0.1:8787",
            "GOOGLE_GEMINI_BASE_URL": "http://127.0.0.1:8787",
            "OPENAI_BASE_URL": "http://127.0.0.1:8787/v1",
        },
    }
    if json_output:
        print(json.dumps(payload, indent=2))
        return

    for r in results:
        tag = "[white]✓ connected[/white]" if apply else "[dim]preview[/dim]"
        console.print(f"{tag}  [bold]{r['name']}[/bold] ({r['format']}) -> {r['config_path']}")
    if handshake:
        if handshake.get("ok"):
            console.print(f"[white]✓ MCP handshake verified[/white] ({handshake['tool_count']} tools, {handshake['latency_ms']} ms)")
        else:
            console.print(f"[dim]! MCP handshake failed: {handshake.get('error')}[/dim]")
    if not apply:
        console.print("\n[dim]Pass --apply (or run `airtrain setup`) to write configs with automatic .bak backups.[/dim]")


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
    console.print(f"[white]✓ Rolled back {model_family} to v{res['version']}[/white]")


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
        console.print(f"[white]#{it['id']} [{it['entry_type']}][/white] {it['title']} — {it['content'][:120]}")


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
        console.print(f"[white]#{c['id']} [{c['status']}][/white] {c['subject']} ({c['predicate']}): {c['claim_text']}")


@kb_app.command("updates")
def kb_updates(limit: int = typer.Option(15)) -> None:
    """Show the Knowledge Base Changelog."""
    for u in KnowledgeService(_store()).list_updates(limit=limit):
        console.print(f"[bold]{u['change_type']}[/bold] {u['summary']} ({u['created_at']})")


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
def doctor(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON diagnostics"),
    verify_mcp: bool = typer.Option(False, "--verify-mcp", help="Run live stdio MCP handshake check"),
) -> None:
    """Verify AirTrainOS environment, SQLite FTS5, harnesses, and available AI drivers."""
    st = _store()
    harnesses = [h.to_dict() for h in detect_harnesses()]
    handshake = asyncio.run(verify_mcp_handshake()) if verify_mcp else None

    if json_output:
        print(
            json.dumps(
                {
                    "home_dir": str(st.settings.home_dir),
                    "db_path": str(st.settings.db_path),
                    "autonomy_mode": st.settings.autonomy_mode,
                    "clis": {
                        "wander": shutil.which("wander"),
                        "claude": shutil.which("claude"),
                        "gemini": shutil.which("gemini"),
                        "opencode": shutil.which("opencode"),
                    },
                    "harnesses": harnesses,
                    "mcp_handshake": handshake,
                    "stats": st.stats(),
                },
                indent=2,
            )
        )
        return

    table = Table(title="▲ AirTrainOS Diagnostics", border_style="bright_black")
    table.add_column("Check", style="bold white")
    table.add_column("Status", style="white")
    table.add_row("Home Directory", str(st.settings.home_dir))
    table.add_row("SQLite DB", str(st.settings.db_path))
    table.add_row("wander CLI", shutil.which("wander") or "not found (HTTP fallback active)")
    table.add_row("claude CLI", shutil.which("claude") or "not found")
    table.add_row("gemini CLI", shutil.which("gemini") or "not found")
    table.add_row("opencode CLI", shutil.which("opencode") or "not found")
    table.add_row("Autonomy Mode", st.settings.autonomy_mode)
    for h in harnesses:
        if h["detected"] or h["connected"]:
            state = f"connected ({h['transport_detected']})" if h["connected"] else "detected (not connected)"
            table.add_row(f"Harness · {h['name']}", state)
    if handshake:
        table.add_row(
            "MCP Handshake",
            f"ok ({handshake['tool_count']} tools, {handshake['latency_ms']} ms)" if handshake.get("ok") else str(handshake.get("error")),
        )
    console.print(table)
    console.print("Stats:", st.stats())
