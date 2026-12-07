# AirTrainOS

**AirTrainOS — The Weightless Continual Learning, Living Diary, and Temporal Knowledge Operating Layer for Pre-Trained AI Models (Claude, Gemini, OpenAI, and Local Agents).**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Ready](https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-38bdf8.svg)](https://modelcontextprotocol.io/)
[![Local First](https://img.shields.io/badge/Storage-SQLite%20FTS5%20%2B%20Markdown-34d399.svg)](#architecture)

AirTrain trains and adapts **closed, pre-trained models like Anthropic Claude and Google Gemini without downloading weights or running local gradient backpropagation**. Instead of brittle one-off system prompts or static vector RAG, AirTrain compiles **versioned behavioral capsules**, maintains a **living model diary**, resolves **temporal knowledge updates**, and runs **autonomous research + Pareto-gated self-training cycles** behind a transparent multi-provider proxy and MCP server.

---

## Why AirTrain?

| Limitation of Pre-Trained Models | How AirTrain Solves It |
|---|---|
| **Weights cannot be downloaded or fine-tuned locally** | **Weightless Behavioral Training**: Evolves model-specific policy capsules (system strategies, ranked playbook rules, contrastive *"Win vs. Trap"* exemplars) via textual-gradient critique and Pareto regression gates. |
| **Static RAG returns outdated or conflicting facts** | **Temporal Knowledge Base of Updates**: Tracks `valid_from`, `valid_until`, `freshness_ttl_days`, and explicit `SUPERSEDES` edges so newer docs/releases cleanly replace stale knowledge and emit a live changelog. |
| **Agents suffer from session amnesia & zero autonomy** | **Living Model Diary**: Models freely record reflections, experiments, user preferences, and open `curiosity` questions (mirrored to human-readable Markdown under `~/.airtrain/vault/diary/`). |
| **Self-editing prompts can silently break old skills** | **Pareto Regression Gate & Instant Rollback**: Candidate mutations are evaluated against both failing traces and a stratified **Anchor Regression Suite** within strict token budgets before auto-promotion, with `airtrain rollback` checkpoints. |
| **Hard to wire into existing tools** | **Universal Stack**: Works simultaneously as a **Transparent API Proxy** (Anthropic, Gemini, OpenAI), an **MCP Server** (`stdio` + Streamable HTTP), a **CLI**, and a **Web Studio UI**. |

---

## Architecture

```text
Antigravity / Claude Code / OpenCode ──(MCP: stdio or /mcp-http)──┐
Any SDK (Anthropic / Gemini / OpenAI) ──(Transparent Proxy :8787)─┼─► Per-Request Context Compiler (<25ms)
                                                                  │     ├─ FTS5 BM25 + Vector + Utility + Freshness
                                                                  │     └─ Model-Native Packing (XML for Claude, MD for Gemini)
                                                                  ▼
                                                     Upstream Model API + Async Trace Logger
                                                                  ▲
Full Self-Directed Autonomy Daemon ───────────────────────────────┘
  ├─ Research Watcher: Wander CLI / GitHub Releases / RSS / HTTP ──► Temporal KB Updates + Resolves Diary Curiosities
  ├─ Dream Consolidator: Unconsolidated Traces ──► Playbook Rules + Win/Trap Exemplars + Dream Diary Log
  └─ Weightless Optimizer: Critic + Shadow Eval ──► Pareto Gate ──► Auto-Promote Capsule (with Rollback)
```

---

## Key Capabilities

- **Transparent Multi-Provider Proxy (`127.0.0.1:8787`)**:
  - `POST /v1/messages` (Anthropic Messages API, full SSE streaming)
  - `POST /v1beta/models/{model}:generateContent` & `:streamGenerateContent` (Google Gemini API)
  - `POST /v1/chat/completions` (OpenAI-compatible / OpenCode / OpenRouter / Ollama)
  - Built-in anti-loop isolation via `X-AirTrain-Internal: 1`.
- **Model Context Protocol (MCP) Server**:
  - `airtrain_recall_context` — Compile task-ready policy rules, active updates, and diary notes.
  - `airtrain_diary_write` / `airtrain_diary_read` — Give models freedom to journal reflections, curiosities, and experiments.
  - `airtrain_kb_assert` / `airtrain_kb_query` / `airtrain_kb_updates` — Assert verified facts with automatic supersession and changelog tracking.
  - `airtrain_record_outcome` — Report success, failure, or user corrections to drive utility attribution.
  - `airtrain_watchlist_add` / `airtrain_train_run` / `airtrain_status` — Manage autonomous monitoring and training runs.
- **Full Self-Directed Autonomy Daemon**:
  - Periodically polls watchlists and open Diary curiosities (using `wander` CLI or HTTP/GitHub Releases fallback).
  - Runs sleep/dream consolidation over recent traces to extract preventive rules and demote noisy negative-lift rules.
  - Runs scheduled behavioral training cycles capped by configurable daily token budgets (`max_daily_tokens`).
- **Web Studio (`/ui`)**:
  - Inspect model scorecards (`claude`, `gemini`, `openai`), diff capsule rules, trigger training runs, roll back versions in one click, browse the Model Diary, explore the Knowledge Base Changelog, and inspect live injected contexts.

---

## Quickstart

### 1. Install with `uv`

```bash
git clone https://github.com/ItzPhantomm/AirTrainOS.git
cd AirTrainOS
uv sync --python 3.13
uv run airtrain init
uv run airtrain doctor
```

### 2. Start Proxy + Web Studio + Autonomy Daemon

```bash
uv run airtrain serve
# Studio UI:  http://127.0.0.1:8787/ui
# MCP HTTP:   http://127.0.0.1:8787/mcp-http
```

Point any Anthropic, Gemini, or OpenAI client at the transparent proxy:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

### 3. Connect to Antigravity, Claude Code, or OpenCode via MCP

```bash
uv run airtrain connect
# Or apply automatically (creates .bak backups):
uv run airtrain connect --apply
```

---

## CLI Reference

```bash
airtrain init                              # Initialize ~/.airtrain DB, vault, and starter capsules
airtrain serve                             # Run Proxy + Web Studio + MCP HTTP + Autonomy Daemon
airtrain mcp                               # Start stdio MCP server
airtrain diary write "Title" "Notes..."    # Write reflection/curiosity/experiment to the Diary
airtrain diary list --curiosities          # List unresolved model curiosities
airtrain kb assert "Next.js" "cookies() is async in v15+"
airtrain kb updates                        # View temporal Knowledge Base changelog
airtrain watch add "MCP SDK" --query "modelcontextprotocol python sdk"
airtrain daemon run-once --job all         # Trigger research + dream + training cycles immediately
airtrain train claude                      # Run critic + shadow eval + Pareto promotion gate
airtrain eval gemini                       # Benchmark active Gemini capsule
airtrain rollback claude 1                 # Restore capsule version 1 instantly
```

---

## Development & Tests

```bash
uv sync --python 3.13 --extra dev
uv run pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
