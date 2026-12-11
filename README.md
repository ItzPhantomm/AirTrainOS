<p align="center">
  <img src="assets/airtrainos-banner.svg" alt="AirTrainOS — Weightless Continual Learning, Living Model Diary, and Temporal Knowledge Engine" width="100%" />
</p>

<p align="center">
  <a href="https://itzphantomm.github.io/AirTrainOS/"><img src="https://img.shields.io/badge/Docs-AirTrainOS%20Landing-09090B?style=flat-square&labelColor=000000&color=FAFAFA" alt="AirTrainOS Landing Page" /></a>
  <a href="https://github.com/ItzPhantomm/AirTrainOS/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/Release-v0.2.0-09090B?style=flat-square&labelColor=000000&color=E4E4E7" alt="Release v0.2.0" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%20%7C%203.13-09090B?style=flat-square&labelColor=000000&color=A1A1AA" alt="Python 3.12+" /></a>
  <a href="https://modelcontextprotocol.io/"><img src="https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-09090B?style=flat-square&labelColor=000000&color=FAFAFA" alt="MCP Ready" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-09090B?style=flat-square&labelColor=000000&color=71717A" alt="MIT License" /></a>
</p>

**AirTrainOS** is a weightless continual learning, living model diary, and temporal knowledge operating layer for closed and open pre-trained AI models (**Anthropic Claude**, **Google Gemini**, **OpenAI**, and **local agents**).

Instead of downloading multi-gigabyte model weights or relying on brittle static prompts, AirTrainOS continuously adapts model behavior by compiling **versioned behavioral capsules**, recording cross-session reflections and open questions in a **living model diary**, resolving **temporal knowledge updates** with explicit supersession chains, and verifying improvements through a **Pareto regression gate**.

---

## Interactive Terminal Setup (MCP Auto-Connect)

Run the monochrome interactive setup wizard to auto-detect your installed AI harnesses, wire their native MCP configurations (with automatic `.bak` backups), and verify the live JSON-RPC MCP handshake:

```bash
git clone https://github.com/ItzPhantomm/AirTrainOS.git
cd AirTrainOS
uv sync --python 3.13
uv run airtrain setup
```

```text
┌  ▲ AirTrainOS  Interactive MCP & Autonomy Setup
│  Monochrome architecture · Weightless continual learning for pre-trained models
│
◇  Environment scan
│  Detected harnesses: Antigravity, Claude Code, OpenCode, Gemini CLI, Cursor, Codex CLI
│
◆  Select AI harnesses to connect via MCP
│  ❯ ● Antigravity (detected · ~/.gemini/antigravity-cli/mcp_config.json)
│    ● Claude Code (detected · ~/.claude.json)
│    ● OpenCode (detected · ~/.config/opencode/opencode.json)
│    ● Gemini CLI (detected · ~/.gemini/settings.json)
│    ● Cursor (detected · ~/.cursor/mcp.json)
│    ● Codex CLI (detected · ~/.codex/config.toml)
│
◇  Provisioning AirTrainOS
│  ✓  SQLite FTS5 & Vault initialized (~/.airtrain)
│  ✓  MCP stdio handshake verified (10 tools · 160 ms)
└  Ready. Launch Studio & Proxy: uv run airtrain serve (http://127.0.0.1:8787/ui)
```

---

## System Architecture

<p align="center">
  <img src="assets/airtrainos-architecture.svg" alt="AirTrainOS System Architecture" width="100%" />
</p>

| Subsystem | Role | Guarantee |
|---|---|---|
| **Behavioral Policy Capsules** | Model-specific preambles, ranked playbook rules, and contrastive *"Win vs. Trap"* exemplars per model family (`claude`, `gemini`, `openai`) | Shadow-evaluated before promotion; instant version rollback |
| **Pareto Regression Gate** | Critic diagnoses failures into textual gradients; candidate capsules must improve targets without regressing Anchor benchmarks or blowing token budgets | Zero silent regressions on existing skills |
| **Living Model Diary** | Models freely write `reflection`, `curiosity`, `experiment`, `preference`, and `dream` entries synced to SQLite `FTS5` + Markdown (`~/.airtrain/vault/diary/`) | Open curiosities become autonomous research tasks |
| **Temporal Knowledge Base** | Claims track `valid_from`, `valid_until`, `freshness_ttl_days`, and `SUPERSEDES` graph edges + `kb_updates` changelog | Newer releases cleanly replace stale documentation |
| **Per-Request Context Compiler** | Scores candidates in `<25ms` locally (`0.42 BM25 + 0.38 Cosine + 0.12 Freshness + 0.08 Utility`) and formats natively (`XML` for Claude, `Markdown` for Gemini) | Strict token ceiling (`max_injected_tokens`) |
| **Full Autonomy Daemon** | Polls watchlists & open curiosities (via `wander` CLI / GitHub Releases / HTTP), consolidates unconsolidated traces, and schedules training | Protected by `X-AirTrain-Internal: 1` loop guard & `max_daily_tokens` |

---

## Supported AI Harnesses & Formats

`airtrain setup` and `airtrain connect` natively read and write each harness's exact configuration schema (backing up existing files to `.bak` first):

| Harness | Config Path | Schema Format |
|---|---|---|
| **Antigravity** | `~/.gemini/antigravity-cli/mcp_config.json` | JSON `mcpServers` |
| **Claude Code** | `~/.claude.json` | JSON `mcpServers` |
| **OpenCode** | `~/.config/opencode/opencode.json` | JSON `mcp` (`type: local \| remote`) |
| **Gemini CLI** | `~/.gemini/settings.json` | JSON `mcpServers` |
| **Cursor** | `~/.cursor/mcp.json` | JSON `mcpServers` |
| **Codex CLI** | `~/.codex/config.toml` | TOML `[mcp_servers.airtrainos]` |
| **Windsurf** | `~/.codeium/windsurf/mcp_config.json` | JSON `mcpServers` |

---

## Transparent Multi-Provider Proxy & Web Studio

Start the unified FastAPI runtime (Proxy + Web Studio + Streamable HTTP MCP + Autonomy Daemon):

```bash
uv run airtrain serve
# Studio UI:   http://127.0.0.1:8787/ui
# MCP HTTP:    http://127.0.0.1:8787/mcp-http/mcp
# Health:      http://127.0.0.1:8787/health
```

Point any Anthropic, Google Gemini, or OpenAI client at the proxy with zero SDK changes:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

---

## MCP Tool Surface (`10` Tools)

| Tool | Purpose |
|---|---|
| `airtrain_recall_context` | Compile model-native behavioral rules, breaking KB updates, and diary notes for a task |
| `airtrain_diary_write` | Record a `reflection`, `curiosity`, `experiment`, or `preference` entry |
| `airtrain_diary_read` | Search past reflections or list unresolved curiosities |
| `airtrain_kb_assert` | Assert a verified claim; automatically supersedes older conflicting claims |
| `airtrain_kb_query` | Hybrid `FTS5` + vector + freshness query over active or historical claims |
| `airtrain_kb_updates` | Read the temporal Knowledge Base changelog (`added`, `superseded`, `updated`) |
| `airtrain_record_outcome` | Report `success`, `failure`, or `corrected` outcomes for utility attribution |
| `airtrain_watchlist_add` | Register topics, repositories, or URLs for autonomous monitoring |
| `airtrain_train_run` | Trigger shadow mutation + Pareto regression evaluation for a model family |
| `airtrain_status` | Inspect active capsule versions, DB counts, and daily autonomous token budget |

---

## CLI Reference

```bash
airtrain setup                             # Interactive monochrome wizard + MCP auto-connect
airtrain connect --apply                   # Auto-wire all detected harnesses and verify handshake
airtrain serve                             # Launch Proxy, Web Studio (/ui), MCP HTTP, and Daemon
airtrain mcp                               # Start stdio MCP server
airtrain doctor --verify-mcp --json        # Diagnostics and live JSON-RPC MCP check
airtrain diary write "Title" "Notes..."    # Write a reflection or curiosity
airtrain diary list --curiosities          # Inspect unresolved questions
airtrain kb assert "Next.js" "cookies() is async in v15+"
airtrain kb updates                        # Inspect recent supersession changelog
airtrain watch add "MCP SDK" --query "modelcontextprotocol python sdk"
airtrain daemon run-once --job all         # Execute research + dream + training immediately
airtrain train claude                      # Run critic + Pareto gate for Claude
airtrain eval gemini                       # Benchmark active Gemini capsule
airtrain rollback claude 1                 # Restore capsule v1 immediately
```

*(Both `airtrain` and `airtrainos` commands are installed by `pyproject.toml`.)*

---

## Configuration

Copy `.env.example` or set `AIRTRAIN_*` environment variables:

| Variable | Default | Description |
|---|---|---|
| `AIRTRAIN_HOME` | `~/.airtrain` | SQLite database, Markdown vault, and config directory |
| `AIRTRAIN_PROXY_HOST` | `127.0.0.1` | Bind address for proxy and Web Studio |
| `AIRTRAIN_PROXY_PORT` | `8787` | Port for proxy, Web Studio, and `/mcp-http` |
| `AIRTRAIN_AUTONOMY_MODE` | `full` | `full`, `guided`, or `off` |
| `AIRTRAIN_MAX_DAILY_TOKENS` | `250000` | Daily autonomous critic/eval token cap |
| `AIRTRAIN_MAX_INJECTED_TOKENS` | `1800` | Maximum compiled context injected per request |
| `AIRTRAIN_CRITIC_PROVIDER` | `auto` | `auto`, `anthropic`, `gemini`, `openai`, `cli_claude`, `cli_gemini`, `cli_opencode`, `heuristic` |
| `AIRTRAIN_EMBEDDING_BACKEND` | `tfidf` | `tfidf` (zero-download default), `gemini`, `openai`, or `fastembed` |

---

## Production Docker Deployment

```bash
docker compose up -d --build
# Studio & Proxy exposed at http://127.0.0.1:8787/ui with persistent volume `airtrain_data`
```

---

## Verification & Tests

```bash
uv sync --python 3.13 --extra dev
uv run pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
