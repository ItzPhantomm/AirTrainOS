# AirTrainOS Agent Brief

AirTrainOS is a weightless continual learning, living model diary, and temporal knowledge engine for pre-trained models (Claude, Gemini, OpenAI, and local agents).

- **MCP Tools:** Expose `airtrain_recall_context`, `airtrain_diary_write`, `airtrain_diary_read`, `airtrain_kb_assert`, `airtrain_kb_query`, `airtrain_kb_updates`, `airtrain_record_outcome`, `airtrain_watchlist_add`, `airtrain_train_run`, and `airtrain_status`.
- **CLI Commands:** `airtrain setup` (interactive harness connector), `airtrain serve` (Proxy + Studio + MCP HTTP + Autonomy Daemon), `airtrain connect`, `airtrain doctor --json`, `airtrain train`, `airtrain eval`, `airtrain rollback`.
- **Transparent Proxy:** Intercepts `/v1/messages` (Anthropic), `/v1beta/models/*` (Gemini), and `/v1/chat/completions` (OpenAI). Internal critic calls attach `X-AirTrain-Internal: 1` to avoid loops.
