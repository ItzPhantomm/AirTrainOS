# AirTrainOS Agent Workflow Rules

1. **Before non-trivial tasks:** Call `airtrain_recall_context` (or inspect compiled proxy context) to load active behavioral rules, breaking KB updates, and relevant diary entries.
2. **When encountering updated or breaking docs:** Call `airtrain_kb_assert` so older conflicting claims are marked `superseded` with a `SUPERSEDES` edge.
3. **When discovering nuances, pitfalls, or open hypotheses:** Write them via `airtrain_diary_write` (`reflection` or `curiosity`).
4. **After task completion or user correction:** Report `airtrain_record_outcome` (`success` / `failure` / `corrected`) so the Weightless Trainer attributes utility accurately.
