"""Sleep/Dream consolidation loop for AirTrain."""

from __future__ import annotations

import json
from typing import Any

from airtrain.compiler.attribution import AttributionService
from airtrain.db.store import AirTrainStore, utc_now
from airtrain.memory.diary import DiaryService


class DreamConsolidator:
    """Consolidates unconsolidated interaction traces into rules and Dream diary reflections."""

    def __init__(
        self,
        store: AirTrainStore,
        diary: DiaryService | None = None,
        attribution: AttributionService | None = None,
    ) -> None:
        self.store = store
        self.diary = diary or DiaryService(store)
        self.attribution = attribution or AttributionService(store)

    async def run_cycle(self) -> dict[str, Any]:
        with self.store.connect() as conn:
            traces = conn.execute(
                """
                SELECT * FROM traces
                WHERE consolidated = 0
                ORDER BY id ASC LIMIT 30
                """
            ).fetchall()

        if not traces:
            return {"traces_consolidated": 0, "rules_added": 0, "rules_demoted": 0}

        rules_added = 0
        trace_ids: list[int] = []
        highlights: list[str] = []

        for t in traces:
            trace_ids.append(t["id"])
            if t["outcome"] in ("failure", "corrected") and t["feedback_text"]:
                await self.attribution.add_playbook_rule(
                    trigger_pattern=t["task_type"] or "general",
                    instruction=f"Follow correction: {t['feedback_text'][:180]}",
                    anti_pattern=t["response_summary"][:120],
                    model_family=t["model_family"] or "default",
                    scope=t["project_scope"] or "global",
                    source_trace_id=t["id"],
                )
                rules_added += 1
                highlights.append(f"Learned from trace #{t['id']} ({t['model_family']}): {t['feedback_text'][:120]}")
            elif t["outcome"] == "success":
                highlights.append(f"Confirmed working pattern on trace #{t['id']} ({t['task_type']})")

        # Demote rules with consistently negative lift
        now = utc_now()
        with self.store.connect() as conn:
            cur_demote = conn.execute(
                """
                UPDATE playbook_rules
                SET status = 'demoted', updated_at = ?
                WHERE status = 'active' AND impressions >= 5 AND losses > (wins * 2)
                """,
                (now,),
            )
            rules_demoted = cur_demote.rowcount
            placeholders = ",".join("?" for _ in trace_ids)
            conn.execute(
                f"UPDATE traces SET consolidated = 1 WHERE id IN ({placeholders})",
                trace_ids,
            )

        summary_body = (
            f"Consolidated {len(trace_ids)} traces; added {rules_added} preventive rules, "
            f"demoted {rules_demoted} noisy rules.\n"
            + "\n".join(f"- {h}" for h in highlights[:8])
        )
        self.diary.write_entry(
            title=f"Dream Consolidation ({len(trace_ids)} traces)",
            content=summary_body,
            entry_type="dream",
            author_model="airtrain-dreamer",
            project_scope="global",
            tags=["dream", "consolidation"],
        )

        return {
            "traces_consolidated": len(trace_ids),
            "rules_added": rules_added,
            "rules_demoted": rules_demoted,
        }
