"""Per-Request Context Compiler for AirTrain."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from airtrain.compiler.attribution import AttributionService
from airtrain.db.store import AirTrainStore
from airtrain.memory.diary import DiaryService
from airtrain.memory.knowledge import KnowledgeService


def detect_model_family(model_name: str, provider_hint: str = "") -> str:
    """Normalize provider/model identifier into a canonical behavioral family."""
    combined = f"{provider_hint} {model_name}".lower()
    if "claude" in combined or "anthropic" in combined:
        return "claude"
    if "gemini" in combined or "google" in combined:
        return "gemini"
    if "gpt" in combined or "openai" in combined or "o1" in combined or "o3" in combined or "o4" in combined:
        return "openai"
    return "default"


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimator (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4) if text else 0


@dataclass
class CompiledContext:
    """Compiled runtime policy + temporal updates + diary package."""

    text: str
    model_family: str
    capsule_version: int
    kb_ids: list[int] = field(default_factory=list)
    rule_ids: list[int] = field(default_factory=list)
    diary_ids: list[int] = field(default_factory=list)
    token_estimate: int = 0


class ContextCompiler:
    """Builds compact, model-native, conflict-free context for every request."""

    def __init__(
        self,
        store: AirTrainStore,
        knowledge: KnowledgeService | None = None,
        diary: DiaryService | None = None,
        attribution: AttributionService | None = None,
    ) -> None:
        self.store = store
        self.knowledge = knowledge or KnowledgeService(store)
        self.diary = diary or DiaryService(store)
        self.attribution = attribution or AttributionService(store)

    async def compile(
        self,
        query: str,
        model_name: str = "",
        provider_hint: str = "",
        project_scope: str = "global",
        max_tokens: int | None = None,
        capsule_override: dict[str, Any] | None = None,
    ) -> CompiledContext:
        family = detect_model_family(model_name, provider_hint)
        budget = max_tokens or self.store.settings.max_injected_tokens
        capsule = capsule_override or self.store.get_active_capsule(family)

        kb_claims = await self.knowledge.query_claims(query=query, scope=project_scope, limit=6)
        recent_updates = self.knowledge.list_updates(limit=4)
        playbook_rules = await self.attribution.query_playbook_rules(
            query=query, model_family=family, scope=project_scope, limit=5
        )
        diary_notes = self.diary.search_entries(query=query, project_scope=project_scope, limit=3)

        kb_ids = [c["id"] for c in kb_claims]
        rule_ids = [r["id"] for r in playbook_rules]
        diary_ids = [d["id"] for d in diary_notes]

        rendered = self._render_for_family(
            family=family,
            capsule=capsule,
            kb_claims=kb_claims,
            recent_updates=recent_updates,
            playbook_rules=playbook_rules,
            diary_notes=diary_notes,
            max_tokens=budget,
        )
        return CompiledContext(
            text=rendered,
            model_family=family,
            capsule_version=int(capsule.get("version", 1)),
            kb_ids=kb_ids,
            rule_ids=rule_ids,
            diary_ids=diary_ids,
            token_estimate=estimate_tokens(rendered),
        )

    def _render_for_family(
        self,
        family: str,
        capsule: dict[str, Any],
        kb_claims: list[dict[str, Any]],
        recent_updates: list[dict[str, Any]],
        playbook_rules: list[dict[str, Any]],
        diary_notes: list[dict[str, Any]],
        max_tokens: int,
    ) -> str:
        preamble = capsule.get("system_preamble", "")
        capsule_rules: list[str] = list(capsule.get("rules", []))
        exemplars: list[dict[str, Any]] = list(capsule.get("exemplars", []))[:2]

        if family == "claude":
            sections = [
                f"<airtrain_policy family=\"claude\" version=\"{capsule.get('version', 1)}\">\n{preamble}\n"
                + "\n".join(f"- {r}" for r in capsule_rules)
                + "\n</airtrain_policy>"
            ]
            if recent_updates:
                sections.append(
                    "<airtrain_updates>\n"
                    + "\n".join(f"- [{u['change_type']}] {u['summary']}" for u in recent_updates)
                    + "\n</airtrain_updates>"
                )
            if kb_claims:
                sections.append(
                    "<airtrain_knowledge>\n"
                    + "\n".join(
                        f"- ({c['subject']} | {c['predicate']} | verified {c['verified_at'][:10]}): {c['claim_text']}"
                        for c in kb_claims
                    )
                    + "\n</airtrain_knowledge>"
                )
            if playbook_rules:
                sections.append(
                    "<airtrain_playbook>\n"
                    + "\n".join(
                        f"- When [{r['trigger_pattern']}]: {r['instruction']}"
                        + (f" (Avoid: {r['anti_pattern']})" if r["anti_pattern"] else "")
                        for r in playbook_rules
                    )
                    + "\n</airtrain_playbook>"
                )
            if exemplars:
                sections.append(
                    "<airtrain_exemplars>\n"
                    + "\n".join(
                        f"- Task: {ex.get('task', '')} | Win: {ex.get('win', '')} | Trap: {ex.get('trap', '')}"
                        for ex in exemplars
                    )
                    + "\n</airtrain_exemplars>"
                )
            if diary_notes:
                sections.append(
                    "<airtrain_diary>\n"
                    + "\n".join(
                        f"- [{d['entry_type']}] {d['title']}: {d['content'][:220]}"
                        for d in diary_notes
                    )
                    + "\n</airtrain_diary>"
                )
        else:
            sections = [
                f"### AirTrain Compiled Policy ({family} v{capsule.get('version', 1)})\n{preamble}\n"
                + "\n".join(f"- {r}" for r in capsule_rules)
            ]
            if recent_updates:
                sections.append(
                    "### Knowledge Base Changelog (Latest Updates)\n"
                    + "\n".join(f"- **{u['change_type']}**: {u['summary']}" for u in recent_updates)
                )
            if kb_claims:
                sections.append(
                    "### Verified Active Knowledge\n"
                    + "\n".join(
                        f"- **{c['subject']}** ({c['predicate']}, {c['verified_at'][:10]}): {c['claim_text']}"
                        for c in kb_claims
                    )
                )
            if playbook_rules:
                sections.append(
                    "### Learned Playbook Rules\n"
                    + "\n".join(
                        f"- **{r['trigger_pattern']}** -> {r['instruction']}"
                        + (f" *(Avoid: {r['anti_pattern']})*" if r["anti_pattern"] else "")
                        for r in playbook_rules
                    )
                )
            if exemplars:
                sections.append(
                    "### Contrastive Lessons (Win vs Trap)\n"
                    + "\n".join(
                        f"- **Task**: {ex.get('task', '')} | **Win**: {ex.get('win', '')} | **Trap**: {ex.get('trap', '')}"
                        for ex in exemplars
                    )
                )
            if diary_notes:
                sections.append(
                    "### Relevant Model Diary Notes\n"
                    + "\n".join(
                        f"- [{d['entry_type']}] **{d['title']}**: {d['content'][:220]}"
                        for d in diary_notes
                    )
                )

        # Pack sections greedily within token budget
        packed: list[str] = []
        used = 0
        for sec in sections:
            cost = estimate_tokens(sec)
            if used + cost <= max_tokens:
                packed.append(sec)
                used += cost
            elif not packed:
                char_cap = max(200, max_tokens * 4)
                packed.append(sec[:char_cap])
                break
        return "\n\n".join(packed)
