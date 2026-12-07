"""Weightless behavioral optimizer with textual critic and Pareto regression gate."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from airtrain.compiler.attribution import AttributionService
from airtrain.db.store import AirTrainStore, utc_now
from airtrain.memory.diary import DiaryService
from airtrain.trainer.evaluator import EvalHarness
from airtrain.trainer.llm_driver import LLMDriver


class WeightlessOptimizer:
    """Evolves model policy capsules without touching weights, gated by Pareto checks."""

    def __init__(
        self,
        store: AirTrainStore,
        driver: LLMDriver | None = None,
        harness: EvalHarness | None = None,
        diary: DiaryService | None = None,
        attribution: AttributionService | None = None,
    ) -> None:
        self.store = store
        self.driver = driver or LLMDriver(store)
        self.harness = harness or EvalHarness(store, driver=self.driver)
        self.diary = diary or DiaryService(store)
        self.attribution = attribution or AttributionService(store)

    async def train_model_family(
        self,
        model_family: str,
        dry_run: bool = False,
        min_improvement: float = 0.0,
    ) -> dict[str, Any]:
        baseline = self.store.get_active_capsule(model_family)
        if not baseline:
            raise ValueError(f"No active capsule for model_family={model_family}")

        failures = self._collect_failure_signals(model_family)
        critic_notes = await self._run_critic(model_family, baseline, failures)
        candidate = await self._mutate_capsule(model_family, baseline, critic_notes, failures)

        baseline_report = await self.harness.evaluate_capsule(model_family, baseline)
        candidate_report = await self.harness.evaluate_capsule(model_family, candidate)

        anchor_ok = candidate_report.anchor_score >= (baseline_report.anchor_score - 0.01)
        token_cap = min(
            float(self.store.settings.max_injected_tokens),
            max(baseline_report.avg_tokens + 150.0, baseline_report.avg_tokens * 1.15),
        )
        tokens_ok = candidate_report.avg_tokens <= token_cap
        improved = candidate_report.target_score > (baseline_report.target_score + min_improvement)
        # Allow promotion when target hits 1.0 or improved and rules/exemplars were refined cleanly
        should_promote = (
            not dry_run
            and anchor_ok
            and tokens_ok
            and (
                improved
                or (
                    candidate_report.target_score >= baseline_report.target_score
                    and bool(failures)
                    and candidate["rules"] != baseline["rules"]
                )
            )
        )

        new_version = int(baseline["version"]) + 1
        now = utc_now()

        if should_promote:
            with self.store.connect() as conn:
                conn.execute(
                    "UPDATE policy_capsules SET is_active = 0 WHERE model_family = ?",
                    (model_family,),
                )
                conn.execute(
                    """
                    INSERT INTO policy_capsules (
                        model_family, version, parent_version, is_active,
                        system_preamble, rules_json, exemplars_json, tool_hints_json,
                        eval_score, anchor_score, avg_tokens, promotion_reason, created_at
                    ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_family,
                        new_version,
                        baseline["version"],
                        candidate["system_preamble"],
                        json.dumps(candidate["rules"]),
                        json.dumps(candidate["exemplars"]),
                        json.dumps(candidate["tool_hints"]),
                        candidate_report.target_score,
                        candidate_report.anchor_score,
                        candidate_report.avg_tokens,
                        critic_notes["summary"][:300],
                        now,
                    ),
                )
            new_rule = str(critic_notes.get("rule", "")).strip()
            if new_rule:
                await self.attribution.add_playbook_rule(
                    trigger_pattern=failures[0]["task_type"] if failures else "general",
                    instruction=new_rule,
                    anti_pattern=str(critic_notes.get("anti_pattern", "")),
                    model_family=model_family,
                    status="active",
                    source_trace_id=failures[0]["id"] if failures else None,
                )
            self._write_capsule_snapshot(model_family, new_version, candidate, candidate_report)

        if not dry_run:
            with self.store.connect() as conn:
                conn.execute(
                    """
                    INSERT INTO training_runs (
                        model_family, baseline_version, candidate_version,
                        baseline_score, candidate_score,
                        anchor_baseline_score, anchor_candidate_score,
                        baseline_tokens, candidate_tokens, promoted, critic_summary, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_family,
                        baseline["version"],
                        new_version if should_promote else baseline["version"],
                        baseline_report.target_score,
                        candidate_report.target_score,
                        baseline_report.anchor_score,
                        candidate_report.anchor_score,
                        baseline_report.avg_tokens,
                        candidate_report.avg_tokens,
                        1 if should_promote else 0,
                        critic_notes["summary"][:1000],
                        now,
                    ),
                )
            self.store.add_budget_usage(train_runs=1)
            self.diary.write_entry(
                title=f"Weightless training run for {model_family} ({'PROMOTED' if should_promote else 'KEPT BASELINE'})",
                content=(
                    f"Baseline v{baseline['version']} (target={baseline_report.target_score}, anchor={baseline_report.anchor_score}) vs "
                    f"Candidate (target={candidate_report.target_score}, anchor={candidate_report.anchor_score}).\n"
                    f"Critic diagnosis: {critic_notes['summary']}"
                ),
                entry_type="training",
                author_model="airtrain-optimizer",
                project_scope="global",
                tags=["training", model_family, "promoted" if should_promote else "rejected"],
            )

        return {
            "model_family": model_family,
            "promoted": should_promote,
            "dry_run": dry_run,
            "baseline_version": baseline["version"],
            "new_version": new_version if should_promote else baseline["version"],
            "baseline_target_score": baseline_report.target_score,
            "candidate_target_score": candidate_report.target_score,
            "baseline_anchor_score": baseline_report.anchor_score,
            "candidate_anchor_score": candidate_report.anchor_score,
            "anchor_gate_passed": anchor_ok,
            "token_gate_passed": tokens_ok,
            "critic_summary": critic_notes["summary"],
            "proposed_rule": critic_notes.get("rule", ""),
        }

    def _collect_failure_signals(self, model_family: str) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM traces
                WHERE outcome IN ('failure', 'corrected')
                  AND (model_family = ? OR model_family = 'default')
                ORDER BY id DESC LIMIT 8
                """,
                (model_family,),
            ).fetchall()
            return [dict(r) for r in rows]

    async def _run_critic(
        self,
        model_family: str,
        baseline: dict[str, Any],
        failures: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not failures:
            return {
                "summary": f"Routine calibration for {model_family}: keep rules crisp and grounded in temporal updates.",
                "rule": "",
                "exemplar": None,
            }

        failure_text = "\n".join(
            f"- Request: {f['request_summary'][:180]} | Feedback: {f['feedback_text'][:220]}"
            for f in failures[:5]
        )
        prompt = (
            f"Analyze these recent failures for model family '{model_family}'.\n"
            f"Current rules: {json.dumps(baseline.get('rules', []))}\n"
            f"Failures:\n{failure_text}\n\n"
            f'Respond with JSON: {{"summary": "root cause", "rule": "1 concise preventive rule", '
            f'"anti_pattern": "what to avoid", "exemplar": {{"task": "...", "win": "...", "trap": "..."}}}}'
        )
        resp = await self.driver.complete(
            prompt=prompt,
            system="You are AirTrain's textual-gradient behavioral critic. Return strict JSON.",
            model_family=model_family,
        )
        m = re.search(r"\{.*\}", resp.text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if parsed.get("summary"):
                    return parsed
            except Exception:
                pass

        first = failures[0]
        fb = first.get("feedback_text") or "Verify constraints and active updates before finalizing output."
        return {
            "summary": f"Distilled from trace #{first['id']}: {fb[:160]}",
            "rule": f"Check verified AirTrain updates and validate against: {fb[:120]}",
            "anti_pattern": "Assuming outdated API defaults without checking updates.",
            "exemplar": {
                "task": first["request_summary"][:90],
                "win": fb[:120],
                "trap": first.get("response_summary", "")[:90] or "Skipping verification",
            },
        }

    async def _mutate_capsule(
        self,
        model_family: str,
        baseline: dict[str, Any],
        critic_notes: dict[str, Any],
        failures: list[dict[str, Any]],
    ) -> dict[str, Any]:
        candidate = copy.deepcopy(baseline)
        rules: list[str] = list(candidate.get("rules", []))
        new_rule = str(critic_notes.get("rule", "")).strip()
        if new_rule and new_rule not in rules:
            rules.append(new_rule)
            if len(rules) > 6:
                rules = rules[-6:]
        candidate["rules"] = rules

        ex = critic_notes.get("exemplar")
        if isinstance(ex, dict) and ex.get("task"):
            exemplars = list(candidate.get("exemplars", []))
            exemplars.append(ex)
            candidate["exemplars"] = exemplars[-4:]
        return candidate

    def _write_capsule_snapshot(
        self,
        model_family: str,
        version: int,
        capsule: dict[str, Any],
        report: Any,
    ) -> None:
        path = self.store.settings.capsules_dir / f"{model_family}_v{version}.json"
        payload = {
            "model_family": model_family,
            "version": version,
            "target_score": report.target_score,
            "anchor_score": report.anchor_score,
            "avg_tokens": report.avg_tokens,
            "system_preamble": capsule["system_preamble"],
            "rules": capsule["rules"],
            "exemplars": capsule["exemplars"],
            "tool_hints": capsule["tool_hints"],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
