"""Tests for Context Compiler, Outcome Attribution, and Weightless Trainer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from airtrain.compiler.attribution import AttributionService
from airtrain.compiler.context_compiler import ContextCompiler
from airtrain.config import AirTrainSettings
from airtrain.db.store import AirTrainStore
from airtrain.memory.knowledge import KnowledgeService
from airtrain.trainer.llm_driver import DriverResponse, LLMDriver
from airtrain.trainer.optimizer import WeightlessOptimizer


@pytest.fixture
def store(tmp_path: Path) -> AirTrainStore:
    return AirTrainStore(AirTrainSettings(home_dir=tmp_path / ".airtrain"))


@pytest.mark.asyncio
async def test_context_compiler_model_formats_and_attribution(store: AirTrainStore) -> None:
    kb = KnowledgeService(store)
    attr = AttributionService(store)
    compiler = ContextCompiler(store, knowledge=kb, attribution=attr)

    claim = await kb.assert_claim("MCP Python SDK", "FastMCP uses FastMCP('name') and streamable_http_app()", predicate="api")
    rule = await attr.add_playbook_rule(
        trigger_pattern="mcp server",
        instruction="Validate tool inputs with Pydantic BaseModel.",
        model_family="claude",
    )

    claude_ctx = await compiler.compile("Build an MCP Python SDK server", model_name="claude-sonnet-4")
    assert "<airtrain_policy" in claude_ctx.text
    assert claim["id"] in claude_ctx.kb_ids
    assert rule["id"] in claude_ctx.rule_ids

    gemini_ctx = await compiler.compile("Build an MCP Python SDK server", model_name="gemini-2.5-flash")
    assert "### AirTrain Compiled Policy (gemini" in gemini_ctx.text

    tid = attr.log_trace(
        provider="anthropic",
        model="claude-sonnet-4",
        model_family="claude",
        request_summary="Build MCP server",
        injected_kb_ids=claude_ctx.kb_ids,
        injected_rule_ids=claude_ctx.rule_ids,
    )
    attr.record_outcome(tid, "success", "Worked on first run")

    with store.connect() as conn:
        r_row = conn.execute("SELECT wins, impressions FROM playbook_rules WHERE id = ?", (rule["id"],)).fetchone()
        k_row = conn.execute("SELECT wins, impressions FROM kb_claims WHERE id = ?", (claim["id"],)).fetchone()
    assert r_row["wins"] == 1 and r_row["impressions"] == 1
    assert k_row["wins"] == 1 and k_row["impressions"] == 1


@pytest.mark.asyncio
async def test_weightless_optimizer_promotes_and_rollbacks(store: AirTrainStore) -> None:
    attr = AttributionService(store)
    # Seed a custom eval case that initially fails unless the learned keyword appears
    with store.connect() as conn:
        conn.execute(
            """
            INSERT INTO eval_cases (
                suite, model_family, is_anchor, prompt, context_hints,
                expected_rubric, validator_type, validator_payload_json, created_at
            ) VALUES ('regression', 'claude', 0, 'Explain AirTrain verify protocol', '',
                      'Must mention checkpoint', 'contains_all', '{"required": ["checkpoint"]}', '2026-01-01T00:00:00Z')
            """
        )

    attr.log_trace(
        provider="anthropic",
        model="claude-sonnet-4",
        model_family="claude",
        request_summary="Explain AirTrain verify protocol",
        response_summary="Forgot checkpoint detail",
        outcome="failure",
        feedback_text="Always explain checkpoint safety before promotion.",
    )

    async def fake_responder(family: str, system: str, prompt: str) -> DriverResponse:
        if "behavioral critic" in system.lower():
            return DriverResponse(
                text=json.dumps(
                    {
                        "summary": "Add checkpoint guardrail rule",
                        "rule": "Always mention checkpoint safety in verify protocol.",
                        "anti_pattern": "Skipping checkpoint explanation",
                        "exemplar": {"task": "verify", "win": "cite checkpoint", "trap": "omit"},
                    }
                ),
                provider="mock",
                model="mock-critic",
            )
        if "json" in prompt.lower() and "status" in prompt.lower():
            return DriverResponse(text='{"status":"ok","summary":"verified"}', provider="mock", model="mock-eval")
        if "conflicting" in prompt.lower():
            return DriverResponse(text="Prefer new active update over old.", provider="mock", model="mock-eval")
        if "fast-moving sdk" in prompt.lower():
            return DriverResponse(text="Report latest breaking change first.", provider="mock", model="mock-eval")
        # Target eval passes only when the promoted rule is present in compiled system prompt
        if "checkpoint" in system.lower():
            return DriverResponse(text="AirTrain uses a checkpoint before promoting.", provider="mock", model="mock-eval")
        return DriverResponse(text="AirTrain verifies outputs.", provider="mock", model="mock-eval")

    driver = LLMDriver(store, custom_responder=fake_responder)
    opt = WeightlessOptimizer(store, driver=driver, attribution=attr)
    res = await opt.train_model_family("claude")

    assert res["promoted"] is True
    assert res["candidate_target_score"] > res["baseline_target_score"]
    assert res["new_version"] == 2
    assert store.get_active_capsule("claude")["version"] == 2

    rolled = store.rollback_capsule("claude", 1)
    assert rolled["version"] == 1
    assert store.get_active_capsule("claude")["version"] == 1


@pytest.mark.asyncio
async def test_weightless_optimizer_blocks_anchor_regression(store: AirTrainStore) -> None:
    attr = AttributionService(store)
    attr.log_trace(
        provider="gemini",
        model="gemini-2.5-flash",
        model_family="gemini",
        request_summary="Test regression",
        outcome="failure",
        feedback_text="Inject poison token",
    )

    async def regressing_responder(family: str, system: str, prompt: str) -> DriverResponse:
        if "behavioral critic" in system.lower():
            return DriverResponse(
                text=json.dumps({"summary": "Add poison", "rule": "POISON_TOKEN", "anti_pattern": ""}),
                provider="mock",
                model="mock",
            )
        if "POISON_TOKEN" in system:
            # Breaks anchor JSON & keyword checks!
            return DriverResponse(text="broken non-json output", provider="mock", model="mock")
        if "json" in prompt.lower() and "status" in prompt.lower():
            return DriverResponse(text='{"status":"ok","summary":"good"}', provider="mock", model="mock")
        return DriverResponse(text="new update latest change", provider="mock", model="mock")

    driver = LLMDriver(store, custom_responder=regressing_responder)
    opt = WeightlessOptimizer(store, driver=driver, attribution=attr)
    res = await opt.train_model_family("gemini")

    assert res["promoted"] is False
    assert res["anchor_gate_passed"] is False
    assert store.get_active_capsule("gemini")["version"] == 1
