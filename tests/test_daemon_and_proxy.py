"""Tests for Autonomy Daemon, Proxy Streaming/Injection, Web UI, and MCP tools."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from airtrain.compiler.attribution import AttributionService
from airtrain.config import AirTrainSettings
from airtrain.daemon.dreamer import DreamConsolidator
from airtrain.daemon.researcher import AutonomousResearcher
from airtrain.db.store import AirTrainStore
from airtrain.mcp.server import build_mcp_server
from airtrain.memory.diary import DiaryService
from airtrain.web.app import create_app


@pytest.fixture
def store(tmp_path: Path) -> AirTrainStore:
    return AirTrainStore(
        AirTrainSettings(
            home_dir=tmp_path / ".airtrain",
            anthropic_base_url="https://mock-anthropic.local",
            gemini_base_url="https://mock-gemini.local",
            openai_base_url="https://mock-openai.local",
        )
    )


@pytest.mark.asyncio
async def test_autonomous_researcher_and_dream_consolidator(store: AirTrainStore) -> None:
    diary = DiaryService(store)
    cur = diary.write_entry(
        title="FastMCP HTTP mount",
        content="Verify FastMCP streamable_http_app mount path",
        entry_type="curiosity",
        author_model="claude",
    )

    async def fake_fetch(source_kind: str, query: str, url: str):
        return {
            "content": "FastMCP provides streamable_http_app() and requires session_manager.run() in FastAPI lifespan.",
            "url": "https://modelcontextprotocol.io/docs",
        }

    researcher = AutonomousResearcher(store, diary=diary, custom_fetcher=fake_fetch)
    researcher.add_watchlist("Python MCP SDK", query="mcp python sdk FastMCP")
    r_res = await researcher.run_cycle()

    assert r_res["watchlists_checked"] == 1
    assert r_res["curiosities_resolved"] == 1
    assert diary.list_entries(only_open_curiosities=True) == []

    # Log a failed trace and verify DreamConsolidator creates a playbook rule + dream diary entry
    attr = AttributionService(store)
    attr.log_trace(
        provider="gemini",
        model="gemini-2.5-flash",
        model_family="gemini",
        request_summary="Parse config",
        response_summary="Missed optional field",
        outcome="corrected",
        feedback_text="Always handle missing optional YAML keys safely.",
    )
    dreamer = DreamConsolidator(store, diary=diary, attribution=attr)
    d_res = await dreamer.run_cycle()
    assert d_res["traces_consolidated"] == 1
    assert d_res["rules_added"] == 1
    dreams = diary.list_entries(entry_type="dream")
    assert len(dreams) == 1


@pytest.mark.asyncio
@respx.mock
async def test_proxy_anthropic_and_gemini_and_internal_bypass(store: AirTrainStore) -> None:
    app = create_app(store, enable_daemon=False)

    anthropic_route = respx.post("https://mock-anthropic.local/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "content": [{"type": "text", "text": "Hello from mocked Claude"}],
                "usage": {"input_tokens": 12, "output_tokens": 7},
            },
        )
    )
    gemini_route = respx.post("https://mock-gemini.local/v1beta/models/gemini-2.5-flash:generateContent").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Hello from mocked Gemini"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            },
        )
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Normal Anthropic request gets compiled <airtrain_policy> injected
        r1 = await client.post(
            "/v1/messages",
            headers={"x-api-key": "test"},
            json={"model": "claude-sonnet-4", "max_tokens": 100, "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert r1.status_code == 200
        sent_anthropic = json.loads(anthropic_route.calls[0].request.content)
        assert "<airtrain_policy" in sent_anthropic["system"]

        # 2. Internal call with X-AirTrain-Internal: 1 bypasses injection
        r2 = await client.post(
            "/v1/messages",
            headers={"x-api-key": "test", "X-AirTrain-Internal": "1"},
            json={"model": "claude-sonnet-4", "max_tokens": 50, "system": "raw", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert r2.status_code == 200
        sent_internal = json.loads(anthropic_route.calls[1].request.content)
        assert sent_internal["system"] == "raw"

        # 3. Gemini request gets systemInstruction injected
        r3 = await client.post(
            "/v1beta/models/gemini-2.5-flash:generateContent?key=abc",
            json={"contents": [{"role": "user", "parts": [{"text": "Explain updates"}]}]},
        )
        assert r3.status_code == 200
        sent_gemini = json.loads(gemini_route.calls[0].request.content)
        assert "AirTrain Compiled Policy" in sent_gemini["systemInstruction"]["parts"][0]["text"]

        # 4. Studio UI, static assets, & health endpoint
        ui_resp = await client.get("/ui")
        assert ui_resp.status_code == 200
        assert "AirTrainOS" in ui_resp.text
        assert "X-AirTrain-Latency-Ms" in ui_resp.headers

        css_resp = await client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "--bg-void" in css_resp.text

        js_resp = await client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "loadHarnesses" in js_resp.text

        ov_resp = await client.get("/api/overview")
        assert ov_resp.status_code == 200
        assert ov_resp.json()["stats"]["traces"] == 2  # r1 + r3 logged, r2 bypassed


@pytest.mark.asyncio
@respx.mock
async def test_proxy_streaming_and_fastapi_lifespan(store: AirTrainStore) -> None:
    from fastapi.testclient import TestClient

    sse_body = (
        b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n"
        b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"Hi\"}}\n\n"
        b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    )
    respx.post("https://mock-anthropic.local/v1/messages").mock(
        return_value=httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})
    )

    app = create_app(store, enable_daemon=True)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        stream_resp = client.post(
            "/v1/messages",
            headers={"x-api-key": "test"},
            json={"model": "claude-sonnet-4", "stream": True, "messages": [{"role": "user", "content": "Stream hi"}]},
        )
        assert stream_resp.status_code == 200
        assert "content_block_delta" in stream_resp.text


@pytest.mark.asyncio
async def test_mcp_server_tools_end_to_end(store: AirTrainStore) -> None:
    mcp = build_mcp_server(store)
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    assert {"airtrain_recall_context", "airtrain_diary_write", "airtrain_kb_assert", "airtrain_status"} <= names

    _, res_diary = await mcp.call_tool(
        "airtrain_diary_write",
        {"params": {"title": "MCP test note", "content": "Testing MCP diary write", "entry_type": "reflection"}},
    )
    assert "MCP test note" in json.dumps(res_diary)

    _, res_kb = await mcp.call_tool(
        "airtrain_kb_assert",
        {"params": {"subject": "AirTrain", "claim_text": "Supports Claude and Gemini without weight downloads."}},
    )
    assert "AirTrain" in json.dumps(res_kb)

    _, res_recall = await mcp.call_tool(
        "airtrain_recall_context",
        {"params": {"query": "AirTrain Claude Gemini", "model_name": "claude"}},
    )
    assert "compiled_text" in json.dumps(res_recall)
