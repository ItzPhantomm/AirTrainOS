"""Tests for AI harness detection, native MCP config wiring, handshake, and Studio APIs."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import httpx
import pytest

from airtrain.config import AirTrainSettings
from airtrain.db.store import AirTrainStore
from airtrain.harness import connect_harness, detect_harnesses, verify_mcp_handshake
from airtrain.web.app import create_app


def test_harness_detection_and_native_mcp_wiring(tmp_path: Path) -> None:
    # Seed pre-existing configs for Antigravity, OpenCode, and Codex
    ag_cfg = tmp_path / ".gemini" / "antigravity-cli" / "mcp_config.json"
    ag_cfg.parent.mkdir(parents=True)
    ag_cfg.write_text(json.dumps({"mcpServers": {"wander": {"command": "wander", "args": ["mcp"]}}}), encoding="utf-8")

    oc_cfg = tmp_path / ".config" / "opencode" / "opencode.json"
    oc_cfg.parent.mkdir(parents=True)
    oc_cfg.write_text(json.dumps({"mcp": {"existing": {"type": "local", "command": ["foo"], "enabled": True}}}), encoding="utf-8")

    cx_cfg = tmp_path / ".codex" / "config.toml"
    cx_cfg.parent.mkdir(parents=True)
    cx_cfg.write_text('[mcp_servers.other]\ncommand = "other"\nargs = ["x"]\n', encoding="utf-8")

    before = {h.id: h for h in detect_harnesses(base_home=tmp_path)}
    assert before["antigravity"].detected is True
    assert before["antigravity"].connected is False
    assert before["opencode"].detected is True
    assert before["codex"].detected is True

    # Connect all three natively with .bak backups
    r_ag = connect_harness("antigravity", transport="stdio", base_home=tmp_path)
    r_oc = connect_harness("opencode", transport="stdio", base_home=tmp_path)
    r_cx = connect_harness("codex", transport="http", base_home=tmp_path)

    assert Path(r_ag["backup_path"]).exists()
    assert Path(r_oc["backup_path"]).exists()
    assert Path(r_cx["backup_path"]).exists()

    ag_data = json.loads(ag_cfg.read_text(encoding="utf-8"))
    assert "wander" in ag_data["mcpServers"]
    assert "airtrainos" in ag_data["mcpServers"]

    oc_data = json.loads(oc_cfg.read_text(encoding="utf-8"))
    assert "existing" in oc_data["mcp"]
    assert oc_data["mcp"]["airtrainos"]["type"] == "local"
    assert isinstance(oc_data["mcp"]["airtrainos"]["command"], list)

    cx_data = tomllib.loads(cx_cfg.read_text(encoding="utf-8"))
    assert "other" in cx_data["mcp_servers"]
    assert cx_data["mcp_servers"]["airtrainos"]["url"].endswith("/mcp-http/mcp")

    after = {h.id: h for h in detect_harnesses(base_home=tmp_path)}
    assert after["antigravity"].connected is True
    assert after["opencode"].connected is True
    assert after["codex"].connected is True
    assert after["codex"].transport_detected == "http"


@pytest.mark.asyncio
async def test_live_mcp_stdio_handshake() -> None:
    res = await verify_mcp_handshake(timeout_sec=15.0)
    assert res["ok"] is True
    assert res["tool_count"] == 10
    assert "airtrain_recall_context" in res["tools"]
    assert "airtrain_diary_write" in res["tools"]


@pytest.mark.asyncio
async def test_studio_harness_watchlist_and_curiosity_endpoints(tmp_path: Path) -> None:
    store = AirTrainStore(AirTrainSettings(home_dir=tmp_path / ".airtrain"))
    app = create_app(store, enable_daemon=False)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        h = await client.get("/api/harnesses")
        assert h.status_code == 200
        assert len(h.json()["harnesses"]) == 7

        d = await client.post(
            "/api/diary",
            json={"title": "Test curiosity", "content": "Check MCP spec", "entry_type": "curiosity"},
        )
        assert d.status_code == 200
        eid = d.json()["id"]

        res = await client.post(f"/api/diary/{eid}/resolve", json={"resolution_notes": "Verified"})
        assert res.status_code == 200
        assert res.json()["resolved"] is True

        w = await client.post("/api/watchlists", json={"topic": "Anthropic SDK"})
        assert w.status_code == 200
        wid = w.json()["id"]

        wd = await client.delete(f"/api/watchlists/{wid}")
        assert wd.status_code == 200
        assert wd.json()["deleted"] == wid
