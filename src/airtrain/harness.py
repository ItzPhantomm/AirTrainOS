"""AI harness auto-discovery, native MCP config wiring, and live JSON-RPC handshake verification."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

TransportMode = Literal["stdio", "http"]


@dataclass
class HarnessStatus:
    id: str
    name: str
    config_path: str
    format: str  # json_mcp_servers | json_opencode | toml_codex
    detected: bool
    binary_found: bool
    config_exists: bool
    connected: bool
    transport_detected: str = ""
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_command_tokens() -> tuple[str, list[str]]:
    """Return an explicit, reliable command & args pair to launch AirTrainOS MCP."""
    venv_bin = Path(sys.executable).parent / "airtrain"
    if venv_bin.exists():
        return str(venv_bin), ["mcp"]
    which_bin = shutil.which("airtrainos") or shutil.which("airtrain")
    if which_bin:
        return which_bin, ["mcp"]
    return sys.executable, ["-m", "airtrain", "mcp"]


def _harness_defs(base_home: Path | None = None) -> list[dict[str, Any]]:
    home = (base_home or Path.home()).expanduser()
    return [
        {
            "id": "antigravity",
            "name": "Antigravity",
            "config_path": home / ".gemini" / "antigravity-cli" / "mcp_config.json",
            "format": "json_mcp_servers",
            "bins": ["antigravity", "antigravity-opencode"],
            "detect_dirs": [home / ".gemini" / "antigravity-cli"],
        },
        {
            "id": "claude",
            "name": "Claude Code",
            "config_path": home / ".claude.json",
            "format": "json_mcp_servers",
            "bins": ["claude"],
            "detect_dirs": [home / ".claude"],
        },
        {
            "id": "opencode",
            "name": "OpenCode",
            "config_path": home / ".config" / "opencode" / "opencode.json",
            "format": "json_opencode",
            "bins": ["opencode"],
            "detect_dirs": [home / ".config" / "opencode", home / ".opencode"],
        },
        {
            "id": "gemini",
            "name": "Gemini CLI",
            "config_path": home / ".gemini" / "settings.json",
            "format": "json_mcp_servers",
            "bins": ["gemini"],
            "detect_dirs": [home / ".gemini"],
        },
        {
            "id": "cursor",
            "name": "Cursor",
            "config_path": home / ".cursor" / "mcp.json",
            "format": "json_mcp_servers",
            "bins": ["cursor"],
            "detect_dirs": [home / ".cursor"],
        },
        {
            "id": "codex",
            "name": "Codex CLI",
            "config_path": home / ".codex" / "config.toml",
            "format": "toml_codex",
            "bins": ["codex"],
            "detect_dirs": [home / ".codex"],
        },
        {
            "id": "windsurf",
            "name": "Windsurf",
            "config_path": home / ".codeium" / "windsurf" / "mcp_config.json",
            "format": "json_mcp_servers",
            "bins": ["windsurf"],
            "detect_dirs": [home / ".codeium" / "windsurf"],
        },
    ]


def _check_connected(cfg_path: Path, fmt: str) -> tuple[bool, str]:
    if not cfg_path.exists():
        return False, ""
    try:
        raw = cfg_path.read_text(encoding="utf-8")
        if fmt == "toml_codex":
            data = tomllib.loads(raw) if raw.strip() else {}
            servers = data.get("mcp_servers", {})
            for key in ("airtrainos", "airtrain"):
                if key in servers:
                    entry = servers[key]
                    return True, "http" if "url" in entry else "stdio"
            return False, ""
        data = json.loads(raw) if raw.strip() else {}
        if fmt == "json_opencode":
            mcp = data.get("mcp", {})
            for key in ("airtrainos", "airtrain"):
                if key in mcp:
                    entry = mcp[key]
                    t = entry.get("type", "local")
                    return True, "http" if t == "remote" else "stdio"
            return False, ""
        # json_mcp_servers (also check root-level fallback if flat dict)
        container = data.get("mcpServers", data)
        if isinstance(container, dict):
            for key in ("airtrainos", "airtrain"):
                if key in container:
                    entry = container[key]
                    if isinstance(entry, dict) and ("url" in entry or "serverUrl" in entry):
                        return True, "http"
                    return True, "stdio"
    except Exception:
        return False, ""
    return False, ""


def detect_harnesses(base_home: Path | None = None) -> list[HarnessStatus]:
    """Discover installed AI coding harnesses and inspect AirTrainOS MCP registration."""
    out: list[HarnessStatus] = []
    for spec in _harness_defs(base_home):
        cfg_path: Path = spec["config_path"]
        bin_found = any(shutil.which(b) is not None for b in spec["bins"])
        dir_exists = any(Path(d).exists() for d in spec["detect_dirs"])
        cfg_exists = cfg_path.exists()
        detected = bin_found or cfg_exists or dir_exists
        connected, transport_det = _check_connected(cfg_path, spec["format"])
        details = "connected" if connected else ("ready" if detected else "not detected")
        out.append(
            HarnessStatus(
                id=spec["id"],
                name=spec["name"],
                config_path=str(cfg_path),
                format=spec["format"],
                detected=detected,
                binary_found=bin_found,
                config_exists=cfg_exists,
                connected=connected,
                transport_detected=transport_det,
                details=details,
            )
        )
    return out


def _upsert_codex_toml(raw: str, entry_toml: str) -> str:
    """Safely replace or append [mcp_servers.airtrainos] without disturbing other sections."""
    pattern = re.compile(
        r"^\[mcp_servers\.airtrain(?:os)?\]\n(?:(?!^\[).*\n?)*",
        re.MULTILINE,
    )
    if pattern.search(raw):
        return pattern.sub(entry_toml.rstrip() + "\n", raw).rstrip() + "\n"
    sep = "\n\n" if raw.strip() else ""
    return f"{raw.rstrip()}{sep}{entry_toml.rstrip()}\n"


def connect_harness(
    harness_id: str,
    transport: TransportMode = "stdio",
    http_url: str = "http://127.0.0.1:8787/mcp-http/mcp",
    dry_run: bool = False,
    base_home: Path | None = None,
) -> dict[str, Any]:
    """Wire AirTrainOS MCP into a specific harness using its native config format."""
    defs = {d["id"]: d for d in _harness_defs(base_home)}
    if harness_id not in defs:
        raise ValueError(f"Unknown harness '{harness_id}'. Valid: {', '.join(defs)}")

    spec = defs[harness_id]
    cfg_path: Path = spec["config_path"]
    fmt: str = spec["format"]
    cmd, args = _resolve_command_tokens()

    backup_path: str | None = None
    if cfg_path.exists() and not dry_run:
        bak = cfg_path.with_suffix(cfg_path.suffix + ".bak")
        bak.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
        backup_path = str(bak)

    if fmt == "toml_codex":
        raw = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
        if transport == "http":
            block = f'[mcp_servers.airtrainos]\nurl = "{http_url}"\n'
        else:
            args_toml = ", ".join(f'"{a}"' for a in args)
            block = f'[mcp_servers.airtrainos]\ncommand = "{cmd}"\nargs = [{args_toml}]\n'
        new_text = _upsert_codex_toml(raw, block)
        preview = block.strip()
    elif fmt == "json_opencode":
        data = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() and cfg_path.read_text(encoding="utf-8").strip() else {}
        mcp_map = data.setdefault("mcp", {})
        if transport == "http":
            entry: dict[str, Any] = {"type": "remote", "url": http_url, "enabled": True}
        else:
            entry = {"type": "local", "command": [cmd, *args], "enabled": True}
        mcp_map["airtrainos"] = entry
        new_text = json.dumps(data, indent=2) + "\n"
        preview = json.dumps({"mcp": {"airtrainos": entry}}, indent=2)
    else:
        data = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() and cfg_path.read_text(encoding="utf-8").strip() else {}
        if transport == "http":
            entry = {"url": http_url}
        else:
            entry = {"command": cmd, "args": args}
        if "mcpServers" in data or cfg_path.name in (".claude.json", "settings.json", "mcp.json", "mcp_config.json"):
            data.setdefault("mcpServers", {})["airtrainos"] = entry
            preview = json.dumps({"mcpServers": {"airtrainos": entry}}, indent=2)
        else:
            data["airtrainos"] = entry
            preview = json.dumps({"airtrainos": entry}, indent=2)
        new_text = json.dumps(data, indent=2) + "\n"

    if not dry_run:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(new_text, encoding="utf-8")

    return {
        "harness": harness_id,
        "name": spec["name"],
        "config_path": str(cfg_path),
        "format": fmt,
        "transport": transport,
        "dry_run": dry_run,
        "backup_path": backup_path,
        "preview": preview,
        "status": "preview" if dry_run else "connected",
    }


async def verify_mcp_handshake(timeout_sec: float = 12.0) -> dict[str, Any]:
    """Spawn `airtrain mcp` over stdio and verify live JSON-RPC initialize + tools/list."""
    cmd, args = _resolve_command_tokens()
    t0 = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(
        cmd,
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    async def _rpc_exchange() -> dict[str, Any]:
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "airtrainos-verify", "version": "0.1.0"},
            },
        }
        proc.stdin.write((json.dumps(init_req) + "\n").encode("utf-8"))
        await proc.stdin.drain()
        line1 = await proc.stdout.readline()
        init_resp = json.loads(line1.decode("utf-8"))

        notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        proc.stdin.write((json.dumps(notif) + "\n").encode("utf-8"))
        tools_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        proc.stdin.write((json.dumps(tools_req) + "\n").encode("utf-8"))
        await proc.stdin.drain()
        line2 = await proc.stdout.readline()
        tools_resp = json.loads(line2.decode("utf-8"))
        return {"init": init_resp, "tools": tools_resp}

    try:
        res = await asyncio.wait_for(_rpc_exchange(), timeout=timeout_sec)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        tools = [t["name"] for t in res["tools"].get("result", {}).get("tools", [])]
        server_info = res["init"].get("result", {}).get("serverInfo", {})
        return {
            "ok": len(tools) > 0,
            "latency_ms": latency_ms,
            "server_name": server_info.get("name", "airtrain_mcp"),
            "tool_count": len(tools),
            "tools": tools,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "tool_count": 0, "tools": []}
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
