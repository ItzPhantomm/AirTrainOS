"""Next.js / Geist-inspired monochrome black-and-white interactive terminal UI."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import termios
import tty
from typing import Any

from airtrain.config import AirTrainSettings
from airtrain.db.store import AirTrainStore
from airtrain.harness import HarnessStatus, connect_harness, detect_harnesses, verify_mcp_handshake

# Monochrome 24-bit ANSI grayscale palette (pure black/white/zinc shades)
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
WHITE = "\033[38;2;250;250;250m"
ZINC_200 = "\033[38;2;228;228;231m"
ZINC_400 = "\033[38;2;161;161;170m"
ZINC_500 = "\033[38;2;113;113;122m"
ZINC_600 = "\033[38;2;82;82;91m"
ZINC_700 = "\033[38;2;63;63;70m"
BG_SELECT = "\033[48;2;24;24;27m"
BG_BADGE = "\033[48;2;250;250;250m\033[38;2;9;9;11m"
HIDE_CURSOR = "\033[?25l"
SHOW_CURSOR = "\033[?25h"


def _read_key() -> str:
    """Read one keypress (including arrow keys) from raw stdin."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            ch2 = sys.stdin.read(1)
            if ch2 == "[":
                ch3 = sys.stdin.read(1)
                return {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}.get(ch3, "ESC")
            return "ESC"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == " ":
            return "SPACE"
        if ch == "\x03":
            raise KeyboardInterrupt
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _supports_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb"


def print_monochrome_header() -> None:
    print()
    print(f"{ZINC_600}┌{RESET}  {BG_BADGE}{BOLD} ▲ AirTrainOS {RESET}  {WHITE}{BOLD}Interactive MCP & Autonomy Setup{RESET}")
    print(f"{ZINC_600}│{RESET}  {ZINC_400}Monochrome architecture · Weightless continual learning for pre-trained models{RESET}")
    print(f"{ZINC_600}│{RESET}")


def prompt_multiselect(
    title: str,
    options: list[dict[str, Any]],
    hint: str = "↑/↓ move · Space toggle · a all · Enter confirm",
) -> list[str]:
    """Clack/Next.js style monochrome multi-select menu."""
    if not _supports_interactive():
        return [o["value"] for o in options if o.get("selected")]

    cursor = 0
    selected = {o["value"] for o in options if o.get("selected")}
    lines_drawn = 0

    def _render() -> int:
        buf = [
            f"{WHITE}{BOLD}◆{RESET}  {WHITE}{BOLD}{title}{RESET}",
            f"{ZINC_600}│{RESET}  {ZINC_500}{hint}{RESET}",
        ]
        for idx, opt in enumerate(options):
            is_cur = idx == cursor
            is_sel = opt["value"] in selected
            mark = f"{WHITE}●{RESET}" if is_sel else f"{ZINC_600}○{RESET}"
            pointer = f"{WHITE}❯{RESET}" if is_cur else " "
            label = f"{WHITE}{BOLD}{opt['label']}{RESET}" if is_cur else (f"{ZINC_200}{opt['label']}{RESET}" if is_sel else f"{ZINC_400}{opt['label']}{RESET}")
            meta = f" {ZINC_500}({opt['meta']}){RESET}" if opt.get("meta") else ""
            row_bg = BG_SELECT if is_cur else ""
            row_end = RESET if is_cur else ""
            buf.append(f"{ZINC_600}│{RESET}  {row_bg}{pointer} {mark} {label}{meta}{row_end}")
        buf.append(f"{ZINC_600}│{RESET}")
        sys.stdout.write("\n".join(buf) + "\n")
        sys.stdout.flush()
        return len(buf)

    sys.stdout.write(HIDE_CURSOR)
    try:
        lines_drawn = _render()
        while True:
            key = _read_key()
            if key in ("UP", "k"):
                cursor = (cursor - 1) % len(options)
            elif key in ("DOWN", "j"):
                cursor = (cursor + 1) % len(options)
            elif key == "SPACE":
                val = options[cursor]["value"]
                if val in selected:
                    selected.remove(val)
                else:
                    selected.add(val)
            elif key.lower() == "a":
                if len(selected) == len(options):
                    selected.clear()
                else:
                    selected = {o["value"] for o in options}
            elif key == "ENTER":
                break
            elif key == "ESC":
                raise KeyboardInterrupt
            sys.stdout.write(f"\033[{lines_drawn}A\033[J")
            lines_drawn = _render()

        sys.stdout.write(f"\033[{lines_drawn}A\033[J")
        chosen_labels = [o["label"] for o in options if o["value"] in selected]
        summary = ", ".join(chosen_labels) if chosen_labels else "None"
        print(f"{ZINC_400}◇{RESET}  {WHITE}{title}{RESET}")
        print(f"{ZINC_600}│{RESET}  {ZINC_200}{summary}{RESET}")
        print(f"{ZINC_600}│{RESET}")
        return [o["value"] for o in options if o["value"] in selected]
    finally:
        sys.stdout.write(SHOW_CURSOR)
        sys.stdout.flush()


def prompt_select(title: str, options: list[dict[str, str]], default_index: int = 0) -> str:
    """Clack/Next.js style monochrome single-select menu."""
    if not _supports_interactive():
        return options[default_index]["value"]

    cursor = default_index
    lines_drawn = 0

    def _render() -> int:
        buf = [
            f"{WHITE}{BOLD}◆{RESET}  {WHITE}{BOLD}{title}{RESET}",
            f"{ZINC_600}│{RESET}  {ZINC_500}↑/↓ select · Enter confirm{RESET}",
        ]
        for idx, opt in enumerate(options):
            is_cur = idx == cursor
            dot = f"{WHITE}●{RESET}" if is_cur else f"{ZINC_600}○{RESET}"
            row_bg = BG_SELECT if is_cur else ""
            row_end = RESET if is_cur else ""
            label = f"{WHITE}{BOLD}{opt['label']}{RESET}" if is_cur else f"{ZINC_400}{opt['label']}{RESET}"
            desc = f" {ZINC_500}— {opt['desc']}{RESET}" if opt.get("desc") else ""
            buf.append(f"{ZINC_600}│{RESET}  {row_bg} {dot} {label}{desc}{row_end}")
        buf.append(f"{ZINC_600}│{RESET}")
        sys.stdout.write("\n".join(buf) + "\n")
        sys.stdout.flush()
        return len(buf)

    sys.stdout.write(HIDE_CURSOR)
    try:
        lines_drawn = _render()
        while True:
            key = _read_key()
            if key in ("UP", "k"):
                cursor = (cursor - 1) % len(options)
            elif key in ("DOWN", "j"):
                cursor = (cursor + 1) % len(options)
            elif key == "ENTER":
                break
            elif key == "ESC":
                raise KeyboardInterrupt
            sys.stdout.write(f"\033[{lines_drawn}A\033[J")
            lines_drawn = _render()

        sys.stdout.write(f"\033[{lines_drawn}A\033[J")
        chosen = options[cursor]
        print(f"{ZINC_400}◇{RESET}  {WHITE}{title}{RESET}")
        print(f"{ZINC_600}│{RESET}  {ZINC_200}{chosen['label']}{RESET}")
        print(f"{ZINC_600}│{RESET}")
        return chosen["value"]
    finally:
        sys.stdout.write(SHOW_CURSOR)
        sys.stdout.flush()


def _save_autonomy_config(settings: AirTrainSettings, autonomy_mode: str) -> Path:
    settings.ensure_dirs()
    cfg_path = settings.home_dir / "config.json"
    cfg_path.write_text(
        json.dumps({"autonomy_mode": autonomy_mode, "proxy_port": settings.proxy_port}, indent=2) + "\n",
        encoding="utf-8",
    )
    return cfg_path


def run_interactive_setup(
    harnesses_override: list[str] | None = None,
    transport_override: str | None = None,
    autonomy_override: str | None = None,
    yes: bool = False,
    json_output: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the monochrome interactive setup wizard and connect selected harnesses via MCP."""
    settings = AirTrainSettings()
    detected: list[HarnessStatus] = detect_harnesses()

    if not json_output:
        print_monochrome_header()
        found_names = [h.name for h in detected if h.detected]
        print(f"{ZINC_400}◇{RESET}  {WHITE}Environment scan{RESET}")
        print(
            f"{ZINC_600}│{RESET}  {ZINC_400}Detected harnesses:{RESET} {ZINC_200}{', '.join(found_names) if found_names else 'None (you can still pre-configure any harness)'}{RESET}"
        )
        print(f"{ZINC_600}│{RESET}")

    if harnesses_override is not None:
        selected_ids = harnesses_override
    elif yes or json_output or not _supports_interactive():
        selected_ids = [h.id for h in detected if h.detected] or ["antigravity", "claude"]
    else:
        options = []
        for h in detected:
            status_tag = "connected" if h.connected else ("detected" if h.detected else "not installed")
            options.append(
                {
                    "value": h.id,
                    "label": h.name,
                    "meta": f"{status_tag} · {h.config_path}",
                    "selected": h.detected or h.connected,
                }
            )
        selected_ids = prompt_multiselect("Select AI harnesses to connect via MCP", options)

    if transport_override in ("stdio", "http"):
        transport = transport_override
    elif yes or json_output or not _supports_interactive():
        transport = "stdio"
    else:
        transport = prompt_select(
            "Select MCP transport protocol",
            [
                {"value": "stdio", "label": "stdio (Recommended)", "desc": "Zero-daemon direct subprocess per harness"},
                {"value": "http", "label": "Streamable HTTP", "desc": "Connect to running `airtrain serve` at :8787"},
            ],
        )

    if autonomy_override in ("full", "guided", "off"):
        autonomy_mode = autonomy_override
    elif yes or json_output or not _supports_interactive():
        autonomy_mode = settings.autonomy_mode
    else:
        autonomy_mode = prompt_select(
            "Select background autonomy level",
            [
                {"value": "full", "label": "Full Autonomy", "desc": "Scheduled web/docs updates, Dream consolidation & Pareto training"},
                {"value": "guided", "label": "Guided", "desc": "Trace consolidation & training without scheduled web research"},
                {"value": "off", "label": "Manual Only", "desc": "Run updates only when invoked via MCP or CLI"},
            ],
        )

    # Apply initialization + harness MCP wiring + live handshake self-test
    store = AirTrainStore(settings)
    cfg_file = _save_autonomy_config(settings, autonomy_mode) if not dry_run else settings.home_dir / "config.json"

    connected_results: list[dict[str, Any]] = []
    for hid in selected_ids:
        connected_results.append(
            connect_harness(
                hid,
                transport=transport,  # type: ignore[arg-type]
                dry_run=dry_run,
            )
        )

    handshake = asyncio.run(verify_mcp_handshake())

    result = {
        "ok": handshake.get("ok", False),
        "home_dir": str(settings.home_dir),
        "db_path": str(settings.db_path),
        "config_path": str(cfg_file),
        "autonomy_mode": autonomy_mode,
        "transport": transport,
        "dry_run": dry_run,
        "connected_harnesses": connected_results,
        "mcp_handshake": handshake,
    }

    if json_output:
        print(json.dumps(result, indent=2))
        return result

    print(f"{ZINC_400}◇{RESET}  {WHITE}{BOLD}Provisioning AirTrainOS{RESET}")
    print(f"{ZINC_600}│{RESET}  {WHITE}✓{RESET}  {ZINC_200}SQLite FTS5 & Vault initialized{RESET} {ZINC_500}({store.settings.home_dir}){RESET}")
    for cr in connected_results:
        badge = "preview" if dry_run else "connected"
        print(f"{ZINC_600}│{RESET}  {WHITE}✓{RESET}  {ZINC_200}{cr['name']}{RESET} {ZINC_500}[{badge} · {cr['format']}] → {cr['config_path']}{RESET}")
    if handshake.get("ok"):
        print(
            f"{ZINC_600}│{RESET}  {WHITE}✓{RESET}  {ZINC_200}MCP stdio handshake verified{RESET} "
            f"{ZINC_500}({handshake['tool_count']} tools · {handshake['latency_ms']} ms){RESET}"
        )
    else:
        print(f"{ZINC_600}│{RESET}  {ZINC_400}!{RESET}  {ZINC_400}MCP handshake check: {handshake.get('error', 'failed')}{RESET}")
    print(f"{ZINC_600}│{RESET}")
    print(f"{ZINC_600}└{RESET}  {WHITE}{BOLD}Ready.{RESET} {ZINC_400}Launch Studio & Proxy:{RESET} {WHITE}uv run airtrain serve{RESET}  {ZINC_500}(http://127.0.0.1:{settings.proxy_port}/ui){RESET}")
    print()
    return result
