"""Tests for Living Diary and Temporal Knowledge Base."""

from __future__ import annotations

from pathlib import Path

import pytest

from airtrain.config import AirTrainSettings
from airtrain.db.store import AirTrainStore
from airtrain.memory.diary import DiaryService
from airtrain.memory.knowledge import KnowledgeService


@pytest.fixture
def store(tmp_path: Path) -> AirTrainStore:
    return AirTrainStore(AirTrainSettings(home_dir=tmp_path / ".airtrain"))


def test_diary_write_search_and_resolve_curiosity(store: AirTrainStore) -> None:
    diary = DiaryService(store)
    e1 = diary.write_entry(
        title="Check FastAPI lifespan pattern",
        content="Does FastMCP streamable_http_app require running session_manager?",
        entry_type="curiosity",
        author_model="claude-sonnet-4",
        project_scope="airtrain",
        tags=["fastapi", "mcp"],
    )
    e2 = diary.write_entry(
        title="Prompt brevity observation",
        content="Concise XML sections improve Claude compliance.",
        entry_type="reflection",
        author_model="claude-sonnet-4",
        project_scope="airtrain",
    )

    assert e1["resolved"] is False
    assert e2["resolved"] is True
    md_file = Path(e1["markdown_path"])
    assert md_file.exists()
    md_text = md_file.read_text(encoding="utf-8")
    assert "Check FastAPI lifespan pattern" in md_text
    assert "Prompt brevity observation" in md_text

    open_cur = diary.list_entries(only_open_curiosities=True)
    assert [c["id"] for c in open_cur] == [e1["id"]]

    resolved = diary.resolve_curiosity(e1["id"], "Yes, run mcp.session_manager.run() in lifespan.")
    assert resolved["resolved"] is True
    assert diary.list_entries(only_open_curiosities=True) == []

    hits = diary.search_entries("FastMCP lifespan")
    assert any(h["id"] == e1["id"] for h in hits)


@pytest.mark.asyncio
async def test_temporal_kb_supersession_and_updates(store: AirTrainStore) -> None:
    kb = KnowledgeService(store)
    c1 = await kb.assert_claim(
        subject="Next.js",
        predicate="cookies_api",
        claim_text="cookies() is synchronous in Next.js 14.",
        source_url="https://nextjs.org/docs/14",
    )
    assert c1["resolution"] == "added"

    # Duplicate refresh should not create a new claim
    c1_dup = await kb.assert_claim(
        subject="Next.js",
        predicate="cookies_api",
        claim_text="cookies() is synchronous in Next.js 14.",
    )
    assert c1_dup["resolution"] == "refreshed"
    assert c1_dup["id"] == c1["id"]

    # Newer contradictory update should supersede c1
    c2 = await kb.assert_claim(
        subject="Next.js",
        predicate="cookies_api",
        claim_text="cookies() is async and must be awaited in Next.js 15+.",
        source_url="https://nextjs.org/docs/15",
    )
    assert c2["resolution"] == "superseded"
    assert c2["supersedes_id"] == c1["id"]

    active = await kb.query_claims("Next.js cookies")
    assert len(active) == 1
    assert active[0]["id"] == c2["id"]

    all_claims = await kb.query_claims("Next.js cookies", include_superseded=True)
    statuses = {c["id"]: c["status"] for c in all_claims}
    assert statuses[c1["id"]] == "superseded"
    assert statuses[c2["id"]] == "active"

    updates = kb.list_updates()
    assert updates[0]["change_type"] == "superseded"
    assert updates[0]["previous_claim_id"] == c1["id"]
