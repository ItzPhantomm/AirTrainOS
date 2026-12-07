PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS diary_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    author_model TEXT NOT NULL DEFAULT 'unknown',
    session_id TEXT NOT NULL DEFAULT '',
    project_scope TEXT NOT NULL DEFAULT 'global',
    entry_type TEXT NOT NULL CHECK (entry_type IN ('reflection', 'curiosity', 'experiment', 'preference', 'dream', 'training')),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.8,
    resolved INTEGER NOT NULL DEFAULT 0,
    resolution_notes TEXT NOT NULL DEFAULT '',
    markdown_path TEXT NOT NULL DEFAULT ''
);

CREATE VIRTUAL TABLE IF NOT EXISTS diary_fts USING fts5(
    title,
    content,
    tags_json,
    content='diary_entries',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS diary_ai AFTER INSERT ON diary_entries BEGIN
    INSERT INTO diary_fts(rowid, title, content, tags_json)
    VALUES (new.id, new.title, new.content, new.tags_json);
END;

CREATE TRIGGER IF NOT EXISTS diary_ad AFTER DELETE ON diary_entries BEGIN
    INSERT INTO diary_fts(diary_fts, rowid, title, content, tags_json)
    VALUES ('delete', old.id, old.title, old.content, old.tags_json);
END;

CREATE TRIGGER IF NOT EXISTS diary_au AFTER UPDATE ON diary_entries BEGIN
    INSERT INTO diary_fts(diary_fts, rowid, title, content, tags_json)
    VALUES ('delete', old.id, old.title, old.content, old.tags_json);
    INSERT INTO diary_fts(rowid, title, content, tags_json)
    VALUES (new.id, new.title, new.content, new.tags_json);
END;

CREATE TABLE IF NOT EXISTS kb_claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL DEFAULT 'fact',
    claim_text TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'global',
    source_type TEXT NOT NULL DEFAULT 'manual',
    source_url TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.85,
    freshness_ttl_days INTEGER NOT NULL DEFAULT 30,
    valid_from TEXT NOT NULL,
    valid_until TEXT DEFAULT NULL,
    supersedes_id INTEGER DEFAULT NULL REFERENCES kb_claims(id) ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'disputed', 'archived')),
    embedding_blob BLOB DEFAULT NULL,
    impressions INTEGER NOT NULL DEFAULT 0,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    verified_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(
    subject,
    predicate,
    claim_text,
    scope,
    content='kb_claims',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS kb_ai AFTER INSERT ON kb_claims BEGIN
    INSERT INTO kb_fts(rowid, subject, predicate, claim_text, scope)
    VALUES (new.id, new.subject, new.predicate, new.claim_text, new.scope);
END;

CREATE TRIGGER IF NOT EXISTS kb_ad AFTER DELETE ON kb_claims BEGIN
    INSERT INTO kb_fts(kb_fts, rowid, subject, predicate, claim_text, scope)
    VALUES ('delete', old.id, old.subject, old.predicate, old.claim_text, old.scope);
END;

CREATE TRIGGER IF NOT EXISTS kb_au AFTER UPDATE ON kb_claims BEGIN
    INSERT INTO kb_fts(kb_fts, rowid, subject, predicate, claim_text, scope)
    VALUES ('delete', old.id, old.subject, old.predicate, old.claim_text, old.scope);
    INSERT INTO kb_fts(rowid, subject, predicate, claim_text, scope)
    VALUES (new.id, new.subject, new.predicate, new.claim_text, new.scope);
END;

CREATE TABLE IF NOT EXISTS kb_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_claim_id INTEGER NOT NULL REFERENCES kb_claims(id) ON DELETE CASCADE,
    relation TEXT NOT NULL CHECK (relation IN ('SUPERSEDES', 'SUPPORTS', 'CONTRADICTS', 'DEPENDS_ON')),
    dst_claim_id INTEGER NOT NULL REFERENCES kb_claims(id) ON DELETE CASCADE,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kb_updates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id INTEGER NOT NULL REFERENCES kb_claims(id) ON DELETE CASCADE,
    previous_claim_id INTEGER DEFAULT NULL REFERENCES kb_claims(id) ON DELETE SET NULL,
    change_type TEXT NOT NULL CHECK (change_type IN ('added', 'updated', 'superseded', 'deprecated')),
    summary TEXT NOT NULL,
    source_url TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS watchlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    query TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    source_kind TEXT NOT NULL DEFAULT 'wander' CHECK (source_kind IN ('wander', 'github_release', 'rss', 'webpage')),
    scope TEXT NOT NULL DEFAULT 'global',
    cadence_hours INTEGER NOT NULL DEFAULT 12,
    last_checked_at TEXT DEFAULT NULL,
    last_digest TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_capsules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_family TEXT NOT NULL,
    version INTEGER NOT NULL,
    parent_version INTEGER DEFAULT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    system_preamble TEXT NOT NULL,
    rules_json TEXT NOT NULL DEFAULT '[]',
    exemplars_json TEXT NOT NULL DEFAULT '[]',
    tool_hints_json TEXT NOT NULL DEFAULT '[]',
    eval_score REAL NOT NULL DEFAULT 0.0,
    anchor_score REAL NOT NULL DEFAULT 0.0,
    avg_tokens REAL NOT NULL DEFAULT 0.0,
    promotion_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(model_family, version)
);

CREATE TABLE IF NOT EXISTS playbook_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_family TEXT NOT NULL DEFAULT 'default',
    scope TEXT NOT NULL DEFAULT 'global',
    trigger_pattern TEXT NOT NULL,
    instruction TEXT NOT NULL,
    anti_pattern TEXT NOT NULL DEFAULT '',
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    impressions INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'candidate', 'demoted', 'archived')),
    source_trace_id INTEGER DEFAULT NULL,
    embedding_blob BLOB DEFAULT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS playbook_fts USING fts5(
    trigger_pattern,
    instruction,
    anti_pattern,
    scope,
    content='playbook_rules',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS playbook_ai AFTER INSERT ON playbook_rules BEGIN
    INSERT INTO playbook_fts(rowid, trigger_pattern, instruction, anti_pattern, scope)
    VALUES (new.id, new.trigger_pattern, new.instruction, new.anti_pattern, new.scope);
END;

CREATE TRIGGER IF NOT EXISTS playbook_ad AFTER DELETE ON playbook_rules BEGIN
    INSERT INTO playbook_fts(playbook_fts, rowid, trigger_pattern, instruction, anti_pattern, scope)
    VALUES ('delete', old.id, old.trigger_pattern, old.instruction, old.anti_pattern, old.scope);
END;

CREATE TRIGGER IF NOT EXISTS playbook_au AFTER UPDATE ON playbook_rules BEGIN
    INSERT INTO playbook_fts(playbook_fts, rowid, trigger_pattern, instruction, anti_pattern, scope)
    VALUES ('delete', old.id, old.trigger_pattern, old.instruction, old.anti_pattern, old.scope);
    INSERT INTO playbook_fts(rowid, trigger_pattern, instruction, anti_pattern, scope)
    VALUES (new.id, new.trigger_pattern, new.instruction, new.anti_pattern, new.scope);
END;

CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    model_family TEXT NOT NULL,
    project_scope TEXT NOT NULL DEFAULT 'global',
    task_type TEXT NOT NULL DEFAULT 'general',
    request_summary TEXT NOT NULL,
    compiled_context TEXT NOT NULL DEFAULT '',
    injected_kb_ids_json TEXT NOT NULL DEFAULT '[]',
    injected_rule_ids_json TEXT NOT NULL DEFAULT '[]',
    response_summary TEXT NOT NULL DEFAULT '',
    latency_ms REAL NOT NULL DEFAULT 0.0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    outcome TEXT NOT NULL DEFAULT 'unknown' CHECK (outcome IN ('success', 'failure', 'corrected', 'unknown')),
    feedback_text TEXT NOT NULL DEFAULT '',
    consolidated INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS eval_cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suite TEXT NOT NULL,
    model_family TEXT NOT NULL DEFAULT 'all',
    is_anchor INTEGER NOT NULL DEFAULT 0,
    prompt TEXT NOT NULL,
    context_hints TEXT NOT NULL DEFAULT '',
    expected_rubric TEXT NOT NULL,
    validator_type TEXT NOT NULL DEFAULT 'contains_all' CHECK (validator_type IN ('contains_all', 'regex', 'json_schema', 'llm_rubric')),
    validator_payload_json TEXT NOT NULL DEFAULT '{}',
    source_trace_id INTEGER DEFAULT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_family TEXT NOT NULL,
    baseline_version INTEGER NOT NULL,
    candidate_version INTEGER NOT NULL,
    baseline_score REAL NOT NULL,
    candidate_score REAL NOT NULL,
    anchor_baseline_score REAL NOT NULL,
    anchor_candidate_score REAL NOT NULL,
    baseline_tokens REAL NOT NULL,
    candidate_tokens REAL NOT NULL,
    promoted INTEGER NOT NULL DEFAULT 0,
    critic_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_budget (
    day TEXT PRIMARY KEY,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    research_runs INTEGER NOT NULL DEFAULT 0,
    train_runs INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_kb_claims_status_scope ON kb_claims(status, scope);
CREATE INDEX IF NOT EXISTS idx_kb_claims_subject ON kb_claims(subject);
CREATE INDEX IF NOT EXISTS idx_diary_type_resolved ON diary_entries(entry_type, resolved);
CREATE INDEX IF NOT EXISTS idx_traces_outcome ON traces(outcome, consolidated);
CREATE INDEX IF NOT EXISTS idx_capsules_active ON policy_capsules(model_family, is_active);
