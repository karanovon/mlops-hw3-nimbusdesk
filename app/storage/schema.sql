CREATE SCHEMA IF NOT EXISTS agent;

CREATE TABLE IF NOT EXISTS agent.dialogues (
    dialogue_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT 'Новый диалог',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (dialogue_id, user_id, tenant_id),
    CHECK (char_length(title) BETWEEN 1 AND 200)
);

CREATE INDEX IF NOT EXISTS agent_dialogues_owner
    ON agent.dialogues (tenant_id, user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS agent.requests (
    request_id UUID PRIMARY KEY,
    dialogue_id UUID NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    payload_hash TEXT NOT NULL CHECK (payload_hash ~ '^[a-f0-9]{64}$'),
    question TEXT NOT NULL,
    state TEXT NOT NULL
        CHECK (state IN ('running', 'completed', 'cancelled', 'failed')),
    answer TEXT NOT NULL DEFAULT '',
    configuration JSONB NOT NULL
        CHECK (jsonb_typeof(configuration) = 'object'),
    config_version TEXT NOT NULL,
    config_hash TEXT NOT NULL CHECK (config_hash ~ '^[a-f0-9]{64}$'),
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(metrics) = 'object'),
    error_code TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    deadline_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    UNIQUE (tenant_id, user_id, idempotency_key),
    UNIQUE (request_id, dialogue_id),
    FOREIGN KEY (dialogue_id, user_id, tenant_id)
        REFERENCES agent.dialogues(dialogue_id, user_id, tenant_id),
    CHECK (char_length(idempotency_key) BETWEEN 1 AND 128),
    CHECK (char_length(question) BETWEEN 1 AND 3000),
    CHECK (
        (state = 'running' AND finished_at IS NULL AND error_code IS NULL)
        OR
        (state = 'completed' AND finished_at IS NOT NULL AND error_code IS NULL)
        OR
        (state IN ('cancelled', 'failed')
            AND finished_at IS NOT NULL AND error_code IS NOT NULL)
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS agent_one_running_request
    ON agent.requests (dialogue_id)
    WHERE state = 'running';

CREATE TABLE IF NOT EXISTS agent.messages (
    message_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dialogue_id UUID NOT NULL,
    request_id UUID NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL CHECK (char_length(content) > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (request_id, role),
    FOREIGN KEY (request_id, dialogue_id)
        REFERENCES agent.requests(request_id, dialogue_id)
);

CREATE TABLE IF NOT EXISTS agent.events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES agent.requests(request_id),
    event_type TEXT NOT NULL,
    elapsed_ms DOUBLE PRECISION NOT NULL CHECK (elapsed_ms >= 0),
    payload JSONB NOT NULL CHECK (jsonb_typeof(payload) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS agent_events_request
    ON agent.events (request_id, event_id);

ALTER TABLE agent.requests ADD COLUMN IF NOT EXISTS response JSONB
    NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(response) = 'object');


CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS memory;

CREATE TABLE IF NOT EXISTS memory.facts (
    memory_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    memory_key TEXT NOT NULL CHECK (memory_key ~ '^[A-Za-z0-9._:-]{1,80}$'),
    content TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    deleted BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (tenant_id, user_id, memory_key),
    CHECK ((deleted AND content = '') OR (NOT deleted AND char_length(content) BETWEEN 1 AND 1000))
);

CREATE TABLE IF NOT EXISTS memory.embeddings (
    memory_id UUID NOT NULL REFERENCES memory.facts(memory_id),
    version INTEGER NOT NULL CHECK (version > 0),
    profile_id TEXT NOT NULL CHECK (profile_id ~ '^[a-f0-9]{64}$'),
    embedding vector(1536) NOT NULL,
    PRIMARY KEY (memory_id, version, profile_id)
);
