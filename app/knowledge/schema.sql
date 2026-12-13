CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS knowledge;

CREATE TABLE IF NOT EXISTS knowledge.documents (
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL CHECK (version > 0),
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    tenant_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('current', 'obsolete')),
    source_kind TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, version),
    CHECK (
        (scope = 'public' AND tenant_id IS NULL)
        OR (scope IN ('tenant', 'operator') AND tenant_id IS NOT NULL)
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS knowledge_one_current_version
    ON knowledge.documents (document_id)
    WHERE status = 'current';

CREATE TABLE IF NOT EXISTS knowledge.chunks (
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    chunker_version TEXT NOT NULL,
    chunk_id INTEGER NOT NULL CHECK (chunk_id >= 0),
    start_offset INTEGER NOT NULL CHECK (start_offset >= 0),
    end_offset INTEGER NOT NULL,
    content TEXT NOT NULL,
    PRIMARY KEY (document_id, version, chunker_version, chunk_id),
    FOREIGN KEY (document_id, version)
        REFERENCES knowledge.documents(document_id, version),
    CHECK (end_offset > start_offset),
    CHECK (char_length(content) = end_offset - start_offset)
);

CREATE TABLE IF NOT EXISTS knowledge.embedding_profiles (
    index_id TEXT PRIMARY KEY,
    configuration JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS knowledge.embedding_batches (
    batch_id UUID PRIMARY KEY,
    index_id TEXT NOT NULL REFERENCES knowledge.embedding_profiles(index_id),
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    chunk_count INTEGER NOT NULL CHECK (chunk_count > 0),
    duration_ms DOUBLE PRECISION NOT NULL CHECK (duration_ms >= 0),
    provider_request_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS knowledge.chunk_embeddings (
    index_id TEXT NOT NULL REFERENCES knowledge.embedding_profiles(index_id),
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    chunker_version TEXT NOT NULL,
    chunk_id INTEGER NOT NULL,
    source_hash TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    batch_id UUID NOT NULL REFERENCES knowledge.embedding_batches(batch_id),
    PRIMARY KEY (index_id, document_id, version, chunker_version, chunk_id),
    FOREIGN KEY (document_id, version, chunker_version, chunk_id)
        REFERENCES knowledge.chunks
            (document_id, version, chunker_version, chunk_id)
);
