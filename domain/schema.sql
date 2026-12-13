CREATE SCHEMA IF NOT EXISTS domain;

CREATE TABLE IF NOT EXISTS domain.accounts (
    tenant_id TEXT PRIMARY KEY,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS domain.identities (
    user_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES domain.accounts(tenant_id),
    role TEXT NOT NULL CHECK (role IN ('user', 'operator')),
    UNIQUE (user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS domain.service_statuses (
    service_id TEXT NOT NULL,
    region TEXT NOT NULL,
    payload JSONB NOT NULL,
    PRIMARY KEY (service_id, region)
);

CREATE TABLE IF NOT EXISTS domain.tickets (
    ticket_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL REFERENCES domain.accounts(tenant_id),
    payload JSONB NOT NULL,
    FOREIGN KEY (user_id, tenant_id)
        REFERENCES domain.identities(user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS domain.ticket_proposals (
    proposal_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    payload JSONB NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'created')),
    ticket_id TEXT REFERENCES domain.tickets(ticket_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (user_id, tenant_id)
        REFERENCES domain.identities(user_id, tenant_id),
    CHECK (
        (status = 'pending' AND ticket_id IS NULL)
        OR (status = 'created' AND ticket_id IS NOT NULL)
    )
);

CREATE TABLE IF NOT EXISTS domain.ticket_confirmations (
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    proposal_id UUID NOT NULL
        REFERENCES domain.ticket_proposals(proposal_id),
    ticket_id TEXT NOT NULL REFERENCES domain.tickets(ticket_id),
    response JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, user_id, idempotency_key),
    FOREIGN KEY (user_id, tenant_id)
        REFERENCES domain.identities(user_id, tenant_id)
);
