import hashlib
import json
from typing import Literal
from uuid import UUID, uuid4

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from domain.db import connection_kwargs


class TicketDraft(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=5000)
    priority: Literal["P1", "P2", "P3"] = "P3"


def content_hash(content):
    canonical = json.dumps(
        content,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_proposal_router(identity_dependency):
    router = APIRouter(prefix="/ticket-proposals", tags=["proposals"])

    @router.post("", status_code=201)
    def prepare(
        draft: TicketDraft,
        identity=Depends(identity_dependency),
    ):
        content = draft.model_dump()
        with psycopg.connect(
            **connection_kwargs(), row_factory=dict_row
        ) as connection:
            row = connection.execute(
                """
                INSERT INTO domain.ticket_proposals
                    (proposal_id, user_id, tenant_id, payload, content_hash)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING proposal_id, version, payload AS content,
                          content_hash, status, ticket_id
                """,
                (
                    uuid4(),
                    identity["user_id"],
                    identity["tenant_id"],
                    Jsonb(content),
                    content_hash(content),
                ),
            ).fetchone()
        return row

    @router.put("/{proposal_id}")
    def revise(
        proposal_id: UUID,
        draft: TicketDraft,
        identity=Depends(identity_dependency),
    ):
        content = draft.model_dump()
        with psycopg.connect(
            **connection_kwargs(), row_factory=dict_row
        ) as connection:
            proposal = connection.execute(
                """
                SELECT status
                FROM domain.ticket_proposals
                WHERE proposal_id = %s AND user_id = %s AND tenant_id = %s
                FOR UPDATE
                """,
                (
                    proposal_id,
                    identity["user_id"],
                    identity["tenant_id"],
                ),
            ).fetchone()

            if proposal is None:
                raise HTTPException(
                    status_code=404, detail="Proposal not found"
                )
            if proposal["status"] != "pending":
                raise HTTPException(
                    status_code=409, detail="Proposal already submitted"
                )

            row = connection.execute(
                """
                UPDATE domain.ticket_proposals
                SET payload = %s,
                    content_hash = %s,
                    version = version + 1,
                    updated_at = now()
                WHERE proposal_id = %s
                RETURNING proposal_id, version, payload AS content,
                          content_hash, status, ticket_id
                """,
                (Jsonb(content), content_hash(content), proposal_id),
            ).fetchone()
        return row

    return router
