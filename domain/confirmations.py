from typing import Annotated, Literal
from uuid import UUID, uuid4

import psycopg
from fastapi import APIRouter, Depends, Header, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from domain.db import connection_kwargs
from domain.proposals import content_hash


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(strict=True, gt=0)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")


class CreationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    proposal_id: str = Field(pattern=r"^[a-f0-9-]{36}$")
    proposal_version: int = Field(gt=0)
    ticket_id: str = Field(pattern=r"^T-[a-f0-9]{32}$")
    status: Literal["created"]


def build_confirmation_router(identity_dependency):
    router = APIRouter(prefix="/ticket-proposals", tags=["confirmations"])

    @router.post("/{proposal_id}/confirm", response_model=CreationResult)
    def confirm(
        proposal_id: UUID,
        confirmation: Confirmation,
        idempotency_key: Annotated[
            str,
            Header(
                alias="Idempotency-Key",
                min_length=1,
                max_length=128,
                pattern=r"^[A-Za-z0-9._:-]+$",
            ),
        ],
        identity=Depends(identity_dependency),
    ):
        request_hash = content_hash({
            "operation": "confirm_ticket",
            "proposal_id": str(proposal_id),
            **confirmation.model_dump(),
        })
        lock_scope = content_hash({
            "tenant_id": identity["tenant_id"],
            "user_id": identity["user_id"],
            "idempotency_key": idempotency_key,
        })
        scope = (
            identity["tenant_id"],
            identity["user_id"],
            idempotency_key,
        )

        with psycopg.connect(
            **connection_kwargs(), row_factory=dict_row
        ) as connection:
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (lock_scope,),
            )

            previous = connection.execute(
                """
                SELECT request_hash, response
                FROM domain.ticket_confirmations
                WHERE tenant_id = %s AND user_id = %s
                  AND idempotency_key = %s
                """,
                scope,
            ).fetchone()

            if previous is not None:
                if previous["request_hash"] != request_hash:
                    raise HTTPException(
                        status_code=409,
                        detail="Idempotency key reused with different content",
                    )
                return previous["response"]

            proposal = connection.execute(
                """
                SELECT version, content_hash, payload, status, ticket_id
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

            if (
                proposal["version"] != confirmation.version
                or proposal["content_hash"] != confirmation.content_hash
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Proposal changed; review and confirm current version",
                )

            ticket_id = proposal["ticket_id"]
            if proposal["status"] == "pending":
                ticket_id = f"T-{uuid4().hex}"
                ticket = {
                    **proposal["payload"],
                    "ticket_id": ticket_id,
                    "user_id": identity["user_id"],
                    "tenant_id": identity["tenant_id"],
                    "status": "open",
                }
                connection.execute(
                    """
                    INSERT INTO domain.tickets
                        (ticket_id, user_id, tenant_id, payload)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        ticket_id,
                        identity["user_id"],
                        identity["tenant_id"],
                        Jsonb(ticket),
                    ),
                )
                connection.execute(
                    """
                    UPDATE domain.ticket_proposals
                    SET status = 'created', ticket_id = %s, updated_at = now()
                    WHERE proposal_id = %s
                    """,
                    (ticket_id, proposal_id),
                )

            result = {
                "proposal_id": str(proposal_id),
                "proposal_version": proposal["version"],
                "ticket_id": ticket_id,
                "status": "created",
            }

            connection.execute(
                """
                INSERT INTO domain.ticket_confirmations
                    (tenant_id, user_id, idempotency_key, request_hash,
                     proposal_id, ticket_id, response)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    *scope,
                    request_hash,
                    proposal_id,
                    ticket_id,
                    Jsonb(result),
                ),
            )

        return result

    return router
