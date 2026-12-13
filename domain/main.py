from domain.confirmations import build_confirmation_router
from domain.proposals import build_proposal_router
import os
from typing import Literal

import psycopg
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg.rows import dict_row

from domain.db import connection_kwargs

app = FastAPI(title="NimbusDesk Domain API")
bearer = HTTPBearer(auto_error=False)

USERS = ("alice", "anton", "olga", "boris")
TOKENS = {user: os.environ[f"TOKEN_{user.upper()}"] for user in USERS}

if any(not token.strip() for token in TOKENS.values()):
    raise RuntimeError("All identity tokens must be configured")
if len(set(TOKENS.values())) != len(USERS):
    raise RuntimeError("Identity tokens must be unique")


def fetch_one(query, params=()):
    with psycopg.connect(
        **connection_kwargs(), row_factory=dict_row
    ) as connection:
        return connection.execute(query, params).fetchone()


@app.exception_handler(psycopg.Error)
async def database_error(request, exc):
    return JSONResponse(
        status_code=503,
        content={"detail": "Database unavailable"},
    )


def current_identity(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
):
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = next(
        (
            user
            for user, token in TOKENS.items()
            if token == credentials.credentials
        ),
        None,
    )
    if user_id is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    identity = fetch_one(
        """
        SELECT user_id, tenant_id, role
        FROM domain.identities
        WHERE user_id = %s
        """,
        (user_id,),
    )
    if identity is None:
        raise HTTPException(status_code=401, detail="Unknown identity")
    return identity


@app.get("/health/live")
def live():
    return {"status": "ok"}


@app.get("/health/ready")
def ready():
    fetch_one("SELECT 1")
    return {"status": "ok", "postgres": "ok"}


@app.get("/me")
def me(identity=Depends(current_identity)):
    return identity


@app.get("/account")
def account(identity=Depends(current_identity)):
    row = fetch_one(
        "SELECT payload FROM domain.accounts WHERE tenant_id = %s",
        (identity["tenant_id"],),
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Account not found")
    return row["payload"]


@app.get("/services/{service_id}/status")
def service_status(
    service_id: Literal["upload", "auth", "search"],
    identity=Depends(current_identity),
):
    row = fetch_one(
        """
        SELECT s.payload
        FROM domain.service_statuses AS s
        JOIN domain.accounts AS a
          ON a.payload->>'region' = s.region
        WHERE a.tenant_id = %s AND s.service_id = %s
        """,
        (identity["tenant_id"], service_id),
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Service status not found")
    return row["payload"]


@app.get("/tickets/{ticket_id}")
def ticket(ticket_id: str, identity=Depends(current_identity)):
    row = fetch_one(
        """
        SELECT payload
        FROM domain.tickets
        WHERE ticket_id = %s
          AND tenant_id = %s
          AND (user_id = %s OR %s = 'operator')
        """,
        (
            ticket_id,
            identity["tenant_id"],
            identity["user_id"],
            identity["role"],
        ),
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return row["payload"]


app.include_router(build_proposal_router(current_identity))


app.include_router(build_confirmation_router(current_identity))
