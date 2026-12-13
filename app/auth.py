import os
from dataclasses import dataclass, field
from typing import Literal

import httpx
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError

bearer = HTTPBearer(auto_error=False)


class Principal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: str = Field(min_length=1, max_length=100)
    tenant_id: str = Field(min_length=1, max_length=100)
    role: Literal["user", "operator"]


@dataclass(frozen=True)
class AuthContext:
    principal: Principal
    token: str = field(repr=False)


async def domain_client():
    async with httpx.AsyncClient(
        base_url=os.environ["DOMAIN_API_URL"],
        timeout=5.0,
    ) as client:
        yield client


async def authenticate(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    client: httpx.AsyncClient = Depends(domain_client),
):
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        response = await client.get(
            "/me",
            headers={"Authorization": f"Bearer {credentials.credentials}"},
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504, detail="Identity service timed out"
        ) from None
    except httpx.RequestError:
        raise HTTPException(
            status_code=503, detail="Identity service unavailable"
        ) from None

    if response.status_code == 401:
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if response.status_code == 403:
        raise HTTPException(status_code=403, detail="Access denied")
    if response.status_code == 429:
        raise HTTPException(
            status_code=503, detail="Identity service overloaded"
        )
    if response.status_code != 200:
        raise HTTPException(
            status_code=502, detail="Identity service error"
        )

    try:
        principal = Principal.model_validate(response.json())
    except (ValueError, ValidationError):
        raise HTTPException(
            status_code=502, detail="Invalid identity service response"
        ) from None

    return AuthContext(
        principal=principal,
        token=credentials.credentials,
    )
