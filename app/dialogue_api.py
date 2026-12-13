from datetime import datetime
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app.auth import AuthContext, authenticate
from app.storage import dialogues
from app.storage.errors import StorageError

router = APIRouter(prefix="/dialogues", tags=["dialogues"])


class CreateDialogue(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True,
    )
    title: str = Field(default="Новый диалог", min_length=1, max_length=200)


class DialogueView(BaseModel):
    dialogue_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class DialogueList(BaseModel):
    dialogues: list[DialogueView]


async def storage_call(operation):
    try:
        return await operation
    except StorageError as error:
        raise HTTPException(
            status_code=error.status_code, detail=error.code,
        ) from None
    except psycopg.Error:
        raise HTTPException(
            status_code=503, detail="Dialogue storage unavailable",
        ) from None


@router.post("", status_code=201, response_model=DialogueView)
async def create(
    body: CreateDialogue,
    context: AuthContext = Depends(authenticate),
):
    return await storage_call(
        dialogues.create_dialogue(context.principal, body.title)
    )


@router.get("", response_model=DialogueList)
async def list_owned(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(authenticate),
):
    rows = await storage_call(
        dialogues.list_dialogues(
            context.principal, limit=limit, offset=offset,
        )
    )
    return {"dialogues": rows}


@router.get("/{dialogue_id}", response_model=DialogueView)
async def get_owned(
    dialogue_id: UUID,
    context: AuthContext = Depends(authenticate),
):
    return await storage_call(
        dialogues.get_dialogue(context.principal, dialogue_id)
    )


@router.get("/{dialogue_id}/messages")
async def messages(
    dialogue_id: UUID,
    max_turns: int = Query(default=10, ge=1, le=50),
    context: AuthContext = Depends(authenticate),
):
    history = await storage_call(
        dialogues.get_history(
            context.principal, dialogue_id, max_turns=max_turns,
        )
    )
    return {"dialogue_id": dialogue_id, "messages": history}
