from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app.auth import AuthContext, authenticate
from app.knowledge.embeddings import EmbeddingError
from app.memory import store
from app.storage.errors import StorageError

router = APIRouter(prefix='/memories', tags=['memory'])


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)


class CreateMemory(Contract):
    key: str = Field(pattern=r'^[A-Za-z0-9._:-]{1,80}$')
    value: str = Field(min_length=1, max_length=1000)


class UpdateMemory(Contract):
    value: str = Field(min_length=1, max_length=1000)
    version: int = Field(ge=1)


class SearchMemory(Contract):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=5)


async def memory_call(operation):
    try:
        return await operation
    except StorageError as error:
        raise HTTPException(error.status_code, detail=error.code) from None
    except EmbeddingError:
        raise HTTPException(503, detail='memory_embedding_unavailable') from None
    except psycopg.Error:
        raise HTTPException(503, detail='memory_storage_unavailable') from None
    except ValueError:
        raise HTTPException(502, detail='invalid_memory_embedding') from None


@router.post('', status_code=201)
async def create(body: CreateMemory, context: AuthContext = Depends(authenticate)):
    return await memory_call(store.create_memory(context.principal, body.key, body.value))


@router.get('')
async def list_owned(
    limit: int = Query(default=100, ge=1, le=100), offset: int = Query(default=0, ge=0),
    context: AuthContext = Depends(authenticate),
):
    return {'memories': await memory_call(store.list_memories(context.principal, limit=limit, offset=offset))}


@router.post('/search')
async def search(body: SearchMemory, context: AuthContext = Depends(authenticate)):
    return await memory_call(store.search_memories(context.principal, body.query, top_k=body.top_k))


@router.get('/{memory_id}')
async def get_owned(memory_id: UUID, context: AuthContext = Depends(authenticate)):
    return await memory_call(store.get_memory(context.principal, memory_id))


@router.put('/{memory_id}')
async def update(memory_id: UUID, body: UpdateMemory, context: AuthContext = Depends(authenticate)):
    return await memory_call(store.update_memory(context.principal, memory_id, body.value, body.version))


@router.delete('/{memory_id}')
async def delete(
    memory_id: UUID, version: int = Query(ge=1), context: AuthContext = Depends(authenticate),
):
    return await memory_call(store.delete_memory(context.principal, memory_id, version))
