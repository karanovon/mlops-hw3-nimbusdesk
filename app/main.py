from app.trace_api import router as trace_router
from app.memory_api import router as memory_router
from app.dialogue_api import router as dialogue_router
from app.chat_api import ArrivalMiddleware, lifespan, router as chat_router
from app.auth import AuthContext, Principal, authenticate
import os

import psycopg
from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse

app = FastAPI(title="NimbusDesk Agent", lifespan=lifespan)


@app.get("/health/live")
async def live():
    return {"status": "ok"}


@app.get("/health/ready")
async def ready():
    try:
        async with await psycopg.AsyncConnection.connect(
            host=os.environ["POSTGRES_HOST"],
            dbname=os.environ["POSTGRES_DB"],
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            connect_timeout=3,
            options="-c statement_timeout=3000",
        ) as connection:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                )
                row = await cursor.fetchone()
                if row is None:
                    raise RuntimeError("pgvector is not installed")
        return {
            "status": "ok",
            "postgres": "ok",
            "pgvector": row[0],
        }
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "postgres_or_pgvector": "unavailable"},
        )


@app.get("/me", response_model=Principal)
async def me(context: AuthContext = Depends(authenticate)):
    return context.principal

app.add_middleware(ArrivalMiddleware)
app.include_router(chat_router)

app.include_router(dialogue_router)

app.include_router(memory_router)

app.include_router(trace_router)
