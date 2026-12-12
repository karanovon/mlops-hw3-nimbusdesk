import os

import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI(title="NimbusDesk Agent")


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
