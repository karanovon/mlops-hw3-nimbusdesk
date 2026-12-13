import psycopg
from psycopg.rows import dict_row

from app.knowledge.chunking import chunker_version
from domain.db import connection_kwargs


ELIGIBLE_CHUNKS_SQL = """
    SELECT
        d.document_id,
        d.version,
        d.title,
        d.scope,
        d.tenant_id,
        d.source_kind,
        c.chunker_version,
        c.chunk_id,
        c.start_offset,
        c.end_offset,
        c.content
    FROM knowledge.chunks AS c
    JOIN knowledge.documents AS d
      ON d.document_id = c.document_id AND d.version = c.version
    WHERE d.status = 'current'
      AND c.chunker_version = %s
      AND (
          d.scope = 'public'
          OR (
              d.tenant_id = %s
              AND (
                  d.scope = 'tenant'
                  OR (d.scope = 'operator' AND %s = 'operator')
              )
          )
      )
"""


def access_parameters(*, tenant_id, role):
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("Trusted tenant_id is required")
    if role not in {"user", "operator"}:
        raise ValueError("Unknown role")
    return (chunker_version(), tenant_id, role)


def list_accessible_chunks(*, tenant_id, role):
    parameters = access_parameters(tenant_id=tenant_id, role=role)

    with psycopg.connect(
        **connection_kwargs(), row_factory=dict_row
    ) as connection:
        return connection.execute(
            ELIGIBLE_CHUNKS_SQL
            + " ORDER BY d.document_id, d.version, c.chunk_id",
            parameters,
        ).fetchall()
