import json
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from domain.db import connection_kwargs

ROOT = Path(__file__).resolve().parents[1]


def main():
    state = json.loads(
        (ROOT / "data/service_state.json").read_text(encoding="utf-8")
    )

    with psycopg.connect(**connection_kwargs()) as connection:
        # Serialize concurrent seed runs within the transaction.
        connection.execute("SELECT pg_advisory_xact_lock(3001)")
        connection.execute(
            (ROOT / "domain/schema.sql").read_text(encoding="utf-8")
        )

        for account in state["accounts"]:
            connection.execute(
                """
                INSERT INTO domain.accounts (tenant_id, payload)
                VALUES (%s, %s)
                ON CONFLICT (tenant_id) DO NOTHING
                """,
                (account["tenant_id"], Jsonb(account)),
            )

        for identity in state["identities"]:
            connection.execute(
                """
                INSERT INTO domain.identities (user_id, tenant_id, role)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO NOTHING
                """,
                (
                    identity["user_id"],
                    identity["tenant_id"],
                    identity["role"],
                ),
            )

        for status in state["service_statuses"]:
            connection.execute(
                """
                INSERT INTO domain.service_statuses
                    (service_id, region, payload)
                VALUES (%s, %s, %s)
                ON CONFLICT (service_id, region) DO NOTHING
                """,
                (status["service_id"], status["region"], Jsonb(status)),
            )

        for ticket in state["tickets"]:
            connection.execute(
                """
                INSERT INTO domain.tickets
                    (ticket_id, user_id, tenant_id, payload)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (ticket_id) DO NOTHING
                """,
                (
                    ticket["ticket_id"],
                    ticket["user_id"],
                    ticket["tenant_id"],
                    Jsonb(ticket),
                ),
            )

        counts = connection.execute(
            """
            SELECT
                (SELECT count(*) FROM domain.accounts) AS accounts,
                (SELECT count(*) FROM domain.identities) AS identities,
                (SELECT count(*) FROM domain.service_statuses) AS statuses,
                (SELECT count(*) FROM domain.tickets) AS tickets
            """
        ).fetchone()

    print(
        f"Seed committed: accounts={counts[0]}, identities={counts[1]}, "
        f"statuses={counts[2]}, tickets={counts[3]}"
    )


if __name__ == "__main__":
    main()
