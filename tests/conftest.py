import importlib
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from domain.db import connection_kwargs
from domain.seed import main as seed


@pytest.fixture
def client(monkeypatch):
    database_name = f"nimbusdesk_test_{uuid4().hex}"
    admin_kwargs = connection_kwargs()

    with psycopg.connect(**admin_kwargs, autocommit=True) as admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name))
        )
        try:
            monkeypatch.setenv("POSTGRES_DB", database_name)
            for user in ("ALICE", "ANTON", "OLGA", "BORIS"):
                monkeypatch.setenv(f"TOKEN_{user}", f"test-only-{user.lower()}")

            seed()
            module = importlib.import_module("domain.main")

            with TestClient(module.app) as test_client:
                yield test_client
        finally:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(
                    sql.Identifier(database_name)
                )
            )


def auth(user):
    return {"Authorization": f"Bearer test-only-{user}"}
