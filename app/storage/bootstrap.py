from pathlib import Path

import psycopg

from domain.db import connection_kwargs


def initialize():
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(**connection_kwargs()) as connection:
        connection.execute(schema)


def main():
    initialize()
    print("Agent storage schema initialized.")


if __name__ == "__main__":
    main()
