"""Postgres access for the platform. One short-lived connection per call: serverless functions hold no pool."""
import os
from contextlib import contextmanager
from pathlib import Path
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA = Path(__file__).with_name('schema.sql')


def url():
    value = os.getenv('DATABASE_URL') or os.getenv('POSTGRES_URL')
    if not value:
        raise RuntimeError('DATABASE_URL is not configured')
    return value


@contextmanager
def connect():
    # prepare_threshold=None: the Neon pooler runs in transaction mode, which cannot keep prepared statements.
    with psycopg.connect(url(), row_factory=dict_row, prepare_threshold=None, connect_timeout=10) as conn:
        yield conn


def one(sql, params=()):
    with connect() as c:
        return c.execute(sql, params).fetchone()


def all_rows(sql, params=()):
    with connect() as c:
        return c.execute(sql, params).fetchall()


def run(sql, params=()):
    with connect() as c:
        c.execute(sql, params)


def migrate():
    # schema.sql first, then each slice's own file in studio/migrations, in name order.
    with connect() as c:
        for path in [SCHEMA, *sorted(SCHEMA.with_name('migrations').glob('*.sql'))]:
            c.execute(path.read_text())


__all__ = ['connect', 'one', 'all_rows', 'run', 'migrate', 'Jsonb']
