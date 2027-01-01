"""Database connections, dialects and instance pool configuration."""

import math
from contextlib import contextmanager
from threading import Timer
from typing import Any
from urllib.parse import unquote, urlsplit

import psycopg
import sqlglot
from psycopg.conninfo import conninfo_to_dict
from pydantic import BaseModel, ConfigDict
from sqlglot.errors import ErrorLevel


def engine(dsn):
    scheme = urlsplit(dsn).scheme
    if scheme in {'postgresql', 'postgres'}:
        return 'postgres'
    if scheme in {'mysql', 'mysql+pymysql'}:
        return 'mysql'
    raise ValueError('database DSN must use postgresql:// or mysql://')


def identifier(*parts, backend='postgres'):
    mark = '`' if backend == 'mysql' else '"'
    return '.'.join(mark+str(p).replace(mark, mark*2)+mark for p in parts)


def physical_sql(text, backend):
    if backend == 'postgres':
        return text
    return sqlglot.transpile(text, read='postgres', write='mysql',
                            unsupported_level=ErrorLevel.RAISE)[0]


class MySQLConnection:
    backend = 'mysql'

    def __init__(self, dsn, connect_timeout=10, autocommit=False, local_infile=False):
        import pymysql
        from pymysql.constants import CLIENT
        parsed = urlsplit(dsn)
        self.options = dict(host=parsed.hostname or 'localhost', port=parsed.port or 3306,
            user=unquote(parsed.username or ''), password=unquote(parsed.password or ''),
            database=unquote(parsed.path.lstrip('/')) or None, charset='utf8mb4',
            connect_timeout=max(1, math.ceil(connect_timeout)),
            client_flag=CLIENT.FOUND_ROWS, autocommit=autocommit, local_infile=local_infile)
        self.raw = pymysql.connect(**self.options)
        self.execute('SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED').close()
        self.execute("SET SESSION time_zone = '+00:00'").close()

    @property
    def closed(self):
        return not self.raw.open

    def execute(self, query, parameters=None):
        cursor = self.raw.cursor()
        try:
            cursor.execute(query, parameters)
        except BaseException:
            cursor.close()
            raise
        return cursor

    def executemany(self, query, rows):
        with self.raw.cursor() as cursor:
            return cursor.executemany(query, rows)

    def rollback(self): self.raw.rollback()
    def commit(self): self.raw.commit()
    def close(self): self.raw.close()

    @contextmanager
    def transaction(self):
        self.raw.begin()
        try:
            yield
        except BaseException:
            self.rollback()
            raise
        else:
            self.commit()

    @contextmanager
    def statement_deadline(self, seconds):
        import pymysql
        connection_id = int(self.raw.thread_id())
        state = {'expired': False, 'cancel_error': None}
        def cancel():
            state['expired'] = True
            options = dict(self.options, connect_timeout=2, read_timeout=2, write_timeout=2)
            try:
                with pymysql.connect(**options) as helper:
                    with helper.cursor() as cursor:
                        cursor.execute(f'KILL QUERY {connection_id}')
            except Exception as exc:
                state['cancel_error'] = type(exc).__name__
                self.raw.close()
        timer = Timer(max(.001, seconds), cancel)
        timer.daemon = True
        timer.start()
        try:
            yield state
        finally:
            timer.cancel()
            timer.join()
        if state['expired']:
            raise pymysql.OperationalError(1317, 'statement deadline exceeded')


MEASUREMENT_PROTOCOL = 'client_wall'


class DatabaseSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    database_schema: str
    sandbox_dsn: str
    database_pool_dsns: str | None = None
    prefer_ipv4_loopback: bool = True


class Database:
    def __init__(self, settings: DatabaseSettings) -> None:
        self.settings = settings
        self.connection: psycopg.Connection[Any] | None = None

    def open(self) -> None:
        if self.connection is None or self.connection.closed:
            kwargs = {"connect_timeout": 10}
            budget = getattr(self.settings, "_run_budget", None)
            if budget is not None:
                kwargs["connect_timeout"] = max(1, math.ceil(min(10, budget.require())))
            if engine(self.settings.sandbox_dsn) == 'mysql':
                self.connection = MySQLConnection(self.settings.sandbox_dsn, **kwargs)
                return
            if (self.settings.prefer_ipv4_loopback
                    and conninfo_to_dict(self.settings.sandbox_dsn).get("host", "").lower() == "localhost"):
                kwargs["hostaddr"] = "127.0.0.1"
            self.connection = psycopg.connect(self.settings.sandbox_dsn, **kwargs)

    def close(self) -> None:
        if self.connection is not None and not self.connection.closed:
            self.connection.close()
        self.connection = None


def _split_dsns(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.replace("\n", ";").split(";") if item.strip()]


def resolve_pool_dsns(settings: DatabaseSettings) -> list[str]:
    """Resolve the configured pool DSNs, or the single sandbox DSN."""
    return _split_dsns(settings.database_pool_dsns) or [settings.sandbox_dsn]


def load_postgres_profile(settings, schema):
    database = Database(settings.model_copy(update={"sandbox_dsn": resolve_pool_dsns(settings)[0]}))
    try:
        database.open()
        return read_postgres_profile(database.connection, settings, schema, include_scale=True)
    finally:
        database.close()


def read_postgres_profile(connection, settings, schema, *, include_scale):
    rows = connection.execute(
        "SELECT tablename, attname, null_frac, n_distinct, "
        "to_json(histogram_bounds), to_json(most_common_vals) "
        "FROM pg_stats WHERE schemaname = %s AND tablename = ANY(%s)",
        (schema.schema_name or "tpcc", [table.name for table in schema.tables]),
    ).fetchall()
    eligible = {f"{c.table}.{c.name}" for c in schema.columns
        if any(t in c.data_type.upper() for t in ("INT", "NUMERIC", "DECIMAL", "REAL", "DOUBLE", "DATE", "TIME"))}
    columns = {}
    for table, column, null_fraction, distinct, histogram, common in rows:
        key = f"{table}.{column}"
        if key not in eligible:
            continue
        values = histogram or []
        columns[key] = {"null_fraction": null_fraction, "n_distinct": distinct,
            "sample_lower": values[0] if values else None,
            "sample_upper": values[-1] if values else None,
            "common_values": (common or [])[:3]}
    scale = {}
    if include_scale:
        table_rows = connection.execute(
            'SELECT c.relname, c.reltuples FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace '
            'WHERE n.nspname=%s AND c.relname=ANY(%s)',
            (schema.schema_name or 'tpcc', [t.name for t in schema.tables])).fetchall()
        scale = {name: max(0, int(rows)) for name, rows in table_rows}
        missing = {t.name for t in schema.tables} - scale.keys()
        if missing:
            raise ValueError(f"Missing benchmark tables in {schema.schema_name}: {', '.join(sorted(missing))}")
    return {"source": "live PostgreSQL pg_stats", "columns": columns, "estimated_table_rows": scale,
            'backend': 'postgres', 'measurement_protocol': MEASUREMENT_PROTOCOL,
            "caveat": "sampled statistics, not exact bounds or proof a combined predicate matches rows"}
