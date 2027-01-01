"""MySQL transaction execution and connection-level memory sampling."""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from statistics import mean
from threading import Event
from urllib.parse import unquote, urlsplit

import pymysql
import sqlglot
from pymysql.cursors import SSCursor
from sqlglot import exp

from Generation.tools.database import MySQLConnection, physical_sql

INTERVAL_MS = 2.
MIB = 1024 ** 2
QUERY = "SELECT TOTAL_MEMORY FROM performance_schema.threads WHERE THREAD_ID=%s"


def observer_options(workload, credentials):
    options = {key: workload.options[key] for key in ('host', 'port', 'user', 'password')}
    return {**options, **credentials, 'autocommit': True, 'connect_timeout': 5, 'read_timeout': 5, 'write_timeout': 5}


@contextmanager
def session_memory_sampler(workload, credentials):
    with closing(pymysql.connect(**observer_options(workload, credentials))) as observer:
        with observer.cursor() as cursor:
            cursor.execute("SELECT THREAD_ID, INSTRUMENTED FROM performance_schema.threads WHERE PROCESSLIST_ID=%s",
                           (workload.raw.thread_id(),))
            thread = cursor.fetchone()
            if not thread or thread[1] != "YES":
                raise RuntimeError("MySQL workload connection is not instrumented")
            cursor.execute(
                "SELECT COUNT(*) FROM performance_schema.setup_instruments "
                "WHERE NAME LIKE 'memory/%' AND ENABLED='YES'"
            )
            enabled, = cursor.fetchone()
            if not enabled:
                raise RuntimeError("No MySQL memory instruments are enabled")

        ready, stop = Event(), Event()
        samples = []

        def sample():
            try:
                with observer.cursor() as cursor:
                    while not stop.is_set():
                        start = time.monotonic_ns()
                        cursor.execute(QUERY, (thread[0],))
                        row = cursor.fetchone()
                        end = time.monotonic_ns()
                        if not row or row[0] is None or row[0] < 0:
                            raise RuntimeError("Invalid MySQL TOTAL_MEMORY sample")
                        samples.append((start, end, int(row[0])))
                        ready.set()
                        elapsed = (end - start) / 1e9
                        stop.wait(max(0, INTERVAL_MS / 1000 - elapsed))
            finally:
                ready.set()

        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(sample)
            try:
                if not ready.wait(6):
                    raise TimeoutError("MySQL session memory sampler did not start")
                if pending.done():
                    pending.result()
                yield {"query": QUERY, "interval_ms": INTERVAL_MS, "thread_id": thread[0],
                       "connection_id": workload.raw.thread_id(), "enabled_memory_instruments": enabled,
                       "samples_start_ns_end_ns_bytes": samples}
            finally:
                stop.set()
                pending.result(timeout=6)


def summarize_session_memory(sampler, replays):
    samples = sampler["samples_start_ns_end_ns_bytes"]
    windows = [[] for _ in replays]
    index = 0
    for start, end, value in samples:
        while index < len(replays) and end > replays[index]["end_ns"]:
            index += 1
        if index == len(replays):
            break
        if start >= replays[index]["begin_ns"]:
            windows[index].append(value)
    active = [value for window in windows for value in window]
    idle = [value for _, end, value in samples if end < replays[0]["begin_ns"]]
    covered = sum(bool(window) for window in windows)
    if len(active) < 2 or covered * 2 < len(windows) or not idle:
        raise RuntimeError(f"Insufficient MySQL session memory evidence: {len(active)} samples, "
                           f"{covered}/{len(windows)} replays")
    return {
        "session_memory_mean_mib": mean(active) / MIB,
        "session_memory_peak_sample_mib": max(active) / MIB,
        "session_memory_idle_mib": mean(idle) / MIB,
        "session_memory_active_samples": len(active),
        "session_memory_sum_bytes": sum(active),
        "session_memory_sampled_replays": covered,
    }, [mean(window) / MIB if window else None for window in windows]


class ResourceMySQLConnection(MySQLConnection):
    def __init__(self, dsn, timeout_sec):
        url = urlsplit(dsn)
        self.options = {
            'host': url.hostname or 'localhost', 'port': url.port or 3306,
            'user': unquote(url.username or ''), 'password': unquote(url.password or ''),
            'database': unquote(url.path.lstrip('/')), 'charset': 'utf8mb4',
            'connect_timeout': 10, 'read_timeout': math.ceil(timeout_sec + 10),
            'write_timeout': math.ceil(timeout_sec + 10), 'autocommit': True,
        }
        self.raw = pymysql.connect(**self.options)
        try:
            self.execute('SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED').close()
            self.execute("SET SESSION time_zone = '+00:00'").close()
        except BaseException:
            self.close()
            raise


def fetch_one(conn, query):
    with conn.execute(query) as cursor:
        return cursor.fetchone()


def configure_mysql(conn, credentials, timeout_sec):
    session_id, identity, handling, instrumentation = fetch_one(
        conn, 'SELECT CONNECTION_ID(), @@server_uuid, @@thread_handling, @@performance_schema')
    if handling != 'one-thread-per-connection' or not instrumentation or session_id != conn.raw.thread_id():
        raise RuntimeError('MySQL cannot map the connection to a stable Linux thread')
    conn.execute('SET SESSION innodb_lock_wait_timeout=2').close()
    conn.execute('SET SESSION max_execution_time=%s', (math.ceil(timeout_sec * 1000),)).close()
    variables = ('sql_mode', 'innodb_buffer_pool_size', 'sort_buffer_size',
                 'join_buffer_size', 'tmp_table_size', 'max_heap_table_size',
                 'max_execution_time', 'innodb_lock_wait_timeout')
    values = fetch_one(conn, 'SELECT ' + ', '.join('@@' + name for name in variables))
    with pymysql.connect(**observer_options(conn, credentials)) as observer:
        with observer.cursor() as cursor:
            deadline = time.monotonic() + 20.
            while True:
                cursor.execute(
                    "SELECT PROCESSLIST_ID, THREAD_OS_ID FROM performance_schema.threads "
                    "WHERE NAME='thread/sql/one_connection' AND PROCESSLIST_ID IS NOT NULL "
                    "AND PROCESSLIST_ID<>CONNECTION_ID()")
                foreground = dict(cursor.fetchall())
                task_id = foreground.pop(session_id, None)
                if task_id and not foreground:
                    return task_id, identity, dict(zip(variables, values))
                if time.monotonic() >= deadline:
                    raise RuntimeError('Expected one identifiable MySQL workload connection; '
                                       f'target thread visible={bool(task_id)}, other clients={len(foreground)}')
                time.sleep(.25)


def translate_mysql(statement):
    tree = sqlglot.parse_one(statement, read='postgres')
    for node in tree.walk():
        if isinstance(node, (exp.Filter, exp.MaterializedProperty, exp.JSONBObjectAgg,
                             exp.JSONBExtract, exp.JSONBExtractScalar)):
            raise ValueError('Use a portable MySQL expression instead of ' + type(node).__name__)
        if isinstance(node, exp.Anonymous) and node.name.upper().startswith('JSONB'):
            raise ValueError('PostgreSQL JSONB functions cannot run in MySQL')
        if isinstance(node, exp.Distinct) and any(isinstance(x, exp.Tuple) for x in node.expressions):
            raise ValueError('Use a grouped subquery for portable composite distinct counts')
        if isinstance(node, exp.CTE) and node.args.get('materialized') is not None:
            raise ValueError('MySQL CTEs cannot use PostgreSQL materialization syntax')
    return physical_sql(statement, 'mysql')


def mysql_cursor(conn, kind):
    return conn.raw.cursor(SSCursor) if kind == 'SELECT' else conn.raw.cursor()


@contextmanager
def mysql_deadline(conn, seconds):
    try:
        with conn.statement_deadline(seconds) as state:
            try:
                yield
            except pymysql.MySQLError as exc:
                if state['expired']:
                    raise TimeoutError('MySQL statement/full-fetch deadline exceeded') from exc
                raise
    except pymysql.OperationalError as exc:
        if exc.args and exc.args[0] in (1317, 3024):
            raise TimeoutError('MySQL statement/full-fetch deadline exceeded') from exc
        raise
