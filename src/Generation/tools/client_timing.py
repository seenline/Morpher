"""Cross-engine client timing and MySQL metadata/plan adaptation.

The client_wall protocol executes real SQL and drains SELECT results on both
engines. EXPLAIN plans are collected separately, never timed as execution.
Canonical SQL and the exact executed dialect SQL are both retained in evidence.
"""
import json
import math
import time
from contextlib import contextmanager
from threading import Timer
from uuid import uuid4

from Generation.semantic_review.rules import transaction_closure_violations
from Generation.tools.database import engine, identifier, physical_sql
from Generation.semantic_review.sql import TransactionValidationError, validate_transaction

from Generation.workflow.latency_budget import BudgetExpired, runtime


def backend(executor):
    return getattr(executor.connection, 'backend', engine(executor.settings.sandbox_dsn))


def mysql_plan(document):
    """Normalize real EXPLAIN JSON structure for existing plan fingerprints."""
    def visit(value, label='query_block'):
        if not isinstance(value, dict):
            return {'Node Type': 'mysql:'+label}
        info = value.get('cost_info') or {}
        node = {'Node Type': 'mysql:'+str(value.get('access_type', label))}
        for old, new in [('table_name', 'Relation Name'), ('key', 'Index Name'),
                         ('attached_condition', 'Filter'), ('rows_produced_per_join', 'Plan Rows')]:
            if old in value: node[new] = value[old]
        if info:
            node['Total Cost'] = float(info.get('query_cost', 0) or 0) or (
                float(info.get('read_cost', 0) or 0)+float(info.get('eval_cost', 0) or 0))
        children = []
        for key, child in value.items():
            if key == 'cost_info': continue
            if isinstance(child, dict): children.append(visit(child, key))
            elif isinstance(child, list): children.extend(visit(x, key) for x in child if isinstance(x, dict))
        if children: node['Plans'] = children
        return node
    return {'Plan': visit(document.get('query_block', document)), 'backend': 'mysql', 'raw_plan': document}


def explain(executor, sql):
    native = physical_sql(sql, backend(executor))
    prefix = 'EXPLAIN FORMAT=JSON ' if backend(executor) == 'mysql' else 'EXPLAIN (FORMAT JSON) '
    cursor = executor.connection.execute(prefix+native)
    try: raw = cursor.fetchone()[0]
    finally: cursor.close()
    if isinstance(raw, str): raw = json.loads(raw)
    if backend(executor) == 'mysql': return mysql_plan(raw)
    return raw[0] if isinstance(raw, list) else raw


def _settings(executor, seconds):
    conn = executor.connection
    if backend(executor) == 'mysql':
        conn.execute('SET SESSION innodb_lock_wait_timeout = %s',
                     (max(1, math.ceil(executor.settings.lock_timeout_ms/1000)),)).close()
        conn.execute('SET SESSION max_execution_time = %s', (max(1, int(seconds*1000)),)).close()
    else:
        conn.execute('SET LOCAL max_parallel_workers_per_gather = 0').close()
        conn.execute('SET LOCAL jit = off').close()
        conn.execute('SET LOCAL cursor_tuple_fraction = 1.0').close()
        conn.execute("SELECT set_config('statement_timeout', %s, true)", (f'{max(1,int(seconds*1000))}ms',)).close()
        conn.execute("SELECT set_config('lock_timeout', %s, true)", (f'{executor.settings.lock_timeout_ms}ms',)).close()


@contextmanager
def postgres_deadline(connection,seconds):
    state={'expired':False,'cancel_error':None}
    def cancel():
        state['expired']=True
        try:connection.cancel_safe(timeout=2)
        except Exception as exc:state['cancel_error']=type(exc).__name__
    timer=Timer(max(.001,seconds),cancel)
    timer.daemon=True
    timer.start()
    try:
        try:yield state
        except Exception as exc:
            if state['expired']:raise TimeoutError('statement execution/full-fetch deadline exceeded') from exc
            raise
    finally:
        timer.cancel();timer.join()
    if state['expired']:raise TimeoutError('statement execution/full-fetch deadline exceeded')


def estimate_mysql(executor, transaction, case, schema):
    from Generation.tools.evidence import physical_plan_signature
    started = time.perf_counter()
    try:
        audit = validate_transaction(transaction, case, schema, executor.settings.max_transaction_statements)
        plans = [explain(executor, s.sql) for s in transaction.statements]
        estimates = [{'kind': s.kind, 'total_cost': p['Plan'].get('Total Cost', 0),
                      'plan_rows': p['Plan'].get('Plan Rows', 0)} for s, p in zip(transaction.statements, plans)]
        read = sum(p['total_cost'] for p in estimates if p['kind'] == 'SELECT')
        write = sum(p['total_cost'] for p in estimates if p['kind'] == 'UPDATE')
        return {'status': 'SUCCESS', 'audit': audit, 'plans': plans,
            'estimated_total_cost': read+write, 'estimated_read_cost': read, 'estimated_write_cost': write,
            'estimated_read_time_ratio': read/(read+write) if read+write else None,
            'estimated_rows_total': sum(p['plan_rows'] for p in estimates), 'statement_estimates': estimates,
            'physical_plan_signature': physical_plan_signature(plans),
            'planning_wall_sec': time.perf_counter()-started,
            'cost_unit': 'MySQL optimizer cost; not comparable to PostgreSQL cost or wall time'}
    except Exception as exc:
        return {'status': 'ERROR', 'error': str(exc)}
    finally:
        executor.connection.rollback()


def measure_client(executor, transaction, case, schema):
    from Generation.workflow.latency_budget import ledger
    conn = executor.connection
    plans, times, rows, kinds, native_sql = [], [], [], [], []
    status, error = 'SUCCESS', None
    wall = 0.
    try:
        audit = validate_transaction(transaction, case, schema, executor.settings.max_transaction_statements)
        defects = transaction_closure_violations(transaction, schema)
        if defects: raise TransactionValidationError('; '.join(defects))
    except TransactionValidationError as exc:
        return {'status': 'REJECTED', 'error': str(exc), 'rollback': True}
    try:
        budget = runtime(executor.settings)
        timeout = min(executor.settings.statement_timeout_sec, budget.require() if budget else math.inf)
        conn.rollback()
        conn.execute('BEGIN').close()
        _settings(executor, min(timeout, 30))
        plans = [explain(executor, s.sql) for s in transaction.statements]
        native_sql = [physical_sql(s.sql, backend(executor)) for s in transaction.statements]
        conn.rollback()
        work = ledger(executor.settings)
        if work and not work.execution():
            return {'status': 'WORK_BUDGET_EXHAUSTED', 'rollback': True}
        started = time.perf_counter()
        conn.execute('BEGIN').close()
        _settings(executor, timeout)
        for statement, native in zip(transaction.statements, native_sql):
            timeout = min(executor.settings.statement_timeout_sec, budget.require() if budget else math.inf)
            if backend(executor) == 'postgres':
                conn.execute("SELECT set_config('statement_timeout', %s, true)", (f'{max(1,int(timeout*1000))}ms',)).close()
            deadline = conn.statement_deadline(timeout) if backend(executor) == 'mysql' else postgres_deadline(conn,timeout)
            with deadline as clock:
                begin = time.perf_counter()
                if backend(executor) == 'mysql':
                    from pymysql.cursors import SSCursor
                    cursor = conn.raw.cursor(SSCursor)
                    cursor.execute(native)
                elif statement.kind=='SELECT':
                    cursor=conn.cursor(name='morpher_client_'+uuid4().hex[:16])
                    cursor.execute(native)
                else:
                    cursor = conn.execute(native)
                try:
                    returned = 0
                    if cursor.description:
                        while batch := cursor.fetchmany(4096):
                            returned += len(batch)
                            if clock.get('expired'):raise TimeoutError('statement execution/full-fetch deadline exceeded')
                    count = returned if statement.kind == 'SELECT' else max(0, cursor.rowcount)
                finally:
                    cursor.close()
                duration = time.perf_counter()-begin
            if clock.get('expired'): raise TimeoutError('statement timeout')
            times.append(duration)
            kinds.append(statement.kind)
            rows.append(count)
        wall = time.perf_counter()-started
    except Exception as exc:
        code = exc.args[0] if exc.args else None
        timeout_error = isinstance(exc, TimeoutError) or code in {1205, 1317, 3024} or getattr(exc, 'sqlstate', None) in {'57014', '55P03'}
        status = 'BUDGET_EXHAUSTED' if isinstance(exc, BudgetExpired) else 'TIMEOUT' if timeout_error else 'ERROR'
        error = str(exc)
        if 'started' in locals(): wall = time.perf_counter()-started
    finally:
        if not getattr(conn, 'closed', False): conn.rollback()
    result = executor._evidence(status, wall, kinds, times, plans, audit=audit, error=error)
    result.update(backend=backend(executor), measurement_protocol='client_wall', executed_sql=native_sql,
        select_fetch_protocol='streaming full result in batches of 4096; PostgreSQL cursor_tuple_fraction=1.0',
        statement_actual_rows=rows, statement_returned_rows=[v if k == 'SELECT' else 0 for k, v in zip(kinds, rows)],
        statement_write_input_rows=[v if k == 'UPDATE' else None for k, v in zip(kinds, rows)],
        row_evidence_definition='SELECT returned rows; UPDATE matched rows; no committed writes',
        plans_are='non-executing EXPLAIN collected before timing with matching session settings',
        work_metrics={'actual_rows_total': sum(rows), 'work_index': float(sum(rows)),
                      'shared_blocks_total': 0, 'temp_blocks_total': 0, 'block_counters_available': False},
        read_write_time_definition='sum of client execution+full-fetch time for SELECT / total SELECT+UPDATE time; both engines use the same protocol')
    return result


def load_bounds(executor, case, schema):
    from Generation.initial_generation.candidate import supported_type
    metadata = {f'{c.table}.{c.name}': c for c in schema.columns}
    keys = {e['column'] for e in case.scope_plan if e.get('adjustable') is True
            and e.get('column') in metadata and supported_type(metadata[e['column']].data_type)}
    groups = {}
    for key in sorted(keys-executor._control_domains.keys()): groups.setdefault(metadata[key].table, []).append(key)
    for table, selected in groups.items():
        columns = [identifier(metadata[key].name, backend=backend(executor)) for key in selected]
        target = identifier(schema.schema_name or executor.settings.database_schema, table, backend=backend(executor))
        query = 'SELECT '+', '.join(f'MIN({c}),MAX({c})' for c in columns)+' FROM '+target
        try:
            cursor = executor.connection.execute(query)
            row = cursor.fetchone()
            cursor.close()
        finally:
            executor.connection.rollback()
        for i, key in enumerate(selected):
            lo, hi = row[2*i:2*i+2]
            if lo is None or hi is None: continue
            dtype = metadata[key].data_type.lower()
            encode = lambda x: x.isoformat() if hasattr(x, 'isoformat') else float(x)
            executor._control_domains[key] = {'min': encode(lo), 'max': encode(hi), 'data_type': dtype,
                'step': 86400 if dtype == 'date' else 1 if 'int' in dtype else .000001, 'source': 'measured_min_max'}
    return {key: executor._control_domains[key] for key in keys if key in executor._control_domains}


def mysql_environment(executor):
    conn = executor.connection
    try:
        instance = conn.execute('SELECT DATABASE(),@@server_uuid,@@hostname,@@port,VERSION()').fetchone()
        settings = conn.execute('SELECT @@transaction_isolation,@@sql_mode,@@time_zone,@@optimizer_switch').fetchone()
        tables = conn.execute('SELECT TABLE_SCHEMA,TABLE_NAME,TABLE_ROWS FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() ORDER BY TABLE_NAME').fetchall()
        return {'available': True, 'instance': list(instance), 'settings': list(settings),
            'statistics_are_estimates': True, 'maintenance_counters_available': False,
            'tables': [{'schema': s, 'table': t, 'estimated_live_tuples': n} for s, t, n in tables]}
    except Exception as exc:
        return {'available': False, 'error_type': type(exc).__name__}
    finally: conn.rollback()
