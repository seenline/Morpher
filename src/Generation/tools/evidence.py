"""Identify comparable latency probes and aggregate their measurements."""
from __future__ import annotations

import hashlib
import json
import statistics
from copy import deepcopy
from functools import lru_cache

import sqlglot
from sqlglot import exp


def physical_plan_signature(plans, include_estimates=True):
    """Fingerprint planner structure, independent of measured execution counters."""
    keys = {"Node Type", "Join Type", "Strategy", "Operation", "Relation Name", "Schema", "Alias",
        "Index Name", "Scan Direction", "Filter", "Index Cond", "Recheck Cond", "Hash Cond", "Merge Cond",
        "Join Filter", "Sort Key", "Group Key", "CTE Name", "Subplan Name", "Parent Relationship",
        "Plan Rows", "Plan Width", "Startup Cost", "Total Cost", "Output", "Plans"}
    if not include_estimates:
        keys -= {'Plan Rows', 'Plan Width', 'Startup Cost', 'Total Cost'}
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k in keys}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    payload = [clean(p.get("Plan", p)) for p in plans]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() if plans else None


def physical_regime_signature(plans):
    """Identify a plan regime without treating changed range literals as a new plan.

    Strict repeated-measurement checks still use physical_plan_signature. Only
    response-model transfer uses this signature: node/index/join/operator and
    column changes remain visible, while parameter-only numeric/date edits do not.
    """
    expression_keys = {'Filter', 'Index Cond', 'Recheck Cond', 'Hash Cond',
                       'Merge Cond', 'Join Filter', 'Sort Key', 'Group Key', 'Output'}
    parameter_types = {exp.DataType.Type[name] for name in (
        'DATE', 'DATETIME', 'TIMESTAMP', 'TIMESTAMPTZ', 'TIMESTAMPNTZ', 'TIME', 'TIMETZ',
        'TINYINT', 'SMALLINT', 'INT', 'BIGINT', 'DECIMAL', 'FLOAT', 'DOUBLE')}
    def clean(value, expression=False):
        if isinstance(value, dict):
            return {k: clean(v, k in expression_keys) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v, expression) for v in value]
        if expression and isinstance(value, str):
            try:
                root = sqlglot.parse_one(value, read='postgres')
                for literal in list(root.find_all(exp.Literal)):
                    cast_type = literal.parent.args.get('to') if isinstance(literal.parent, exp.Cast) else None
                    if not literal.is_string or (isinstance(cast_type, exp.DataType)
                                                  and cast_type.this in parameter_types):
                        literal.replace(exp.Literal.number('0'))
                return root.sql(dialect='postgres')
            except (ValueError, sqlglot.errors.ParseError):
                pass
        return value
    return physical_plan_signature(clean(plans), include_estimates=False)


def measurement_stability(samples):
    successful = [s for s in samples if s.get('status') == 'SUCCESS']
    if len(successful) < 2:
        return {'sample_count': len(successful), 'calibration_reliable': None}
    times = [s['latency_sec'] for s in successful]
    ratios = [s['actual_read_time_ratio'] for s in successful if s.get('actual_read_time_ratio') is not None]
    spread = (max(times)-min(times))/max(statistics.median(times), 1e-9)
    ratio_spread = max(ratios)-min(ratios) if len(ratios) == len(times) else None
    shape_changed = len({physical_plan_signature(s['plans'], False) for s in successful if s.get('plans')}) > 1
    estimates_changed = len({physical_plan_signature(s['plans']) for s in successful if s.get('plans')}) > 1
    return {'sample_count': len(successful), 'latency_relative_spread': spread,
        'read_ratio_spread': ratio_spread, 'plan_shape_changed': shape_changed,
        'plan_estimates_changed': estimates_changed,
        'calibration_reliable': spread <= .10 and ratio_spread is not None and ratio_spread <= .02 and not shape_changed}


def transaction_sql_signature(transaction):
    return hashlib.sha256(json.dumps([(s.kind, s.sql) for s in transaction.statements]).encode()).hexdigest()


def sql_shape(transaction):
    return _sql_shape(tuple((s.kind, s.sql) for s in transaction.statements))

@lru_cache(maxsize=512)
def _sql_shape(sqls):
    statements = []
    for kind, sql in sqls:
        root = sqlglot.parse_one(sql, read='postgres')
        for literal in root.find_all(exp.Literal):
            literal.set('this', '?' if literal.is_string else '0')
        statements.append((kind, root.sql(dialect='postgres')))
    return hashlib.sha256(repr(statements).encode()).hexdigest()


def environments_compatible(before, after):
    """Fail closed on unknown identity, maintenance or session-setting changes.

    Tuple statistics are estimates, including effects of rolled-back UPDATEs.
    Allow a small bounded change, never interpret them as a content checksum.
    """
    if not before or not after or not before.get('available') or not after.get('available'):
        return False
    if not before.get('instance') or before.get('instance') != after.get('instance'):
        return False
    if before.get('settings') != after.get('settings'):
        return False
    def tables(env):
        return {(t.get('schema'), t.get('table')): t for t in env.get('tables', [])}
    a, b = tables(before), tables(after)
    if a.keys() != b.keys():
        return False
    counters = ('autovacuum_count', 'autoanalyze_count', 'vacuum_count', 'analyze_count',
                'last_autovacuum', 'last_autoanalyze', 'last_vacuum', 'last_analyze')
    for key, old in a.items():
        new = b[key]
        if any(old.get(name) != new.get(name) for name in counters):
            return False
        tolerance = max(100., .1 * float(old.get('estimated_live_tuples') or 0))
        for name in ('estimated_live_tuples', 'estimated_dead_tuples', 'modifications_since_analyze'):
            if abs(float(old.get(name) or 0) - float(new.get(name) or 0)) > tolerance:
                return False
    return True

def aggregate_samples(samples, requested, *, warmups=(), failure=None, adaptive=False, case=None, settings=None):
    """Aggregate complete executions in acquisition order, preserving paired fields."""
    good = [s for s in samples if s.get('status') == 'SUCCESS']
    if not good:
        return {**(failure or {'status': 'NOT_MEASURED', 'rollback': True}),
                'measurement_samples': deepcopy(samples), 'validation_complete': False,
                'successful_repetitions': 0, 'requested_repetitions': requested}
    median = statistics.median(s['latency_sec'] for s in good)
    result = deepcopy(min(good, key=lambda s: abs(s['latency_sec'] - median)))
    ratios = [s['actual_read_time_ratio'] for s in good if s.get('actual_read_time_ratio') is not None]
    warm = all(s.get('evidence_warm') is True for s in good)
    result.update(requested_repetitions=requested, effective_repetitions=len(samples),
        repetitions=len(samples), successful_repetitions=len(good),
        warmup_repetitions=len(warmups), warmup_latencies_sec=[s.get('latency_sec') for s in warmups],
        evidence_warmup_samples=deepcopy(list(warmups)), median_latency_sec=median,
        median_read_time_ratio=statistics.median(ratios) if ratios else None,
        measurement_aggregation='observed sample nearest median latency; paired read/write evidence',
        latency_relative_spread=(max(s['latency_sec'] for s in good)-min(s['latency_sec'] for s in good))/max(median, 1e-9),
        measurement_samples=deepcopy(samples), measurement_stability=measurement_stability(samples),
        validation_complete=warm and len(good) >= 2 and not failure and
                            measurement_stability(samples).get('calibration_reliable') is True,
        budget_limited=False)
    for field_name, source in (('latency_samples_sec', 'latency_sec'), ('read_time_ratio_samples', 'actual_read_time_ratio'),
        ('read_execution_samples_sec', 'read_execution_sec'), ('write_execution_samples_sec', 'write_execution_sec')):
        result[field_name] = [s.get(source) for s in samples]
    result['median_work_metrics'] = {name: statistics.median(float((s.get('work_metrics') or {}).get(name, 0) or 0)
        for s in good) for name in ('actual_rows_total', 'shared_blocks_total', 'temp_blocks_total', 'work_index')}
    if failure:
        result.update({k: v for k, v in failure.items() if k not in {'measurement_samples'}})
        result['validation_complete'] = False
    return result
