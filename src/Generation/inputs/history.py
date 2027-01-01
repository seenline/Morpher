"""Build live database profiles and choose compatible historical references."""

import hashlib
import json
from pathlib import Path

from Generation.tools.database import Database, read_postgres_profile, resolve_pool_dsns
from Generation.tools.models import HistoryTransaction


def load_data_profile(settings, schema):
    database = Database(settings.model_copy(update={"sandbox_dsn": resolve_pool_dsns(settings)[0]}))
    try:
        database.open()
        if getattr(database.connection, 'backend', None) == 'mysql':
            from Generation.tools.models import TransactionCase

            from Generation.tools.execute_transaction import TransactionExecutor
            from Generation.tools.client_timing import load_bounds
            executor = TransactionExecutor(database.connection, settings)
            keys = [f'{c.table}.{c.name}' for c in schema.columns
                    if any(t in c.data_type.upper() for t in ('INT', 'NUMERIC', 'DECIMAL', 'REAL', 'DOUBLE', 'DATE', 'TIME'))]
            case = TransactionCase(case_id='mysql-profile', tables=[], columns=[], seed_columns=[],
                requested_read_time_ratio=.5, target_latency_sec=1,
                scope_plan=[{'column': k, 'adjustable': True} for k in keys])
            domains = load_bounds(executor, case, schema)
            rows = database.connection.execute('SELECT TABLE_NAME,TABLE_ROWS FROM information_schema.TABLES '
                'WHERE TABLE_SCHEMA=%s', (schema.schema_name or settings.database_schema,)).fetchall()
            return {'source': 'live MySQL min/max and information_schema.TABLES estimates',
                'backend': 'mysql', 'measurement_protocol': 'client_wall',
                'columns': {key: {'sample_lower': v['min'], 'sample_upper': v['max'],
                                  'null_fraction': None, 'n_distinct': None, 'common_values': []}
                            for key, v in domains.items()},
                'estimated_table_rows': {name: max(0, int(count or 0)) for name, count in rows},
                'caveat': 'min/max bounds do not prove that a combined predicate matches rows'}
        return read_postgres_profile(database.connection, settings, schema, include_scale=True)
    finally:
        database.close()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def schema_identity(schema):
    if schema is None:
        return None
    return digest({'schema': schema.schema_name, 'columns': [c.model_dump() for c in schema.columns]})


def compatible_history(history, schema):
    """Legacy rows stay weak evidence; new known scale/schema mismatches do not."""
    identity = schema_identity(schema)
    scale = schema.data_profile.get('estimated_table_rows', {})
    result = []
    for row in history:
        source = row.execution_profile.get('provenance', {})
        if source.get('backend') and schema.data_profile.get('backend') and source['backend'] != schema.data_profile['backend']:
            continue
        if (source.get('measurement_protocol') and schema.data_profile.get('measurement_protocol')
                and source['measurement_protocol'] != schema.data_profile['measurement_protocol']):
            continue
        if source.get('schema_sha256') and source['schema_sha256'] != identity:
            continue
        previous = source.get('estimated_table_rows', {})
        if previous and scale and any(k not in scale or abs(scale[k]-v) > max(100, .20*v)
                                      for k, v in previous.items()):
            continue
        result.append(row)
    return result


def load_history(path: Path) -> list[HistoryTransaction]:
    return [HistoryTransaction.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]
