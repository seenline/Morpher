"""Live PostgreSQL design facts, separate from historical transaction SQL.

Statistics are sampled observations, never exact bounds or a proof that a
compound predicate matches. Index keys retain their actual leading-key order.
"""
import math
from decimal import Decimal

STATISTICS_SQL = """
SELECT tablename, attname, to_json(histogram_bounds), to_json(most_common_vals)
FROM pg_stats WHERE schemaname = %s AND tablename = ANY(%s)
"""
INDEX_SQL = """
SELECT t.relname, ix.relname, am.amname, i.indisunique, i.indisprimary,
       i.indpred IS NOT NULL, i.indexprs IS NOT NULL,
       k.ord, k.ord <= i.indnkeyatts, a.attname
FROM pg_index i
JOIN pg_class t ON t.oid = i.indrelid
JOIN pg_namespace n ON n.oid = t.relnamespace
JOIN pg_class ix ON ix.oid = i.indexrelid
JOIN pg_am am ON am.oid = ix.relam
CROSS JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord)
LEFT JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = k.attnum
WHERE n.nspname = %s AND t.relname = ANY(%s) AND i.indisvalid AND i.indisready
ORDER BY t.relname, ix.relname, k.ord
"""


def numeric_value(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    if not math.isfinite(value):
        return None
    return int(value) if isinstance(value, int) else float(value)


def summarize_statistics(rows, allowed_columns):
    result = {}
    for table, column, histogram, common in rows:
        key = f'{table}.{column}'
        if key not in allowed_columns:
            continue
        hist = [v for raw in (histogram or []) if (v := numeric_value(raw)) is not None]
        mcv = [v for raw in (common or []) if (v := numeric_value(raw)) is not None]
        if not hist and not mcv:
            continue
        values = hist + mcv
        result[key] = {'observed_min': min(values), 'observed_max': max(values),
            'observed_sources': [name for name, data in [('histogram',hist),('most_common_values',mcv)] if data],
            'most_common_values_sample': mcv[:8]}
    return result


def summarize_indexes(rows, allowed_columns):
    grouped = {}
    for table,name,method,unique,primary,partial,expression,ordinal,is_key,column in rows:
        item = grouped.setdefault((table,name), {'table':table,'name':name,'method':method,
            'unique':bool(unique),'primary':bool(primary),'partial':bool(partial),
            'has_expressions':bool(expression),'ordered_key_columns':[], 'included_columns':[]})
        if column is not None and f'{table}.{column}' not in allowed_columns:
            raise ValueError('Live index contains a column outside the loaded schema')
        item['ordered_key_columns' if is_key else 'included_columns'].append((ordinal,column))
    result = []
    for item in grouped.values():
        for field in ('ordered_key_columns','included_columns'):
            item[field] = [column for ordinal,column in sorted(item[field])]
        result.append(item)
    return result


def load_resource_data_context(conn, schema):
    allowed = {f'{c.table}.{c.name}' for c in schema.columns}
    params = (schema.schema_name, [t.name for t in schema.tables])
    stats = conn.execute(STATISTICS_SQL, params).fetchall()
    indexes = conn.execute(INDEX_SQL, params).fetchall()
    settings = {name:{'value':value,'unit':unit} for name,value,unit in conn.execute(
        "SELECT name,setting,unit FROM pg_settings WHERE name IN "
        "('work_mem','shared_buffers','jit','max_parallel_workers_per_gather','cursor_tuple_fraction')").fetchall()}
    return {'source':'live PostgreSQL pg_stats and valid/ready pg_index metadata',
        'numeric_statistics':summarize_statistics(stats, allowed),
        'indexes':summarize_indexes(indexes, allowed),
        'configured_session_settings':settings,
        'caveats':[
            'Numeric extrema combine sampled histogram and most-common values; they are not exact global bounds.',
            'Observed numeric values do not prove that a combined predicate or value-changing UPDATE matches rows.',
            'Index key order is significant; included columns are not leading lookup keys.',
            'Partial/expression indexes need their own predicates/expressions and are not unconditional plain-column indexes.',
            'Statistics and index metadata contain no historical transaction SQL.']}


def load_mysql_data_context(conn, schema):
    allowed = {f'{c.table}.{c.name}' for c in schema.columns}
    tables = tuple(t.name for t in schema.tables)
    with conn.execute('SELECT TABLE_NAME, ENGINE FROM information_schema.TABLES '
                      'WHERE TABLE_SCHEMA=%s AND TABLE_NAME IN %s',
                      (schema.schema_name, tables)) as cursor:
        engines = dict(cursor.fetchall())
    if set(engines) != set(tables) or any(value != 'InnoDB' for value in engines.values()):
        raise ValueError('All workload tables must exist and support InnoDB rollback')
    with conn.execute(
        'SELECT TABLE_NAME, INDEX_NAME, INDEX_TYPE, NOT NON_UNIQUE, INDEX_NAME = %s,'
        ' FALSE, EXPRESSION IS NOT NULL, SEQ_IN_INDEX, TRUE, COLUMN_NAME '
        'FROM information_schema.STATISTICS '
        'WHERE TABLE_SCHEMA=%s AND TABLE_NAME IN %s AND IS_VISIBLE=%s '
        'ORDER BY TABLE_NAME, INDEX_NAME, SEQ_IN_INDEX',
        ('PRIMARY', schema.schema_name, tables, 'YES'),
    ) as cursor:
        indexes = cursor.fetchall()
    return {
        'source': 'live MySQL information_schema.STATISTICS',
        'numeric_statistics': {},
        'indexes': summarize_indexes(indexes, allowed),
        'table_engines': engines,
        'caveats': ['Index key order is significant. MySQL bounds are supplied separately when available.'],
    }
