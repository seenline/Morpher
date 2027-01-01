"""Statement-scoped range authority and measured two-axis control.

The model authorizes a business range, never arbitrary SQL mutation. Python
binds it to a unique conjunctive BETWEEN and measured data domains. Read and
write controls may use the same physical key in different statements; this
does NOT authorize separating a coupled business population.
"""

from __future__ import annotations

import math

from sqlglot import exp

from Generation.range_tuning.ranges import _range_occurrences, apply_bound_widths
from Generation.tools.models import BoundAxis
from Generation.range_tuning.ranges import _resolve_column


def bind_axes(authorities, transaction, schema, domains):
    if sorted(a.side for a in authorities) != ['read', 'write']:
        raise ValueError('declare exactly one independent read axis and one write axis')
    axes = {}
    for authority in authorities:
        kind = 'SELECT' if authority.side == 'read' else 'UPDATE'
        expected = {i for i, s in enumerate(transaction.statements) if s.kind == kind}
        if {b.statement_index for b in authority.bindings} != expected:
            raise ValueError(f'{authority.side} axis must cover all {kind} statements, including linked writes')
        seen, chosen, ranges = set(), [], []
        for binding in authority.bindings:
            key = (binding.column, binding.statement_index)
            if key in seen:
                raise ValueError('duplicate range locator')
            seen.add(key)
            occurrences = [x for x in _range_occurrences(transaction, binding.column, schema)
                           if x['statement_index'] == binding.statement_index and x['kind'] == kind]
            if len(occurrences) != 1:
                raise ValueError(f'{key}: needs exactly one conjunctive literal BETWEEN, not OR/NOT')
            occurrence = occurrences[0]
            domain = domains.get(binding.column, {})
            lo, hi = float(occurrence['lower']), float(occurrence['upper'])
            if domain.get('min') is None or domain.get('max') is None:
                raise ValueError(f'{key}: missing measured control domain; use an existing numeric '
                                 'key with non-null sampled bounds, never invent domain limits')
            minimum, maximum = float(domain['min']), float(domain['max'])
            step = float(domain.get('step', 1))
            if not all(math.isfinite(x) for x in (lo, hi, minimum, maximum, step)):
                raise ValueError('non-finite range or measured domain')
            if step <= 0 or not minimum <= lo <= hi <= maximum:
                raise ValueError(f'{key}: SQL range outside measured data domain')
            ranges.append((lo, hi, step, maximum))
            chosen.append({**occurrence, 'column': binding.column})
        lo, hi, step, _ = ranges[0]
        if any((a, b, c) != (lo, hi, step) for a, b, c, _ in ranges):
            raise ValueError('linked range bindings must use the same units and bounds')
        maximum = min(x[3] for x in ranges)
        if maximum - lo < step:
            raise ValueError('range has no expansion/narrowing freedom')
        axes[authority.side] = BoundAxis(authority, lo, hi, maximum, step, chosen)
    return axes


def _locate_range(root, locator, schema):
    blocks = ([root] if isinstance(root, exp.Update) else []) + list(root.find_all(exp.Select))
    matches = [n for n in blocks[locator['query_block_index']].find_all(exp.Between)
        if n.find_ancestor(exp.Select, exp.Update) is blocks[locator['query_block_index']]
        and isinstance(n.this, exp.Column) and _resolve_column(n.this, schema) == locator['column']
        and n.sql(dialect='postgres') == locator['predicate_sql']]
    if len(matches) != 1:
        raise ValueError('range binding changed or became ambiguous')
    return matches[0]


def apply_widths(base, case, schema, axes, widths):
    return apply_bound_widths(base, case, schema, axes, widths,
                              locate=_locate_range, max_statements=12)

def desired_side_times(evidence, target, ratio):
    read, write = float(evidence['read_execution_sec']), float(evidence['write_execution_sec'])
    overhead = max(0., float(evidence['latency_sec']) - read - write)
    useful = max(target * .01, target - overhead)
    return {'read': useful * ratio, 'write': useful * (1 - ratio)}, overhead
