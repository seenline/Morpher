"""Identify, normalize and bind authorized SQL predicate ranges."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

import sqlglot
from sqlglot import exp

from Generation.tools.models import RangeLocator, SchemaGraph
from Generation.semantic_review.lineage import resolve_identity


def _name(identifier):
    if not isinstance(identifier, exp.Identifier):
        return ''
    return identifier.this if identifier.args.get('quoted') else identifier.this.lower()


def _alias(source):
    alias = source.args.get('alias')
    return _name(alias.this) if alias else _name(source.args.get('this'))


def _conjuncts(node):
    if isinstance(node, exp.Paren):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    return [node] if node is not None else []


def _number(value):
    if isinstance(value, exp.Cast):
        if value.args['to'].sql().upper() not in {
            'INT', 'INTEGER', 'BIGINT', 'SMALLINT', 'FLOAT', 'DOUBLE', 'DECIMAL',
            'REAL', 'NUMERIC', 'DOUBLE PRECISION',
        }:
            raise ValueError('not a plain numeric bound')
        value = value.this
    sign = -1 if isinstance(value, exp.Neg) else 1
    value = value.this if isinstance(value, exp.Neg) else value
    if not isinstance(value, exp.Literal) or value.is_string:
        raise ValueError('not a plain numeric bound')
    number = sign * Decimal(value.this)
    if not number.is_finite():
        raise ValueError('non-finite bound')
    return number


def _bounds(predicate):
    try:
        lower, upper = (_number(predicate.args[k]) for k in ('low', 'high'))
        return (lower, upper) if lower <= upper else None
    except (ValueError, InvalidOperation, KeyError):
        return None


class _RangeGraph:
    def __init__(self, root, schema, *, inspect_outer=False):
        self.root, self.schema = root, schema
        self.metadata = {f'{c.table}.{c.name}' for c in schema.columns}
        self.blocks = ([root] if isinstance(root, exp.Update) else []) + list(root.find_all(exp.Select))
        self.indices = {id(block): i for i, block in enumerate(self.blocks)}
        self.sources = {}
        self.references = Counter()
        self.edges = defaultdict(set)
        self.physical = {}
        self.columns = {}
        self.ranges = []
        self.safe = {}
        self.unsupported = bool(any(w.args.get('recursive') for w in root.find_all(exp.With))
                                or any(n is not root for n in root.find_all(exp.Update, exp.Insert, exp.Delete)))
        for block in self.blocks:
            sources = defaultdict(list)
            for source in block.find_all(exp.Table, exp.Subquery):
                if source.find_ancestor(exp.Select, exp.Update) is not block:
                    continue
                if source is not block.args.get('this') and not isinstance(source.parent, (exp.From, exp.Join)):
                    continue
                query = self._source_query(source, block)
                sources[_alias(source)].append((source, query))
                if query is not None:
                    self.references[id(query)] += 1
            self.sources[id(block)] = dict(sources)
            joins = [j for j in block.find_all(exp.Join) if j.find_ancestor(exp.Select, exp.Update) is block]
            self.safe[id(block)] = (not self.unsupported and all(len(v) == 1 for v in sources.values())
                and not any((j.args.get('side') and not inspect_outer) or j.args.get('method') or j.args.get('using')
                            or (j.args.get('kind') or '').upper() not in ('', 'INNER') for j in joins))
        self._build()

    def _source_query(self, source, block):
        if isinstance(source, exp.Subquery):
            return source.this if isinstance(source.this, exp.Select) else None
        if source.db or source.catalog:
            return None
        name = _name(source.this)
        current = block
        while current is not None:
            with_ = current.args.get('with_')
            if with_ is not None:
                matches = [cte for cte in with_.expressions if _alias(cte) == name]
                if matches:
                    cte = matches[0]
                    owner = source.find_ancestor(exp.CTE)
                    if (len(matches) != 1 or cte.args['alias'].args.get('columns')
                            or not isinstance(cte.this, exp.Select)
                            or (owner in with_.expressions and with_.expressions.index(cte) >= with_.expressions.index(owner))):
                        return None
                    return cte.this
            current = current.find_ancestor(exp.Select, exp.Update)
        return None

    def _cte_named(self, source, block):
        """An unsupported CTE must not fall back to an identically named table."""
        if not isinstance(source, exp.Table) or source.db or source.catalog:
            return False
        while block is not None:
            with_ = block.args.get('with_')
            if with_ and any(_alias(c) == _name(source.this) for c in with_.expressions):
                return True
            block = block.find_ancestor(exp.Select, exp.Update)
        return False

    @staticmethod
    def _projection(query, name):
        matches = [p for p in query.expressions
                   if isinstance(p, exp.Alias) and _name(p.args.get('alias')) == name]
        matches += [p for p in query.expressions if isinstance(p, exp.Column) and _name(p.this) == name]
        if len(matches) != 1:
            return None
        return matches[0].this if isinstance(matches[0], exp.Alias) else matches[0]

    def node(self, column):
        if not isinstance(column, exp.Column):
            return None
        block = column.find_ancestor(exp.Select, exp.Update)
        if block is None or id(block) not in self.sources:
            return None
        name, qualifier = _name(column.this), _name(column.args.get('table'))
        found = []
        for alias, entries in self.sources[id(block)].items():
            if (qualifier and alias != qualifier) or len(entries) != 1:
                continue
            source, query = entries[0]
            if source.args.get('alias') and source.args['alias'].args.get('columns'):
                continue
            physical = None
            if query is not None:
                if self._projection(query, name) is None:
                    continue
            elif isinstance(source, exp.Table) and not self._cte_named(source, block):
                if source.catalog or (source.db and self.schema.schema_name and _name(source.args['db']) != self.schema.schema_name):
                    continue
                physical = f'{_name(source.this)}.{name}'
                if physical not in self.metadata:
                    continue
                resolved = resolve_identity(column, self.schema)
                if resolved is not None and resolved != physical:
                    continue
            else:
                continue
            key = (id(block), alias, name)
            found.append((key, physical))
        if len(found) != 1:
            return None
        key, physical = found[0]
        self.columns[key] = column
        if physical is not None:
            self.physical[key] = physical
        return key

    def connect(self, a, b):
        if a is not None and b is not None:
            self.edges[a].add(b)
            self.edges[b].add(a)

    def reachable(self, start):
        seen, pending = {start}, [start]
        while pending:
            for node in self.edges[pending.pop()] - seen:
                seen.add(node)
                pending.append(node)
        return seen

    def _safe_query(self, query):
        if not self.safe.get(id(query)):
            return False
        if any(query.args.get(k) for k in ('distinct', 'limit', 'offset', 'having', 'qualify', 'windows')):
            return False
        if any(w.find_ancestor(exp.Select, exp.Update) is query for w in query.find_all(exp.Window)):
            return False
        group = query.args.get('group')
        if group is None:
            return not any(a.find_ancestor(exp.Select, exp.Update) is query for a in query.find_all(exp.AggFunc))
        return bool(group.expressions and all(isinstance(g, exp.Column) for g in group.expressions)
                    and not any(v for k, v in group.args.items() if k != 'expressions'))

    def _full_grain(self, query, links):
        group = query.args.get('group')
        if group is None:
            return True
        inside = {id(query), *(id(q) for q in query.find_all(exp.Select))}
        for expression in group.expressions:
            key = self.node(expression)
            outputs = [outer for outer, inner in links if inner == key]
            if key is None or not any(any(n in self.physical and n[0] not in inside
                                          for n in self.reachable(output)) for output in outputs):
                return False
        return True

    def _build(self):
        for block in self.blocks:
            where = block.args.get('where')
            predicates = _conjuncts(where.this) if where else []
            for predicate in predicates:
                if isinstance(predicate, exp.Between):
                    node = self.node(predicate.this)
                    if node in self.physical:
                        self.ranges.append({'node': node, 'column': self.physical[node],
                                            'bounds': _bounds(predicate), 'block': self.indices[id(block)]})
            if not self.safe[id(block)]:
                continue
            for join in block.find_all(exp.Join):
                if join.find_ancestor(exp.Select, exp.Update) is block:
                    predicates += _conjuncts(join.args.get('on'))
            for predicate in predicates:
                if isinstance(predicate, exp.EQ):
                    self.connect(self.node(predicate.this), self.node(predicate.expression))
        pending = []
        for block in self.blocks:
            if not self.safe[id(block)]:
                continue
            for entries in self.sources[id(block)].values():
                if len(entries) != 1:
                    continue
                source, query = entries[0]
                if query is None or self.references[id(query)] != 1 or not self._safe_query(query):
                    continue
                links = []
                for column in block.find_all(exp.Column):
                    if column.find_ancestor(exp.Select, exp.Update) is not block:
                        continue
                    outer = self.node(column)
                    if outer is None or outer[1] != _alias(source):
                        continue
                    inner = self._projection(query, _name(column.this))
                    if not isinstance(inner, exp.Column):
                        continue
                    inner_key = self.node(inner)
                    group = query.args.get('group')
                    if group is not None and inner_key not in {self.node(g) for g in group.expressions}:
                        continue
                    if inner_key is not None:
                        links.append((outer, inner_key))
                if query.args.get('group') is None:
                    for a, b in links:
                        self.connect(a, b)
                else:
                    pending.append((query, links))
        while pending:
            remaining = []
            for query, links in pending:
                if self._full_grain(query, links):
                    for a, b in links:
                        self.connect(a, b)
                else:
                    remaining.append((query, links))
            if len(remaining) == len(pending):
                break
            pending = remaining


def complete_linked_ranges(proposal, schema):
    """Return (deep-copied proposal, audit); raise ValueError for required repair.

    Only already-present conjunctive numeric BETWEENs are considered. A
    matching equality-linked predicate is added to the same authority; a
    conflicting interval is never overwritten. SQL and business guards retain
    their exact input text. The function is idempotent and performs no IO.
    """
    result, audit = proposal.model_copy(deep=True), []
    for index, operation in enumerate(result.operations):
        roots = sqlglot.parse(operation.sql, read='postgres')
        if len(roots) != 1 or not isinstance(roots[0], (exp.Select, exp.Update)):
            raise ValueError(f'linked range statement {index}: expected one SELECT or UPDATE')
        graph = _RangeGraph(roots[0], schema)
        by_column = defaultdict(list)
        for occurrence in graph.ranges:
            by_column[occurrence['column']].append(occurrence)
        for authority in result.range_authorities:
            bindings = [b for b in authority.bindings if b.statement_index == index]
            declared = {b.column for b in bindings}
            additions = {}
            for binding in bindings:
                seeds = by_column[binding.column]
                if len(seeds) > 1:
                    raise ValueError(f'linked range statement {index}: ambiguous range locator {binding.column}; '
                                     'multiple aliases or predicates share this physical column. '
                                     'Use one unambiguous conjunctive BETWEEN per statement/physical column.')
                if not seeds:
                    continue
                seed = seeds[0]
                if seed['bounds'] is None:
                    continue
                reachable = graph.reachable(seed['node'])
                for occurrence in graph.ranges:
                    if occurrence is seed or occurrence['node'] not in reachable:
                        continue
                    column = occurrence['column']
                    if occurrence['bounds'] is None:
                        raise ValueError(f'linked range statement {index}: equality-linked {column} '
                                         'needs valid literal numeric bounds before joining the range authority; '
                                         'repair the source predicate without overwriting a business guard.')
                    if seed['bounds'] != occurrence['bounds']:
                        low, high = map(str, seed['bounds'])
                        other_low, other_high = map(str, occurrence['bounds'])
                        raise ValueError(f'linked range scope mismatch in statement {index}: {authority.side} '
                            f'axis {binding.column} uses [{low}, {high}], but equality-linked '
                            f'{column} uses [{other_low}, {other_high}]. Preserve business guards; '
                            'repair the proposal to declare identical initial bounds for one shared batch, '
                            'or explicitly redesign the independent scope. No bounds were overwritten.')
                    if len(by_column[column]) != 1:
                        raise ValueError(f'linked range statement {index}: ambiguous range locator {column}; '
                                         'multiple aliases or predicates cannot share a physical RangeLocator. '
                                         'Make the source range unambiguous before binding it.')
                    if column not in declared:
                        additions[column] = {'action': 'complete_linked_range_binding',
                            'statement_index': index, 'side': authority.side, 'source_column': binding.column,
                            'column': column, 'query_block_index': occurrence['block'],
                            'bounds': list(map(str, occurrence['bounds'])),
                            'proof': 'conjunctive_equality_and_direct_full_grain_identity'}
            if len(authority.bindings)+len(additions) > 8:
                raise ValueError(f'linked range statement {index}: {authority.side} axis needs more than '
                                 '8 physical range bindings; simplify the proposal rather than leaving a source fixed.')
            for column, change in sorted(additions.items()):
                authority.bindings.append(RangeLocator(column=column, statement_index=index))
                audit.append(change)
    return result, audit


def validate_outer_scopes(proposal, schema):
    for index, operation in enumerate(proposal.operations):
        root = sqlglot.parse_one(operation.sql, read='postgres')
        if not any(j.args.get('side') for j in root.find_all(exp.Join)):
            continue
        graph = _RangeGraph(root, schema, inspect_outer=True)
        for authority in proposal.range_authorities:
            declared = {b.column for b in authority.bindings if b.statement_index == index}
            seeds = [r for r in graph.ranges if r['column'] in declared]
            for seed in seeds:
                linked = graph.reachable(seed['node'])
                for other in graph.ranges:
                    if other is seed or other['node'] not in linked:
                        continue
                    if other['column'] not in declared or other['bounds'] != seed['bounds']:
                        raise ValueError(f'outer join scope contract in statement {index}: '
                            f"{authority.side} axis {seed['column']} matches existing range {other['column']}, "
                            'but the ranges are not explicitly bound together with equal initial bounds. '
                            'For a shared batch, declare BOTH bindings and equal bounds. Otherwise redesign '
                            'and describe truly independent scopes; do not leave a partial source inside a full '
                            'report. No SQL or authority was changed.')


def resolve_projected_identity(column, schema, depth=0):
    """Resolve ONLY direct key projections through derived SELECTs.

    A renamed/grouped key keeps identity; SUM(key), casts, arithmetic and
    union branches do not. Do not guess a relationship from similar names.
    """
    if depth > 8:
        return None
    block = column.find_ancestor(exp.Select, exp.Update)
    if block is None:
        return None
    derived = [s for s in block.find_all(exp.Subquery)
               if s.find_ancestor(exp.Select, exp.Update) is block
               and s.alias_or_name.lower() == column.table.lower()]
    if derived:
        if len(derived) != 1 or not isinstance(derived[0].this, exp.Select):
            return None
        projections = [e for e in derived[0].this.expressions
                       if e.alias_or_name.lower() == column.name.lower()]
        if len(projections) != 1:
            return None
        source = projections[0].this if isinstance(projections[0], exp.Alias) else projections[0]
        return resolve_projected_identity(source, schema, depth+1) if isinstance(source, exp.Column) else None
    return _resolve_column(column, schema)


def propagate_authorized_ranges(proposal, schema):
    """Push a redundant range over same-block INNER equality joins.

    a.k=b.k AND a.k BETWEEN lo AND hi implies b.k BETWEEN lo AND hi.
    Explicitly exposing the second range can avoid scanning an entire joined
    table. No outer joins, derived columns, OR, existing range replacement or
    new business filters. Both bounds remain one linked authorized axis.
    """
    result = proposal.model_copy(deep=True)
    audit = []
    for index, op in enumerate(result.operations):
        root = sqlglot.parse_one(op.sql, read='postgres')
        for block in ([root] if isinstance(root, exp.Update) else []) + list(root.find_all(exp.Select)):
            if any(j.args.get('side') or (j.args.get('kind') or '').upper() in ('SEMI', 'ANTI', 'CROSS')
                   or j.args.get('method') for j in block.find_all(exp.Join)
                   if j.find_ancestor(exp.Select, exp.Update) is block):
                continue
            where = block.args.get('where')
            if where is None:
                continue
            predicates = [p for p in where.find_all(exp.Between)
                if p.find_ancestor(exp.Select, exp.Update) is block
                and not p.find_ancestor(exp.Or, exp.Not, exp.Case)
                and isinstance(p.this, exp.Column)
                and all(isinstance(p.args.get(k), exp.Literal) for k in ('low', 'high'))]
            equalities = [e for e in block.find_all(exp.EQ)
                if e.find_ancestor(exp.Select, exp.Update) is block
                and e.find_ancestor(exp.Where, exp.Join) is not None
                and not e.find_ancestor(exp.Or, exp.Not, exp.Case)
                and isinstance(e.this, exp.Column) and isinstance(e.expression, exp.Column)]
            for authority in result.range_authorities:
                declared = {b.column for b in authority.bindings if b.statement_index == index}
                for predicate in predicates:
                    if _resolve_column(predicate.this, schema) not in declared:
                        continue
                    known = {predicate.this.sql(dialect='postgres')}
                    changed = True
                    while changed:
                        changed = False
                        for eq in equalities:
                            for source, destination in [(eq.this, eq.expression), (eq.expression, eq.this)]:
                                key = destination.sql(dialect='postgres')
                                physical = _resolve_column(destination, schema)
                                if source.sql(dialect='postgres') not in known or key in known or physical is None:
                                    continue
                                if len(authority.bindings) >= 8 or physical in declared or any(_resolve_column(p.this, schema) == physical for p in predicates):
                                    continue
                                added = exp.Between(this=destination.copy(),
                                    low=predicate.args['low'].copy(), high=predicate.args['high'].copy())
                                block.set('where', exp.Where(this=exp.and_(block.args['where'].this.copy(), added)))
                                authority.bindings.append(RangeLocator(column=physical, statement_index=index))
                                declared.add(physical)
                                known.add(key)
                                changed = True
                                audit.append({'action': 'equivalent_inner_join_range_pushdown',
                                    'statement_index': index, 'side': authority.side,
                                    'source': predicate.sql(dialect='postgres'), 'added': added.sql(dialect='postgres')})
        op.sql = root.sql(dialect='postgres')
    return result, audit


def partition_aggregates_to_windows(sql, schema):
    """Avoid O(N²) per-row recomputation of an identical full-partition sum.

    Only a single physical-table SELECT, whole primary-key partitions, and a
    scalar aggregate over that SAME table with ONLY correlated equalities.
    Nullable partition keys, joins, grouping, subquery filters and partial
    partitions fail closed. This proof deliberately excludes general decorrelation.
    """
    root = sqlglot.parse_one(sql, read='postgres')
    if not isinstance(root, exp.Select) or any(root.args.get(k) for k in ('group', 'having', 'distinct', 'joins')):
        return sql, []
    source = root.args.get('from_')
    if source is None or not isinstance(source.this, exp.Table):
        return sql, []
    outer = source.this
    primary = {c.name for c in schema.columns if c.table == outer.name and c.is_primary_key}
    changes = []
    for subquery in list(root.find_all(exp.Subquery)):
        inner = subquery.this
        if subquery.find_ancestor(exp.Select) is not root or not isinstance(inner, exp.Select):
            continue
        if any(inner.args.get(k) for k in ('group', 'having', 'distinct', 'joins', 'limit', 'offset', 'with_')):
            continue
        inner_source = inner.args.get('from_')
        if inner_source is None or not isinstance(inner_source.this, exp.Table):
            continue
        table = inner_source.this
        if (table.name, table.db, table.catalog) != (outer.name, outer.db, outer.catalog):
            continue
        if table.alias_or_name == outer.alias_or_name or len(inner.expressions) != 1:
            continue
        aggregate = inner.expressions[0]
        aggregate = aggregate.this if isinstance(aggregate, exp.Alias) else aggregate
        if not isinstance(aggregate, (exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Count)):
            continue
        if not isinstance(aggregate.this, (exp.Column, exp.Star)):
            continue
        if aggregate.find(exp.Distinct, exp.Subquery, exp.Window, exp.Anonymous):
            continue
        where = inner.args.get('where')
        if where is None:
            continue
        conditions = list(where.this.flatten()) if isinstance(where.this, exp.And) else [where.this]
        partitions, valid = [], True
        for condition in conditions:
            if not isinstance(condition, exp.EQ) or not all(isinstance(c, exp.Column) for c in (condition.this, condition.expression)):
                valid = False
                break
            a, b = condition.this, condition.expression
            if a.table == outer.alias_or_name:
                a, b = b, a
            if (a.table != table.alias_or_name or b.table != outer.alias_or_name
                    or a.name != b.name or a.name not in primary):
                valid = False
                break
            partitions.append(b.copy())
        if not valid or not partitions:
            continue
        outer_where = root.args.get('where')
        if outer_where is not None:
            clauses = list(outer_where.this.flatten()) if isinstance(outer_where.this, exp.And) else [outer_where.this]
            allowed_names = {p.name for p in partitions}
            for clause in clauses:
                if not isinstance(clause, (exp.Between, exp.EQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
                    valid = False
                    break
                if (clause.find(exp.Subquery, exp.Func) or any(c.name not in allowed_names
                    or (c.table and c.table != outer.alias_or_name) for c in clause.find_all(exp.Column))):
                    valid = False
                    break
        if not valid or any(c.table not in ('', table.alias_or_name) for c in aggregate.find_all(exp.Column)):
            continue
        replacement = aggregate.copy()
        for col in replacement.find_all(exp.Column):
            col.set('table', exp.to_identifier(outer.alias_or_name))
        window = exp.Window(this=replacement, partition_by=partitions)
        changes.append({'action': 'equivalent_partition_aggregate_to_window',
                        'before': subquery.sql(dialect='postgres'), 'after': window.sql(dialect='postgres')})
        subquery.replace(window)
    return (root.sql(dialect='postgres'), changes) if changes else (sql, [])


def _resolve_column(column: exp.Column, schema: SchemaGraph) -> str | None:
    """Resolve lexical physical aliases, including correlated outer queries."""
    metadata = {f"{c.table}.{c.name}".lower() for c in schema.columns}
    block = column.find_ancestor(exp.Select, exp.Update)
    while block is not None:
        tables = [t for t in block.find_all(exp.Table)
                  if t.find_ancestor(exp.Select, exp.Update) is block]
        matches = [f"{t.name.lower()}.{column.name.lower()}" for t in tables
                   if (column.table.lower() == t.alias_or_name.lower() if column.table
                       else f"{t.name.lower()}.{column.name.lower()}" in metadata)]
        if len(matches) == 1:
            return matches[0] if matches[0] in metadata else None
        if matches:
            return None
        block = block.find_ancestor(exp.Select, exp.Update)
    return None

def scalar(value):
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        stamp = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        return stamp.replace(tzinfo=stamp.tzinfo or timezone.utc).timestamp()


def range_identity(column,schema):
    """Preserve physical/correlated bindings and resolve direct projected keys.

    The second resolver follows lexical CTE/derived direct-column projections;
    it does not turn computed expressions into physical workload authorities.
    """
    return _resolve_column(column,schema) or resolve_identity(column,schema)


def occurrences(transaction,key,schema):
    result=[]
    for index,statement in enumerate(transaction.statements):
        root=sqlglot.parse_one(statement.sql,read='postgres')
        blocks=([root] if isinstance(root,exp.Update) else [])+list(root.find_all(exp.Select))
        for position,node in enumerate(root.find_all(exp.Between)):
            if not isinstance(node.this,exp.Column) or range_identity(node.this,schema)!=key:
                continue
            block=node.find_ancestor(exp.Select,exp.Update)
            where=node.find_ancestor(exp.Where)
            if where is None or where.find_ancestor(exp.Select,exp.Update) is not block:
                continue
            parent=node.parent
            while parent is not None and parent is not where and isinstance(parent,(exp.And,exp.Paren)):
                parent=parent.parent
            if parent is not where:
                continue
            values=[]
            for name in ('low','high'):
                value=node.args[name]
                if isinstance(value,exp.Cast):
                    value=value.this
                sign=-1 if isinstance(value,exp.Neg) else 1
                value=value.this if isinstance(value,exp.Neg) else value
                if not isinstance(value,exp.Literal):
                    break
                values.append(value.this if sign==1 else -scalar(value.this))
            if len(values)==2:
                result.append({'statement_index':index,'query_block_index':blocks.index(block),
                               'between_index':position,'kind':statement.kind,'lower':values[0],'upper':values[1],
                               'predicate_sql':node.sql(dialect='postgres'),'column':key})
    return result


def _range_occurrences(transaction, key, schema) -> list[dict]:
    found = []
    for index, statement in enumerate(transaction.statements):
        root = sqlglot.parse_one(statement.sql, read="postgres")
        blocks = ([root] if isinstance(root, exp.Update) else []) + list(root.find_all(exp.Select))
        for node in root.find_all(exp.Between):
            if not isinstance(node.this, exp.Column) or _resolve_column(node.this, schema) != key:
                continue
            block = node.find_ancestor(exp.Select, exp.Update)
            where = node.find_ancestor(exp.Where)
            if where is None or where.find_ancestor(exp.Select, exp.Update) is not block:
                continue
            parent = node.parent
            while parent is not None and parent is not where and isinstance(parent, (exp.And, exp.Paren)):
                parent = parent.parent
            if parent is not where:
                continue
            values = []
            for name in ("low", "high"):
                value = node.args[name]
                if isinstance(value, exp.Cast):
                    value = value.this
                sign = -1 if isinstance(value, exp.Neg) else 1
                value = value.this if isinstance(value, exp.Neg) else value
                if not isinstance(value, exp.Literal):
                    break
                values.append(value.this if sign == 1 else -scalar(value.this))
            if len(values) != 2:
                continue
            found.append({"statement_index": index, "query_block_index": blocks.index(block),
                          "kind": statement.kind, "lower": values[0], "upper": values[1],
                          "predicate_sql": node.sql(dialect="postgres")})
    return found


def apply_bound_widths(base, case, schema, axes, widths, *, locate, max_statements):
    """Always rebuild from the immutable original SQL, not an accumulated patch."""
    child, child_case = base.model_copy(deep=True), case.model_copy(deep=True)
    roots = [sqlglot.parse_one(s.sql, read='postgres') for s in child.statements]
    for side, axis in axes.items():
        width = int(round(widths[side]))
        if not 1 <= width <= axis.max_width:
            raise ValueError('requested width outside measured domain')
        upper = axis.lower + (width - 1) * axis.step
        for locator in axis.locators:
            root = roots[locator['statement_index']]
            node = locate(root, locator, schema)
            node.set('high', exp.Literal.number(str(int(upper)) if upper.is_integer() else str(upper)))
        for entry in child_case.scope_plan:
            if entry['side'] == side:
                entry['upper'] = upper
    for statement, root in zip(child.statements, roots):
        statement.sql = root.sql(dialect='postgres')
    from Generation.semantic_review.sql import validate_transaction
    validate_transaction(child, child_case, schema, max_statements)
    return child, child_case
