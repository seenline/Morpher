"""Build evidence for semantic review and interpret business-rule checks."""

from collections import Counter
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from Generation.tools.config import skill_text
from Generation.range_tuning.ranges import occurrences


def synchronized_scope_evidence(schema, case, tx):
    """Describe actual shared knobs after checking every current SQL locator.

    This proves controller membership/current bounds, not business correctness
    or the equivalence of arbitrary additional predicates.
    """
    groups = []
    for side, kind in [('read', 'SELECT'), ('write', 'UPDATE')]:
        entries = [e for e in case.scope_plan if e.get('adjustable') and e['side'] == side]
        controls = [c for c in case.workload_controls if c.side == side]
        if not entries:
            if controls:
                raise ValueError('Missing verified scope entries for ' + side)
            continue
        if len(controls) != 1 or set(controls[0].columns) != {e['column'] for e in entries}:
            raise ValueError('Scope evidence omits a declared synchronized binding')
        expected = {i for i, s in enumerate(tx.statements) if s.kind == kind}
        if ({e['statement_index'] for e in entries} != expected
                or set(controls[0].statement_indices) != expected):
            raise ValueError('Scope evidence must cover all statements of its side')
        actual = []
        for column in sorted({e['column'] for e in entries}):
            indices = {e['statement_index'] for e in entries if e['column'] == column}
            actual.extend(o for o in occurrences(tx, column, schema)
                          if o['statement_index'] in indices and o['kind'] == kind)
        def identity(e):
            return (e['statement_index'], e['column'], e['between_index'],
                    e['query_block_index'], float(e['lower']), float(e['upper']))
        if Counter(map(identity, entries)) != Counter(map(identity, actual)):
            raise ValueError('Scope evidence disagrees with current SQL predicates')
        intervals = {(float(e['lower']), float(e['upper'])) for e in actual}
        if len(intervals) != 1:
            raise ValueError('Synchronized scope has inconsistent current intervals')
        lower, upper = next(iter(intervals))
        independent=(controls[0].independent_of_write_population if side=='read'
                     else controls[0].independent_of_read_population)
        groups.append({'side': side, 'independent_knob_count': int(independent),
                       'current_lower': lower, 'current_upper': upper,
                       'bindings': actual})
    return {'source': 'program scope plan checked against current SQL AST',
            'groups': groups,
            'normalizations_at_structure_creation': case.proposal_normalizations,
            'meaning': skill_text('review/resources', 'scope_evidence')}


@dataclass(frozen=True)
class Unit:
    quantity: int = 0
    money: int = 0
    mixed: bool = False


SCALAR = Unit()
QUANTITY = Unit(quantity=1)
MONEY = Unit(money=1)
PRICE = Unit(quantity=-1, money=1)
MIXED = Unit(mixed=True)
UNITS = {
    'stock.s_ytd': QUANTITY,
    'stock.s_quantity': QUANTITY,
    'order_line.ol_quantity': QUANTITY,
    'order_line.ol_amount': MONEY,
    'item.i_price': PRICE,
    'stock.s_order_cnt': SCALAR,
    'stock.s_remote_cnt': SCALAR,
}
QUANTITY_TARGETS = {'stock.s_ytd', 'stock.s_quantity'}


def common_unit(units):
    if any(unit is None for unit in units):
        return None
    dimensions = {unit for unit in units if unit != SCALAR}
    if len(dimensions) > 1 or MIXED in dimensions:
        return MIXED
    return next(iter(dimensions), SCALAR)


class UnitAnalysis:
    def __init__(self, query, schema):
        scopes = list(traverse_scope(query))
        self.root = scopes[-1]
        self.scopes = {id(scope.expression): scope for scope in scopes}
        self.columns = {}
        for column in schema.columns:
            self.columns.setdefault(column.table.lower(), set()).add(column.name.lower())
        self.memo = {}

    def output(self, scope, name):
        expressions = scope.expression.expressions
        names = scope.outer_columns or [value.alias_or_name for value in expressions]
        indices = [i for i, value in enumerate(names) if value.lower() == name.lower()]
        if len(indices) != 1 or indices[0] >= len(expressions):
            return None
        return self.infer(expressions[indices[0]], scope)

    def source_has_column(self, source, name):
        if isinstance(source, exp.Table):
            return name.lower() in self.columns.get(source.name.lower(), set())
        if isinstance(source, Scope):
            names = source.outer_columns or [e.alias_or_name for e in source.expression.expressions]
            return name.lower() in {value.lower() for value in names}
        return False

    def column(self, column, scope):
        cursor = scope
        while cursor is not None:
            sources = {name.lower(): pair[1] for name, pair in cursor.selected_sources.items()}
            if column.table:
                candidates = [sources[column.table.lower()]] if column.table.lower() in sources else []
            else:
                candidates = [source for source in sources.values() if self.source_has_column(source, column.name)]
            if len(candidates) > 1:
                return None
            if candidates:
                source = candidates[0]
                if isinstance(source, exp.Table):
                    return UNITS.get(f'{source.name.lower()}.{column.name.lower()}')
                return self.output(source, column.name) if isinstance(source, Scope) else None
            cursor = cursor.parent
        return None

    def infer(self, value, scope):
        key = (id(value), id(scope))
        if key in self.memo:
            return self.memo[key]
        self.memo[key] = None
        unit = self._infer(value, scope)
        self.memo[key] = unit
        return unit

    def _infer(self, value, scope):
        if isinstance(value, (exp.Alias, exp.Paren, exp.Cast, exp.Neg, exp.Window)):
            return self.infer(value.this, scope)
        if isinstance(value, exp.Column):
            return self.column(value, scope)
        if isinstance(value, exp.Null) or isinstance(value, exp.Literal) and not value.is_string:
            return SCALAR
        if isinstance(value, (exp.Add, exp.Sub)):
            return common_unit([self.infer(value.this, scope), self.infer(value.expression, scope)])
        if isinstance(value, (exp.Mul, exp.Div)):
            left, right = self.infer(value.this, scope), self.infer(value.expression, scope)
            if left is None or right is None:
                return None
            if left.mixed or right.mixed:
                return MIXED
            sign = -1 if isinstance(value, exp.Div) else 1
            return Unit(left.quantity + sign * right.quantity, left.money + sign * right.money)
        if isinstance(value, exp.Subquery):
            child = self.scopes.get(id(value.this))
            if child is not None and len(child.expression.expressions) == 1:
                return self.infer(child.expression.expressions[0], child)
            return None
        if isinstance(value, exp.Case):
            branches = [branch.args['true'] for branch in value.args.get('ifs', [])]
            if value.args.get('default') is not None:
                branches.append(value.args['default'])
            return common_unit([self.infer(branch, scope) for branch in branches])
        if isinstance(value, exp.Distinct) and len(value.expressions) == 1:
            return self.infer(value.expressions[0], scope)
        if isinstance(value, exp.Func):
            name = value.sql_name()
            if name == 'COUNT':
                return SCALAR
            if name in ('SUM', 'AVG', 'MIN', 'MAX', 'ABS', 'ROUND', 'NULLIF'):
                return self.infer(value.this, scope)
            if name in ('COALESCE', 'GREATEST', 'LEAST'):
                operands = ([value.this] if value.this is not None else []) + list(value.expressions)
                return common_unit([self.infer(operand, scope) for operand in operands])
        return None


def assignments(update):
    for assignment in update.expressions:
        if not isinstance(assignment, exp.EQ):
            continue
        left, right = assignment.this, assignment.expression
        if isinstance(left, exp.Column):
            yield left.name, right
        elif isinstance(left, exp.Tuple):
            if isinstance(right, exp.Tuple) and len(left.expressions) == len(right.expressions):
                yield from ((column.name, value) for column, value in zip(left.expressions, right.expressions))
            elif isinstance(right, exp.Subquery) and isinstance(right.this, exp.Select):
                if len(left.expressions) == len(right.this.expressions):
                    for column, value in zip(left.expressions, right.this.expressions):
                        single = right.copy()
                        single.this.set('expressions', [value.copy()])
                        yield column.name, single


def quantity_unit_violations(sqls, schema):
    errors = []
    for index, text in enumerate(sqls):
        update = sqlglot.parse_one(text, read='postgres')
        if not isinstance(update, exp.Update) or not isinstance(update.this, exp.Table):
            continue
        for column, value in assignments(update):
            target = f'{update.this.name.lower()}.{column.lower()}'
            if target not in QUANTITY_TARGETS:
                continue
            query = exp.Select(expressions=[exp.alias_(value.copy(), '__resource_value')])
            query.set('from_', exp.From(this=update.this.copy()))
            source = update.args.get('from_')
            joins = [exp.Join(this=source.this.copy(), kind='CROSS')] if source else []
            query.set('joins', joins + [join.copy() for join in update.args.get('joins', [])])
            if update.args.get('with_') is not None:
                query.set('with_', update.args['with_'].copy())
            analysis = UnitAnalysis(query, schema)
            unit = analysis.infer(query.expressions[0], analysis.root)
            if unit is not None and (unit.money != 0 or unit.mixed):
                errors.append(f'statement {index}: {target} requires quantity, but its assignment has '
                              'provable monetary or incompatible units through its SQL value lineage')
    return errors


def redundant_join_violations(sqls):
    """Prove only the narrow LEFT JOIN + duplicate-collapse padding pattern."""
    errors=[]
    for index,text in enumerate(sqls):
        root=sqlglot.parse_one(text,read='postgres')
        for query in root.find_all(exp.Select):
            if not (query.args.get('group') or query.args.get('distinct')):
                continue
            aggregates = list(query.find_all(exp.AggFunc)) + [
                node for node in query.find_all(exp.Anonymous)
                if node.name.lower() == 'jsonb_agg'
            ]
            if query.find(exp.Star) or any(node.find_ancestor(exp.Select) is query for node in aggregates):
                continue
            columns=[c for c in query.find_all(exp.Column) if c.find_ancestor(exp.Select) is query]
            if any(not c.table for c in columns):
                continue
            for join in query.args.get('joins',[]):
                if join.side!='LEFT' or not isinstance(join.this,exp.Table) or join.args.get('using'):
                    continue
                alias=join.this.alias_or_name.lower();on=join.args.get('on')
                if on is None:
                    continue
                outside=[c for c in columns if c is not on and not any(parent is on for parent in _parents(c))]
                if not any(c.table.lower()==alias for c in outside):
                    errors.append(f'statement {index}: LEFT JOIN {join.this.name} contributes no value or filter '
                                  'outside its ON clause, and duplicate expansion is discarded by grouping/distinct; '
                                  'this removable join is resource padding, not business work')
    return errors


def _parents(node):
    while node.parent is not None:
        node=node.parent
        yield node
