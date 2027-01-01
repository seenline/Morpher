"""Choose and constrain structural revisions to the read or update side."""

import json
import math
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from Generation.tools.config import skill_text
from Generation.tools.models import StructuralPermission
from Generation.semantic_review.lineage import _SEMANTIC_AUDIT_GUIDANCE

from Generation.range_tuning.latency_bounds import desired_side_times


@dataclass(frozen=True)
class Operation:
    name: str
    feature: str
    delta: int
    cost_direction: int
    effect: str


OPERATIONS = (
    Operation('aggregation_add', 'aggregation', 1, 1, skill_text('refinement/operations', 'aggregation_add')),
    Operation('aggregation_remove', 'aggregation', -1, -1, skill_text('refinement/operations', 'aggregation_remove')),
    Operation('order_add', 'order', 1, 1, skill_text('refinement/operations', 'order_add')),
    Operation('order_remove', 'order', -1, -1, skill_text('refinement/operations', 'order_remove')),
    Operation('window_add', 'window', 1, 1, skill_text('refinement/operations', 'window_add')),
    Operation('window_remove', 'window', -1, -1, skill_text('refinement/operations', 'window_remove')),
    Operation('distinct_add', 'distinct', 1, 1, skill_text('refinement/operations', 'distinct_add')),
    Operation('distinct_remove', 'distinct', -1, -1, skill_text('refinement/operations', 'distinct_remove')),
    Operation('filter_add', 'filter', 1, -1, skill_text('refinement/operations', 'filter_add')),
    Operation('filter_remove', 'filter', -1, 1, skill_text('refinement/operations', 'filter_remove')),
)
CATALOG = {o.name: o for o in OPERATIONS}


def features(sql):
    root = sqlglot.parse_one(sql, read='postgres')
    predicates = []
    def conjuncts(node):
        if isinstance(node, exp.And):
            return conjuncts(node.this) + conjuncts(node.expression)
        return [node]
    for where in root.find_all(exp.Where):
        predicates.extend(p for p in conjuncts(where.this) if not isinstance(p, exp.Between))
    ctes = list(root.find_all(exp.CTE))
    return {
        'aggregation': sum(1 for _ in root.find_all(exp.AggFunc)) + sum(len(g.expressions) for g in root.find_all(exp.Group)),
        'order': sum(1 for _ in root.find_all(exp.Order)),
        'window': sum(1 for _ in root.find_all(exp.Window)),
        'distinct': sum(1 for _ in root.find_all(exp.Distinct)),
        'filter': len(predicates),
        'materialized': sum(c.args.get('materialized') is True for c in ctes),
        'inline': sum(c.args.get('materialized') is False for c in ctes),
    }


def eligible(operation, f):
    return operation.delta > 0 or f[operation.feature] > 0


def choose_operation(record, target, ratio, side=None):
    family = record['family']
    permissions = getattr(family['proposal'], 'structural_permissions', [])
    tried = set(family.get('structural_attempts', []))
    evidence = record['item'].execution_evidence
    evidence = (evidence.get('measurement_samples') or [evidence])[-1]
    goals, _ = desired_side_times(evidence, target, ratio)
    candidates = []
    for permission in permissions:
        if permission.side not in {'read', 'write'} or (side and permission.side != side):
            continue
        op = CATALOG.get(permission.operation)
        if op is None or not permission.business_reason.strip():
            continue
        if op.feature == 'filter' and not permission.target:
            continue
        current = evidence[permission.side+'_execution_sec']
        wanted = 1 if goals[permission.side] > current else -1
        if op.cost_direction not in (0, wanted):
            continue
        kind = 'SELECT' if permission.side == 'read' else 'UPDATE'
        for index, statement in enumerate(record['item'].transaction.statements):
            token = f'{permission.side}:{index}:{op.name}'
            if statement.kind != kind or token in tried:
                continue
            f = features(statement.sql)
            if eligible(op, f):
                error = abs(current-goals[permission.side])/max(goals[permission.side], 1e-9)
                candidates.append((op.cost_direction == 0, -error, index, op.name, {
                    'operation': op.name, 'side': permission.side, 'statement_index': index,
                    'attempt_token': token, 'expected_direction': 'increase' if wanted > 0 else 'decrease',
                    'direction_is_hypothesis': True, 'business_reason': permission.business_reason,
                    'instruction': op.effect,
                    'target': permission.target,
                }))
    return min(candidates, key=lambda x: x[:4])[-1] if candidates else None


def plateau_side(record, target, ratio, tolerance=.05, *, latency_tolerance=.10, read_ratio_tolerance=.05):
    observations = record['family'].get('observations', [])
    if len(observations) < 2:
        return None
    def error(e):
        return max(abs(e['latency_sec']/target-1)/max(latency_tolerance, 1e-9),
                   abs(e['actual_read_time_ratio']-ratio)/max(read_ratio_tolerance, 1e-9))
    old, now = [o['evidence'] for o in observations[-2:]]
    if not all(e.get('status') == 'SUCCESS' for e in (old, now)):
        return None
    if error(now) <= 1 or error(old)-error(now) > tolerance:
        return None
    request = choose_operation(record, target, ratio)
    return request['side'] if request else None


def attach_request(feedback, record, target, ratio, side=None):
    request = choose_operation(record, target, ratio, side)
    if request is None:
        return False
    feedback['structural_operation'] = request
    feedback['instruction'] += skill_text('refinement/operations', 'apply_selected_operation')
    prior = list(record['family'].get('structural_attempts', []))
    feedback['structural_attempts'] = prior + [request['attempt_token']]
    return True


def verify_operation(proposal, feedback):
    request = (feedback or {}).get('structural_operation')
    if not request:
        return
    previous = feedback['previous']
    index = request['statement_index']
    op = CATALOG[request['operation']]
    permission = [p for p in previous.get('structural_permissions', [])
                  if p['side'] == request['side'] and p['operation'] == op.name
                  and p['business_reason'].strip()
                  and p.get('target') == request.get('target')]
    if not permission:
        raise ValueError('structural operation lacks original business permission')
    if len(proposal.operations) != len(previous['operations']):
        raise ValueError('structural operation changed statement count')
    before_contract = previous['business_closure']
    after_contract = proposal.business_closure
    if (before_contract['business_entity'] != after_contract.business_entity
            or set(before_contract['root_keys']) != set(after_contract.root_keys)
            or not set(before_contract['invariants']) <= set(after_contract.invariants)):
        raise ValueError('structural operation changed protected business identity/invariants')
    for i, (before, after) in enumerate(zip(previous['operations'], proposal.operations)):
        if before['kind'] != after.kind:
            raise ValueError('structural operation changed statement kinds/order')
        a = sqlglot.parse_one(before['sql'], read='postgres')
        b = sqlglot.parse_one(after.sql, read='postgres')
        if i != index:
            if a.sql(dialect='postgres') != b.sql(dialect='postgres'):
                raise ValueError('structural operation changed a protected statement')
            continue
        def clauses(root, only_ranges=False):
            result = set()
            def collect(n):
                if isinstance(n, exp.And):
                    collect(n.this); collect(n.expression)
                elif not only_ranges or isinstance(n, exp.Between):
                    result.add(n.sql(dialect='postgres'))
            for where in root.find_all(exp.Where):
                collect(where.this)
            return result
        if not clauses(a, True) <= clauses(b, True):
            raise ValueError('structural operation removed/changed an authorized range')
        if op.feature == 'filter':
            if not request.get('target'):
                raise ValueError('filter operation requires the exact originally authorized predicate')
            authorized = sqlglot.parse_one(request['target'], read='postgres').sql(dialect='postgres')
            removed, added = clauses(a)-clauses(b), clauses(b)-clauses(a)
            if ((op.delta > 0 and (removed or added != {authorized}))
                    or (op.delta < 0 and (added or removed != {authorized}))):
                raise ValueError('filter operation changed predicates beyond its exact permission')
        if op.name != 'filter_remove' and not clauses(a) <= clauses(b):
            raise ValueError('structural operation changed a fixed business filter')
        if isinstance(a, exp.Update):
            if [e.sql() for e in a.expressions] != [e.sql() for e in b.expressions]:
                raise ValueError('structural operation changed protected UPDATE assignments')
        fa, fb = features(before['sql']), features(after.sql)
        allowed = {op.feature, 'columns'}
        if op.feature == 'window':
            allowed.update({'aggregation', 'order'})
        if any(fa[key] != fb[key] for key in
               {'aggregation', 'order', 'window', 'distinct', 'filter', 'materialized', 'inline'} - allowed):
            raise ValueError('structural operation made an unauthorized additional feature change')
        changed = (fb[op.feature]-fa[op.feature])*op.delta > 0
        if not eligible(op, fa) or not changed:
            raise ValueError(f'structural operation {op.name} did not make its required AST change')
    proposal.structural_permissions = [StructuralPermission.model_validate(p)
                                       for p in previous.get('structural_permissions', [])]


def permission_prompt():
    names = ', '.join(CATALOG)
    return skill_text('refinement/operations', 'permissions').format(names=names)


def repair_guidance(error):
    """Give bounded retries a concrete task without exposing historical SQL."""
    instruction = skill_text('refinement/repair', 'default')
    if 'historical' in error and 'reuse' in error:
        instruction += skill_text('refinement/repair', 'history_collision')
    elif 'timeout' in error:
        instruction += skill_text('refinement/repair', 'unscalable_timeout')
    elif 'scope' in error.lower() or 'range' in error.lower():
        instruction += skill_text('refinement/repair', 'scope_binding')
    return {'task_kind': 'validity_repair', 'instruction': instruction + _SEMANTIC_AUDIT_GUIDANCE}


def verify_capacity_redesign(proposal, feedback):
    """Check every requested exhausted side; scheduling supplies boundary evidence."""
    if not feedback or not feedback.get('previous') or feedback.get('task_kind') == 'validity_repair':
        return
    reason = feedback.get('reason', '')
    requested = feedback.get('rewrite_sides')
    if requested is None:
        if not reason.startswith('full range too cheap'):
            return
        requested = [feedback.get('rewrite_side_only') or feedback.get('capacity_failed_side')]
    sides = [side for side in ('read', 'write') if side in requested]
    if not sides:
        return
    import sqlglot
    from sqlglot import exp
    def signature(sql):
        root = sqlglot.parse_one(sql, read='postgres')
        if isinstance(root, exp.Update):
            root.set('expressions', [exp.EQ(this=exp.column('_target'), expression=exp.Literal.number(0))])
        for n in root.find_all(exp.Literal):
            if n.find_ancestor(exp.Where) is None or n.find_ancestor(exp.Between) is not None:
                n.replace(exp.Literal.number(0))
        predicates = []
        for where in root.find_all(exp.Where):
            clone = where.copy()
            for col in clone.find_all(exp.Column):
                col.set('table', None)
            predicates.append(clone.sql(dialect='postgres'))
        return {'tables': sorted({t.name for t in root.find_all(exp.Table)}),
            'operators': sorted(type(n).__name__ for n in root.walk()
                if not isinstance(n, (exp.Identifier, exp.Literal, exp.Alias, exp.TableAlias, exp.Column))),
            'groups': [len(n.expressions) for n in root.find_all(exp.Group)], 'predicates': predicates}
    unchanged = []
    for side in sides:
        kind = {'read': 'SELECT', 'write': 'UPDATE'}[side]
        before = [signature(o['sql']) for o in feedback['previous']['operations'] if o['kind'] == kind]
        after = [signature(o.sql) for o in proposal.operations if o.kind == kind]
        if before == after:
            unchanged.append(side)
    if unchanged:
        raise ValueError(f'{", ".join(unchanged)} capacity redesign changed no scan/source/aggregation/predicate structure; '
                         'altering a SET constant or alias cannot address the measured exhausted side(s)')


def planning_guidance(schema, history, target, ratio):
    keys = {t.name: [f'{t.name}.{c.name}' for c in t.columns if c.is_primary_key] for t in schema.tables}
    references = []
    def distance(h):
        r, w = h.read_time_sec, h.write_time_sec
        if r is None or w is None:
            return 10+abs(math.log(max(h.latency_sec, 1e-6)/target))
        return abs(math.log(max(r, 1e-6)/max(target*ratio, 1e-6))) + abs(math.log(max(w, 1e-6)/max(target*(1-ratio), 1e-6)))
    for h in sorted(history, key=distance)[:8]:
        raw = h.execution_profile.get('numeric_work_features', {})
        e = h.execution_evidence
        references.append({'latency_sec': h.latency_sec, 'read_sec': h.read_time_sec,
            'write_sec': h.write_time_sec, 'tables': h.tables, 'columns': h.columns,
            'actual_statement_rows': [v for v in e.get('statement_actual_rows', []) if isinstance(v, (int, float))],
            'actual_update_input_rows': [v for v in e.get('statement_write_input_rows', []) if isinstance(v, (int, float))],
            'work_features': {k: v for k, v in raw.items() if k in
                {'joins', 'aggregates', 'groups', 'sorts', 'windows', 'range_predicates'}
                and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0}})
    return (_SEMANTIC_AUDIT_GUIDANCE + skill_text('generation/latency', 'capacity_planning') + json.dumps({
            'read_goal_sec': target*ratio, 'write_goal_sec': target*(1-ratio),
            'complete_primary_keys': keys, 'estimated_live_table_rows': schema.data_profile.get('estimated_table_rows', {}),
            'joint_numeric_history': references}, default=str))
