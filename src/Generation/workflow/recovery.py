"""Bounded, target-independent recovery. Never turn failed measurements into evidence."""
import hashlib
import json
import re
from threading import Lock

import sqlglot
from sqlglot import exp

from Generation.tools.config import skill_text


def recoverable(error):
    text = str(error).lower()
    fatal = any(marker in text for marker in (
        'payment', 'insufficient balance', 'insufficient_balance', 'unauthorized',
        'authentication', 'api key', 'budget', 'searchstopped', 'cancellederror',
        'cancelederror', 'user cancel', 'user request', 'cancelled by', 'canceled by',
        'connection refused', 'could not connect', 'server closed the connection'))
    http_error = re.search(r'(?:http\S*\s*|status(?: code)?\s*[:=]?\s*|error code\s*[:=]?\s*)40[123]\b', text)
    return not fatal and not http_error


def retry_allowed(attempt, error, proposal, work):
    if attempt >= 2 or not recoverable(error):
        return False
    if any(k in work.limits and work.available(k) < n
           for k, n in (('llm_requests', 2), ('db_executions', 2))):
        return False
    transport = proposal is None and any(m in str(error).lower() for m in (
        'output token limit', 'json', 'validation error', 'readtimeout', 'connecttimeout'))
    return transport or work.take('repair_attempts', 'targeted_candidate_repair')


def guidance():
    return skill_text('generation/latency', 'executable_contract')


def side_signature(proposal, side):
    """Within-run work fingerprint, not historical SQL reuse or latency prediction.

    Strip range widths and table alias spelling, retain business predicates,
    source expressions, assignment values and grouping. CTE lineage stays intact.
    """
    kind = 'SELECT' if side == 'read' else 'UPDATE'
    signatures = []
    for op in proposal.operations:
        if op.kind != kind:
            continue
        root = sqlglot.parse_one(op.sql, read='postgres')
        aliases = {}
        tables = list(root.find_all(exp.Table))
        for index, table in enumerate(tables):
            aliases.setdefault(table.alias_or_name, []).append(f'_work_t{index}')
        for col in root.find_all(exp.Column):
            mapped = aliases.get(col.table, [])
            if len(mapped) == 1:
                col.set('table', exp.to_identifier(next(iter(mapped))))
        for table in tables:
            mapped = aliases.get(table.alias_or_name, [])
            if len(mapped) == 1:
                table.set('alias', exp.TableAlias(this=exp.to_identifier(mapped[0])))
        for node in root.find_all(exp.Between):
            for bound in ('low', 'high'):
                if isinstance(node.args.get(bound), exp.Literal):
                    node.set(bound, exp.Literal.number(0))
        signatures.append(root.sql(dialect='postgres', comments=False, normalize=True))
    return hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()


class WorkRegistry:
    """Reject re-entering an already measured exhausted side in the same run."""
    def __init__(self):
        self._lock = Lock()
        self._seen = {'read': set(), 'write': set()}

    def admit(self, proposal, feedback):
        if not feedback or feedback.get('task_kind') == 'validity_repair':
            return
        sides = feedback.get('rewrite_sides') or [feedback.get('rewrite_side_only')]
        with self._lock:
            repeated = [s for s in sides if s in self._seen
                        and side_signature(proposal, s) in self._seen[s]]
        if repeated:
            raise ValueError('duplicate measured capacity design on '+', '.join(repeated)+
                             '; change useful source computation, not bounds/aliases or a previous revision')

    def remember(self, proposal):
        with self._lock:
            for side in self._seen:
                self._seen[side].add(side_signature(proposal, side))


def narrow_timeouts(tx, case, schema, axes, evidence, measure, event, *, attempts=3):
    from Generation.range_tuning.latency_bounds import apply_widths
    from Generation.workflow.latency_search import timeout_widths
    widths = {s: round(a.width) for s, a in axes.items()}
    current_tx, current_case = tx, case
    for step in range(attempts):
        if evidence.get('status') != 'TIMEOUT':
            break
        proposed = timeout_widths(current_tx, evidence, widths)
        if proposed == widths:
            break
        widths = proposed
        current_tx, current_case = apply_widths(tx, case, schema, axes, widths)
        event('initial_timeout_narrow', widths=dict(widths), recovery_step=step+1,
              reason='shrink failed side; preserve completed partner; no LLM regeneration')
        evidence = measure(current_tx, current_case, 0)
    return current_tx, current_case, evidence, widths


def best_available(archive, settings):
    """Latest evidence per exact SQL; never resurrect a known invalid lineage.

    Fully confirmed target hits win. Otherwise prefer confirmed useful SQL;
    only if none exists return an explicitly UNCONFIRMED measured fallback.
    Selection labels belong to the result, not fabricated measurement fields.
    """
    import math

    from Generation.tools.evidence import transaction_sql_signature
    from Generation.workflow.latency_search import checks, joint_error

    latest = {}
    for record in archive:
        latest[transaction_sql_signature(record['item'].transaction)] = record
    candidates = []
    for signature, record in latest.items():
        family, item = record['family'], record['item']
        evidence = item.execution_evidence
        if (family.get('correctness_rejected') or signature in family.get('invalid_sql_signatures', set())
                or getattr(item.semantic_evaluation, 'correctness_violations', None)
                or evidence.get('status') != 'SUCCESS' or evidence.get('rollback') is not True
                or not evidence.get('work_quality', {}).get('effective_work')
                or not math.isfinite(joint_error(item, record['case'], settings)[0])):
            continue
        candidates.append(record)
    if not candidates:
        return None
    def rank(record):
        item = record['item']
        flags = checks(item, record['case'], settings)
        return (not flags['all'], not flags['repeated_validation'],
                item.score.semantic_strength_score < settings.optimization_stop_semantic_score,
                *joint_error(item, record['case'], settings), -item.score.semantic_strength_score)
    return min(candidates, key=rank)


def selection_details(record, settings):
    from Generation.workflow.latency_search import checks
    if record is None:
        return {'selection_status': 'NO_SELECTED_TRANSACTION',
                'selection_reason': 'No successfully measured useful candidate without known correctness defects.'}
    flags = checks(record['item'], record['case'], settings)
    status = ('SUCCESS' if flags['all'] else 'BEST_EFFORT_CONFIRMED'
              if flags['repeated_validation'] else 'BEST_EFFORT_UNCONFIRMED')
    return {'selection_status': status, 'selection_reason': {
        'SUCCESS': 'All existing target checks passed on repeated measurements.',
        'BEST_EFFORT_CONFIRMED': 'Repeatedly measured, but not all requested targets passed.',
        'BEST_EFFORT_UNCONFIRMED': 'Successful useful measured candidate retained; repeated confirmation incomplete. Not a target success.',
    }[status]}
