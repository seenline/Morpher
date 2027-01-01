"""Design an initial latency candidate and bind its permitted read/update ranges."""
import json
from Generation.initial_generation.candidate import _history_context, _history_reuse_errors, _schema_context, _sql_guards, business_errors, prepare_case, record_authority, validate_case
from Generation.tools.config import skill_text



def proposal_prompt(schema, history, target, ratio, seed, feedback=None):
    context = {'target_latency_sec': target, 'read_time_ratio': ratio, 'seed': seed,
        'schema': _schema_context(schema), 'history_numeric_reference': _history_context(history, target)}
    if history:
        context['dataset_scale_reference_not_live_guarantee'] = next(
            (h.dataset_row_counts for h in reversed(history) if h.dataset_row_counts), {})
        context['measured_work_reference'] = [dict(latency_sec=h.latency_sec,
            read_sec=h.read_time_sec, write_sec=h.write_time_sec,
            actual_rows=[v for v in (h.execution_evidence.get('statement_actual_rows') or []) if isinstance(v, (int, float))],
            kinds=[v for v in (h.execution_evidence.get('statement_kinds') or []) if v in ('SELECT', 'UPDATE')])
            for h in sorted(history, key=lambda x: abs(x.latency_sec-target))[:6]]
    if feedback:
        context['measured_feedback_and_task'] = feedback
    task = ''
    if feedback and feedback.get('task_kind') == 'validity_repair':
        task = (skill_text('refinement/repair', 'repair_task').format(
            instruction=feedback.get('instruction', '')))
    elif feedback and feedback.get('reason'):
        task = (skill_text('refinement/latency', 'performance_task').format(
            instruction=feedback.get('instruction', '')))
    return task + (
        skill_text('generation/latency', 'proposal') + json.dumps(context, ensure_ascii=False, default=str))


def hydrate(proposal, schema, history, target, ratio, identifier, *, resolve_join_lineage=False):
    case, tx, resolver, closure_errors = prepare_case(
        proposal, schema, target, ratio, identifier, max_statements=4,
        resolve_join_lineage=resolve_join_lineage)
    from Generation.range_tuning.ranges import _range_occurrences
    checks = _sql_guards(tx, case, schema, relation_resolver=resolver) + _history_reuse_errors(case, tx, history)
    validate_case(case, checks + business_errors(case, tx, schema, closure_errors))
    for authority in proposal.range_authorities:
        record_authority(case, authority)
        for b in authority.bindings:
            matches = [x for x in _range_occurrences(tx, b.column, schema) if x['statement_index'] == b.statement_index]
            if len(matches) != 1:
                raise ValueError(f'{b}: expected one conjunctive BETWEEN')
            occurrence = matches[0]
            case.scope_plan.append({'side': authority.side, 'column': b.column,
                'lower': occurrence['lower'], 'upper': occurrence['upper'], 'adjustable': True,
                'statement_index': b.statement_index})
    return case, tx
