"""Small fresh portfolio -> measured two-axis control -> independent verification.

No historical SQL/column-set reuse, generated workload padding, or target-specific
SQL template. Semantic review remains independent; only its utility floor is
relaxed. Candidate and probe quotas are identical in serial and parallel runs.
"""

from __future__ import annotations
from Generation.initial_generation.latency_proposal import proposal_prompt, hydrate

import json
import time
from pathlib import Path
from threading import Event, Lock

import sqlglot
from sqlglot import exp

from Generation.initial_generation.candidate import (
    CompactReviewResponse,
    build_compact_review_prompt,
)
from Generation.tools.config import skill_text
from Generation.tools.models import FocusedProposal, ScoredTransaction
from Generation.semantic_review.sql import semantic_rejection

from Generation.workflow.latency_budget import WorkBudget
from Generation.range_tuning.latency_bounds import (
    apply_widths,
    bind_axes,
)
from Generation.tools.latency_llm import ChatModel
from Generation.tools.latency_pool import DatabaseMeasurementPool
from Generation.range_tuning.latency_response import suggest_widths
from Generation.semantic_review.latency_score import build_score


class ProbeFailure(ValueError):
    def __init__(self, evidence, widths):
        self.evidence, self.widths = evidence, widths
        super().__init__(str(evidence.get('error', evidence.get('status'))))


def workload_signature(sql):
    """Ignore formatting and range literals when detecting a no-op replan."""
    root = sqlglot.parse_one(sql, read='postgres')
    for node in root.find_all(exp.Between):
        for key in ('low', 'high'):
            if isinstance(node.args.get(key), exp.Literal):
                node.set(key, exp.Literal.number('0'))
    return root.sql(dialect='postgres', comments=False)


def verify_workload_changed(proposal, feedback):
    if not feedback or not feedback.get('reason') or not feedback.get('previous'):
        return
    if feedback.get('task_kind') == 'validity_repair':
        return
    old = feedback.get('exhausted_proposal', feedback['previous'])['operations']
    kind = {'read': 'SELECT', 'write': 'UPDATE'}.get(feedback.get('rewrite_side_only'))
    before = [workload_signature(op['sql']) for op in old if kind is None or op['kind'] == kind]
    after = [workload_signature(op.sql) for op in proposal.operations if kind is None or op.kind == kind]
    if before == after:
        raise ValueError(skill_text('refinement/latency', 'unchanged_structure'))


def joint_error(item, case, settings):
    e = item.execution_evidence
    if e.get('status') != 'SUCCESS' or not e.get('work_quality', {}).get('effective_work', True):
        return (float('inf'), float('inf'))
    latencies = e.get('latency_samples_sec') or [e['latency_sec']]
    ratios = e.get('read_time_ratio_samples') or [e['actual_read_time_ratio']]
    le = max(abs(x / case.target_latency_sec - 1) for x in latencies)
    re = max(abs(x - case.requested_read_time_ratio) for x in ratios)
    a, b = le / max(settings.optimization_stop_latency_tolerance, 1e-9), re / max(settings.read_time_ratio_tolerance, 1e-9)
    return (max(a, b), a+b)


def checks(item, case, settings):
    e = item.execution_evidence
    latencies = e.get('latency_samples_sec') or [e['latency_sec']]
    ratios = e.get('read_time_ratio_samples') or [e['actual_read_time_ratio']]
    result = {'latency': all(abs(x/case.target_latency_sec-1) <= settings.optimization_stop_latency_tolerance for x in latencies),
        'read_time_ratio': all(abs(x-case.requested_read_time_ratio) <= settings.read_time_ratio_tolerance for x in ratios),
        'semantic': item.score.semantic_strength_score >= settings.optimization_stop_semantic_score,
        'effective_work': e.get('work_quality', {}).get('effective_work', False),
        'repeated_validation': bool(e.get('validation_complete')) and len(latencies) >= 2}
    result['stable_target_samples'] = result['latency'] and result['read_time_ratio'] and result['repeated_validation']
    result['all'] = all(result.values())
    return result


def verify_preserved_side(proposal, feedback):
    """A read rewrite is not permission to reset a tuned write statement."""
    if not feedback or 'preserve_statements' not in feedback:
        return
    expected = feedback['preserve_statements']
    if len(proposal.operations) != feedback['statement_count']:
        raise ValueError('side replan changed statement count/order')
    for index, item in expected.items():
        operation = proposal.operations[int(index)]
        normalize = lambda sql: sqlglot.parse_one(sql, read='postgres').sql(dialect='postgres', comments=False)
        if operation.kind != item['kind'] or normalize(operation.sql) != normalize(item['sql']):
            raise ValueError(f'side replan changed protected statement {index}')


def timeout_widths(transaction, evidence, widths, previous=None):
    """Narrow the failed statement's side, not an already successful partner."""
    position = len(evidence.get('statement_kinds') or [])
    side = ('read' if transaction.statements[position].kind == 'SELECT' else 'write') if position < len(transaction.statements) else None
    result = dict(widths)
    for key in ([side] if side else list(widths)):
        if previous is not None and previous[key] < widths[key]:
            result[key] = max(1, round((previous[key]+widths[key])/2))
        else:
            result[key] = max(1, round(widths[key]/8))
    return result


def execute_focused_search(state):
    from Generation.tools.execute_transaction import _annotate_work_quality
    started = time.perf_counter()
    settings = state['settings'].model_copy(update={'statement_timeout_sec': min(state['settings'].statement_timeout_sec, max(5., state['target_latency_sec']*2.5))})
    target, ratio = state['target_latency_sec'], state['target_read_time_ratio']
    schema, history = state['schema'], state['history']
    count = settings.focused_candidate_count
    probes = settings.focused_search_probes
    final_probes = settings.focused_final_refinements
    work = WorkBudget({'optimization_trials': probes + final_probes, 'calibration_jobs': 0,
        'db_executions': count*4 + probes*2 + final_probes*4 + 3 + settings.focused_side_replans*4,
        'llm_requests': count*6 + 6 + settings.focused_side_replans*4,
        'repair_attempts': count + settings.focused_side_replans},
        {'db_executions': settings.validation_max_samples+1, 'llm_requests': 2,
         'optimization_trials': final_probes})
    settings._work_budget = work
    settings._search_stop = Event()
    budget = settings._run_budget
    if budget:
        budget.work = work
    llm = ChatModel(settings.model_copy(update={'llm_thinking': settings.focused_review_thinking}))
    generator = ChatModel(settings.model_copy(update={'llm_thinking': settings.focused_generation_thinking}))
    replanner = ChatModel(settings.model_copy(update={'llm_thinking': settings.focused_review_thinking,
        'llm_max_tokens': max(settings.llm_max_tokens or 8192, 12288)}))
    pool = DatabaseMeasurementPool(settings)
    trace, errors, families, archive = [], [], [], []
    generation_intervals = []
    trace_path = Path(state['output_path']).with_suffix('.trace.jsonl')
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text('', encoding='utf-8')
    lock = Lock()
    first_measured = None
    from Generation.workflow.recovery import WorkRegistry
    work_registry = WorkRegistry()
    workers = max(1, min(count, state.get('llm_concurrency', 3))) if state.get('parallel_llm', True) else 1

    def event(stage, **data):
        with lock:
            trace.append({'stage': stage, 'elapsed_sec': time.perf_counter()-started, **data})
            with trace_path.open('a', encoding='utf-8') as log:
                log.write(json.dumps(trace[-1], ensure_ascii=False, default=str)+'\n')
            if budget:
                budget.set_search_progress({'controller': 'focused', 'latest_event': trace[-1],
                    'events': len(trace), 'archive_size': len(archive)})

    def score(case, tx, evidence, review):
        evidence = _annotate_work_quality(evidence)
        if evidence.get('status') != 'SUCCESS':
            raise ValueError('measurement: ' + str(evidence.get('error', evidence.get('status'))))
        return ScoredTransaction(transaction=tx,
            score=build_score(case, evidence, review.semantic_evaluation, settings.read_time_ratio_tolerance,
                              continuous_read_score=True), execution_evidence=evidence,
            semantic_evaluation=review.semantic_evaluation, case_judgement=review.case_judgement)

    def measure_probe(tx, case, warmups):
        evidence = pool.measure_repeated(tx, case, schema, repetitions=1, warmups=warmups)
        from Generation.selection.latency import measurement_disturbed
        if measurement_disturbed(evidence, target):
            event('measurement_disturbance', transaction_id=tx.transaction_id, evidence=evidence,
                  reason='wall time cannot be explained by database execution; one fresh retry, no slope learning')
            evidence = pool.measure_repeated(tx, case, schema, repetitions=1, warmups=1)
            if measurement_disturbed(evidence, target):
                evidence = {**evidence, 'status': 'MEASUREMENT_DISTURBED',
                            'error': 'repeated host/transport measurement disturbance'}
        return evidence

    def review(case, tx, final=False):
        guidance = skill_text('review/business', 'focused_review')
        from Generation.semantic_review.lineage import scope_facts, semantic_audit_guidance
        guidance += scope_facts(case) + semantic_audit_guidance(tx, schema)
        r = llm.complete(build_compact_review_prompt(schema, case, tx)+guidance, CompactReviewResponse,
                         model=settings.scorer_model, protected=not final)
        rejection = semantic_rejection(r.semantic_evaluation, 0.)
        if rejection:
            raise ValueError(rejection)
        return r

    def bootstrap(index, reviews, feedback=None, revision=0):
        original_feedback = feedback
        concise_retry = False
        for attempt in range(3):
            proposal = None
            evidence = None
            try:
                event('proposal_start', family=index, attempt=attempt)
                call_started = time.perf_counter()-started
                try:
                    reasoned = index < settings.focused_reasoned_candidates or bool(
                        original_feedback and original_feedback.get('reason'))
                    if (concise_retry) or (feedback
                            and 'output token limit' in feedback.get('error', '').lower()):
                        reasoned = False
                    client = replanner if reasoned else generator
                    prompt = proposal_prompt(schema, history, target, ratio,
                        state['seed']+index*1000+revision*100+attempt, feedback)
                    from Generation.structural_replanning.latency import planning_guidance
                    prompt += planning_guidance(schema, history, target, ratio)
                    from Generation.workflow.recovery import guidance
                    prompt += guidance()
                    if settings.focused_structural_operations:
                        from Generation.structural_replanning.latency import permission_prompt
                        prompt += permission_prompt()
                    proposal = client.complete(prompt, FocusedProposal)
                finally:
                    with lock:
                        generation_intervals.append({'started_sec': call_started,
                            'finished_sec': time.perf_counter()-started})
                event('proposal_received', family=index, attempt=attempt, proposal=proposal.model_dump())
                from Generation.semantic_review.lineage import complete_declared_keys
                proposal, added = complete_declared_keys(proposal, schema)
                if added:
                    event('schema_key_completion', family=index, keys=added)
                verify_preserved_side(proposal, original_feedback)
                if settings.focused_structural_operations:
                    from Generation.structural_replanning.latency import verify_operation
                    verify_operation(proposal, original_feedback)
                verify_workload_changed(proposal, original_feedback)
                if not (original_feedback or {}).get('structural_operation'):
                    from Generation.structural_replanning.latency import verify_capacity_redesign
                    verify_capacity_redesign(proposal, original_feedback)
                from Generation.range_tuning.ranges import (
                    propagate_authorized_ranges,
                )
                proposal, range_changes = propagate_authorized_ranges(proposal, schema)
                from Generation.range_tuning.ranges import complete_linked_ranges
                proposal, linked_changes = complete_linked_ranges(proposal, schema)
                range_changes.extend(linked_changes)
                from Generation.range_tuning.ranges import validate_outer_scopes
                validate_outer_scopes(proposal, schema)
                if range_changes:
                    event('range_pushdown', family=index, changes=range_changes)
                case, tx = hydrate(proposal, schema, history, target, ratio, f'focused-{index}-v{revision}', resolve_join_lineage=True)
                if (settings.focused_structural_operations
                        and (original_feedback or {}).get('structural_operation')):
                    measured_proposal = proposal.model_copy(deep=True)
                    measured_proposal.business_closure = tx.business_closure
                    for operation, statement in zip(measured_proposal.operations, tx.statements):
                        operation.sql = statement.sql
                    verify_operation(measured_proposal, original_feedback)
                case.proposal_normalizations.extend(range_changes)
                record_case = case
                domains = pool.load_control_bounds(case, schema)
                axes = bind_axes(proposal.range_authorities, tx, schema, domains)
                widths = {s: round(a.width) for s, a in axes.items()}
                preflight = pool.estimate(tx, case, schema)
                if preflight.get('status') not in {'SUCCESS', 'ESTIMATED'}:
                    raise ValueError('preflight: '+str(preflight.get('error', preflight.get('status'))))
                work_registry.admit(proposal, original_feedback)
                review_future = reviews.submit(review, case, tx)
                evidence = measure_probe(tx, case, 1)
                r = review_future.result()
                from Generation.workflow.recovery import narrow_timeouts
                tx_probe, record_case, evidence, widths = narrow_timeouts(
                    tx, case, schema, axes, evidence, measure_probe,
                    lambda stage, **kw: event(stage, family=index, **kw))
                item = score(record_case, tx_probe, evidence, r)
                work_registry.remember(proposal)
                family = {'index': index, 'revision': revision, 'base': tx, 'case': case, 'axes': axes, 'review': r,
                    'proposal': proposal, 'observations': [], 'visited': {tuple(sorted(widths.items()))},
                    'failures': 0, 'stopped': False,
                    'capacity_history': (original_feedback or {}).get('capacity_history', []),
                    'structural_attempts': (original_feedback or {}).get('structural_attempts', [])}
                record = {'family': family, 'case': record_case,
                          'item': item, 'widths': widths}
                event('initial_measured', family=index, widths=widths,
                    latency_sec=evidence.get('latency_sec'), read_ratio=evidence.get('actual_read_time_ratio'))
                if (original_feedback or {}).get('structural_operation'):
                    event('structural_operation_measured', family=index,
                          request=original_feedback['structural_operation'],
                          before_read_sec=original_feedback.get('actual_read_sec'),
                          before_write_sec=original_feedback.get('actual_write_sec'),
                          after_read_sec=evidence.get('read_execution_sec'),
                          after_write_sec=evidence.get('write_execution_sec'),
                          note='Unpaired measurements describe observations, not a causal effect estimate.')
                return record
            except Exception as exc:
                if settings._search_stop.is_set():
                    raise
                message = f'{type(exc).__name__}: {exc}'
                if evidence and evidence.get('status') == 'TIMEOUT':
                    completed = len(evidence.get('statement_kinds') or [])
                    failed_kind = tx.statements[min(completed, len(tx.statements)-1)].kind
                    message += (skill_text('refinement/repair', 'timeout').format(
                        failed_kind=failed_kind, widths=widths))
                concise_retry = concise_retry or 'output token limit' in message.lower()
                event('proposal_rejected', family=index, attempt=attempt, error=message)
                transport_output_retry = proposal is None and any(
                    marker in message.lower() for marker in
                    ('output token limit', 'json', 'validation error', 'readtimeout', 'connecttimeout'))
                from Generation.workflow.recovery import retry_allowed
                if not retry_allowed(attempt, message, proposal, work):
                    raise
                if transport_output_retry:
                    event('bounded_output_retry', family=index, error=message,
                          reason='uses existing LLM quota, preserves structural repair tickets')
                feedback = {**(original_feedback or {}), 'error': message,
                            'previous': proposal.model_dump() if proposal else None}
                if not (original_feedback or {}).get('reason'):
                    from Generation.structural_replanning.latency import repair_guidance
                    feedback.update(repair_guidance(message))
        raise RuntimeError('proposal attempts exhausted')

    def measure_child(family, widths, decision):
        case = family['case']
        tx, child_case = apply_widths(family['base'], case, schema, family['axes'], widths)
        tx.transaction_id = family['base'].transaction_id + '-r' + str(len(family['visited']))
        evidence = measure_probe(tx, child_case, 0)
        event('numeric_probe', family=family['index'], decision=decision, widths=widths,
            status=evidence.get('status'), latency_sec=evidence.get('latency_sec'),
            read_ratio=evidence.get('actual_read_time_ratio'), database_worker=evidence.get('database_worker_id'))
        if evidence.get('status') != 'SUCCESS':
            raise ProbeFailure(evidence, widths)
        item = score(child_case, tx, evidence, family['review'])
        return {'family': family, 'case': child_case, 'item': item, 'widths': widths}

    def accept(record):
        nonlocal first_measured
        if first_measured is None:
            first_measured = time.perf_counter()-state.get('run_started_monotonic', started)
        family = record['family']
        if not any(f is family for f in families):
            families.append(family)
        family['observations'].append({'widths': record['widths'], 'evidence': record['item'].execution_evidence})
        archive.append(record)

    def next_proposal(family):
        widths, decision = suggest_widths(family['observations'], family['axes'], target, ratio,
            visited=family['visited'], latency_tolerance=settings.optimization_stop_latency_tolerance,
            read_ratio_tolerance=settings.read_time_ratio_tolerance)
        signature = tuple(sorted(widths.items()))
        family['last_response_decision'] = decision
        if signature in family['visited']:
            event('family_stop', family=family['index'], reason='range saturation or repeated numerical proposal')
            family['stopped'] = True
            return None
        family['visited'].add(signature)
        return widths, decision

    selected = None
    initial_count = 0
    try:
        from Generation.workflow.schedule import run_search
        selected, initial_count = run_search(settings=settings, count=count, workers=workers,
            probes=probes, final_probes=final_probes, work=work, pool=pool, schema=schema,
            bootstrap=bootstrap, measure_child=measure_child, accept=accept, next_proposal=next_proposal,
            score=score, review=review, event=event, archive=archive, errors=errors, target=target, ratio=ratio)
    except Exception as exc:
        errors.append({'stage': 'focused_controller', 'error': f'{type(exc).__name__}: {exc}'})
    finally:
        pool.close()
    if selected is None:
        from Generation.workflow.recovery import best_available
        selected = best_available(archive, settings)
        if selected:
            event('measured_fallback_retained', transaction_id=selected['item'].transaction.transaction_id,
                  reason='latest successful useful evidence; no fabricated confirmation or target success')
    from Generation.workflow.latency_budget import concurrency_summary
    result = {'mode': 'two_axis_search_with_recovery', 'target_latency_sec': target, 'target_read_time_ratio': ratio,
        'selected_transaction_count': int(selected is not None),
        'transactions': [selected['item'].model_dump()] if selected else [],
        'cases': [f['case'].model_dump() for f in families],
        'selected_cases': [selected['case'].model_dump()] if selected else [],
        'selected_target_checks': {selected['item'].transaction.transaction_id:
            checks(selected['item'], selected['case'], settings)} if selected else {},
        'candidate_pool_size': len(families), 'initial_candidate_slots': count,
        'generated_proposal_count': sum(e['stage'] == 'proposal_received' for e in trace),
        'initial_scored_candidate_count': initial_count,
        'optimization_event_count': (sum(e['stage'] == 'numeric_probe' for e in trace)),
        'final_refinement_event_count': sum(e['stage'] == 'final_refinement' for e in trace),
        'optimization_trace': trace,
        'candidate_archive': [{k: v.model_dump() if hasattr(v, 'model_dump') else v
                               for k, v in r.items() if k != 'family'} for r in archive],
        'errors': errors, 'failure_summary': errors if not selected else None,
        'work_budget': work.snapshot(), 'llm_timing': {'generation': generator.timing_snapshot(),
            'reasoned_generation_and_replanning': replanner.timing_snapshot(),
            'review': llm.timing_snapshot(), 'generation_thinking': settings.focused_generation_thinking,
            'review_thinking': settings.focused_review_thinking},
        'parallel_llm': {'enabled': state.get('parallel_llm', True),
            'database_measurement': pool.metadata()},
        'timing': {'total_wall_sec': time.perf_counter()-started,
            'focused_generation_concurrency': concurrency_summary(generation_intervals),
            'llm_service_worker_sum_sec': llm.timing_snapshot().get('http_elapsed_sec', 0)
                + generator.timing_snapshot().get('http_elapsed_sec', 0)
                + replanner.timing_snapshot().get('http_elapsed_sec', 0),
            'first_measured_candidate_from_command_sec': first_measured},
        'measurement_note': 'Real BEGIN-to-before-ROLLBACK wall time; SELECT/UPDATE client execution plus full-fetch times on both engines. No writes committed.',
        'search_note': ('Fresh LLM business/SQL proposal; numerical range control with permission-gated structural operations, final independent semantic review.'
                        if settings.focused_structural_operations else
                        'Fresh LLM business/SQL proposal; exact metadata derived from AST. Small portfolio, numerical range control, final independent semantic review.')}
    from Generation.workflow.recovery import selection_details
    result.update(selection_details(selected, settings))
    result['feedback_optimizer'] = 'focused'
    return {'settings': settings, 'result': result, 'events': [{'node': 'execute_focused_search',
        'elapsed_sec': time.perf_counter()-started, 'candidate_limit': count}]}
