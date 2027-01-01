"""Event-driven fixed-work portfolio with fair entry and early confirmation."""
import math
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from Generation.tools.config import skill_text

from Generation.tools.evidence import transaction_sql_signature
from Generation.range_tuning.latency_bounds import desired_side_times


def probe_available(index, spent, alive, limit, reserve):
    remaining = limit-sum(spent.values())
    protected = sum(max(0, reserve-spent.get(i, 0)) for i in alive if i != index)
    return remaining > protected


def range_failures(record, target, ratio, settings=None):
    le = settings.optimization_stop_latency_tolerance if settings else .10
    re = settings.read_time_ratio_tolerance if settings else .05
    evidence = record['item'].execution_evidence
    e = (evidence.get('measurement_samples') or [evidence])[-1]
    overhead = max(0., e['latency_sec']-e['read_execution_sec']-e['write_execution_sec'])
    failures = []
    for side, axis in record['family']['axes'].items():
        cost = e.get(side+'_execution_sec', 0)
        width = record['widths'][side]
        share = ratio if side == 'read' else 1-ratio
        minimum = max(0., target*(1-le)-overhead)*max(0., share-re)
        maximum = max(0., target*(1+le)-overhead)*min(1., share+re)
        if width >= axis.max_width and cost < minimum:
            failures.append((side, skill_text('refinement/latency', 'full_range')))
        if width <= 1 and cost > maximum:
            failures.append((side, skill_text('refinement/latency', 'minimum_range')))
    if settings:
        from Generation.range_tuning.latency_response import granularity_failures
        failures.extend(f for f in granularity_failures(record, target, ratio, settings)
                        if f[0] not in {s for s, _ in failures})
    return failures


def range_failure(record, target, ratio, settings=None):
    failures = range_failures(record, target, ratio, settings)
    return failures[0] if failures else None


def replan_feedback(record, reason, side=None, *, failed_sides=None):
    family, tx = record['family'], record['item'].transaction
    previous = family['proposal'].model_copy(deep=True)
    for op, stmt in zip(previous.operations, tx.statements):
        op.sql = stmt.sql
    evidence, case = record['item'].execution_evidence, record['case']
    e = (evidence.get('measurement_samples') or [evidence])[-1]
    goals, _ = desired_side_times(e, case.target_latency_sec, case.requested_read_time_ratio)
    data = {'reason': reason, 'previous': previous.model_dump(),
        'structural_attempts': list(family.get('structural_attempts', [])),
        'actual_read_sec': e.get('read_execution_sec'), 'actual_write_sec': e.get('write_execution_sec'),
        'required_side_times_sec': goals, 'actual_statement_rows': e.get('statement_actual_rows'),
        'actual_update_inputs': e.get('statement_write_input_rows'),
        'measured_widths': record['widths'],
        'maximum_widths': {s: a.max_width for s, a in family['axes'].items()},
        'instruction': skill_text('refinement/latency', 'replan')}
    if failed_sides:
        data['rewrite_sides'] = list(failed_sides)
        data['side_capacity'] = {s: {
            'observed_sec': e.get(s+'_execution_sec'), 'goal_sec': goals[s],
            'needed_work_factor': goals[s]/max(e.get(s+'_execution_sec', 0), 1e-9),
            'measured_width': record['widths'][s], 'maximum_width': family['axes'][s].max_width,
        } for s in failed_sides}
        data['instruction'] += skill_text('refinement/latency', 'both_sides')
    data['capacity_history'] = (family.get('capacity_history', []) + [{
        'reason': reason, 'measured_widths': dict(record['widths']),
        'read_sec': e.get('read_execution_sec'), 'write_sec': e.get('write_execution_sec'),
        'required_side_times_sec': goals,
    }])[-4:]
    if side and (not failed_sides or len(failed_sides) == 1):
        kind = 'SELECT' if side == 'read' else 'UPDATE'
        data.update(rewrite_side_only=side, statement_count=len(tx.statements),
            required_side_execution_sec=goals[side], observed_side_execution_sec=e.get(side+'_execution_sec'),
            preserve_statements={str(i): {'kind': s.kind, 'sql': s.sql}
                                 for i, s in enumerate(tx.statements) if s.kind != kind})
        data['instruction'] += skill_text('refinement/latency', 'preserve_other_side').format(kind=kind)
    return data


def run_search(*, settings, count, workers, probes, final_probes, work, pool, schema,
               bootstrap, measure_child, accept, next_proposal, score, review,
               event, archive, errors, target, ratio):
    from Generation.workflow.latency_search import ProbeFailure, checks, joint_error, timeout_widths
    stop = settings._search_stop
    spent = {i: 0 for i in range(count)}
    alive = set(range(count))
    ready, pending, verified = {}, {}, []
    validations = set()
    replaced_slots = set()
    attempts = initial_count = refinements = side_replans = 0
    selected = None
    validation_active = False
    last_validation = None
    fallback_started = False
    capacity_rescues = 0
    revisions = {i: 0 for i in range(count)}
    bootstrap_rescues = 0
    deferred_confirmations = set()

    def semantic_eligible(record):
        return (not record['family'].get('semantic_below_target')
                and record['item'].score.semantic_strength_score >= settings.optimization_stop_semantic_score)

    def rank(record):
        item = record['item']
        return (not semantic_eligible(record),
                *joint_error(item, record['case'], settings), -item.score.semantic_strength_score)

    def worth_confirming(record):
        if (not work.available('optimization_trials')
                or record['family']['index'] not in ready
                or not probe_available(record['family']['index'], spent, alive, probes,
                    min(settings.reserved_probes_per_candidate, probes//max(1, count)))):
            return True
        from Generation.range_tuning.latency_response import confirmation_model
        factors, diagnosis = confirmation_model(record['family']['observations'])
        if not diagnosis['active']:
            return True
        e = record['item'].execution_evidence
        e = (e.get('measurement_samples') or [e])[-1]
        costs = {s: e[s+'_execution_sec']*factors[s] for s in factors}
        overhead = max(0., e['latency_sec']-e['read_execution_sec']-e['write_execution_sec'])
        total = sum(costs.values())
        risk = max(abs((total+overhead)/target-1)/max(settings.optimization_stop_latency_tolerance, 1e-9),
                   abs(costs['read']/max(total, 1e-9)-ratio)/max(settings.read_time_ratio_tolerance, 1e-9))
        if risk <= 1.15:
            return True
        signature = transaction_sql_signature(record['item'].transaction)
        if signature not in deferred_confirmations:
            deferred_confirmations.add(signature)
            event('confirmation_correction_first', family=record['family']['index'],
                  predicted_normalized_error=risk, diagnosis=diagnosis,
                  reason='consistent local bias predicts a miss; use an existing probe before confirmation')
        return False

    def validation(record, reviews, require_complete=False):
        sig = transaction_sql_signature(record['item'].transaction)
        cache = record['family'].setdefault('final_reviews', {})
        if sig not in cache:
            cache[sig] = reviews.submit(review, record['case'], record['item'].transaction, True).result()
        r = cache[sig]
        if r.semantic_evaluation.semantic_strength_score < settings.optimization_stop_semantic_score and not require_complete:
            return {**record, 'item': score(record['case'], record['item'].transaction,
                    record['item'].execution_evidence, r), 'semantic_deferred': True}
        args = (record['item'].transaction, record['case'], schema, record['item'].execution_evidence)
        evidence = (pool.confirm_candidate(*args, require_complete=True) if require_complete
                    else pool.confirm_candidate(*args))
        if evidence.get('status') in {
                'ERROR', 'TIMEOUT', 'INVALID_MEASUREMENT', 'MEASUREMENT_DISTURBED'}:
            record['family'].setdefault('invalid_sql_signatures', set()).add(sig)
        item = score(record['case'], record['item'].transaction, evidence, r)
        return {**record, 'item': item}

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='morpher-candidate') as executor, \
         ThreadPoolExecutor(max_workers=workers, thread_name_prefix='morpher-review') as reviews:
        def submit(phase, index, fn, *args, record=None):
            pending[executor.submit(fn, *args)] = (phase, index, record)

        def next_revision(index, parent_revision):
            revisions[index] = max(revisions[index], parent_revision)+1
            return revisions[index]

        def repair(record, side, reason, invalid=False, failed_sides=None):
            nonlocal side_replans
            family, i = record['family'], record['family']['index']
            whole_replacement = invalid or side is None or side_replans >= settings.focused_side_replans
            if whole_replacement:
                if i in replaced_slots:
                    event('structural_repair_unavailable', family=i, reason=reason)
                    return False
                if not work.take('repair_attempts', 'empty_work_repair'):
                    return False
                replaced_slots.add(i)
            else:
                side_replans += 1
            feedback = replan_feedback(record, reason, None if invalid else side, failed_sides=failed_sides)
            if (settings.focused_structural_operations and not invalid
                    and (not failed_sides or len(failed_sides) == 1)):
                from Generation.structural_replanning.latency import attach_request
                if attach_request(feedback, record, target, ratio, side):
                    event('structural_operation_selected', family=i,
                          request=feedback['structural_operation'])
            if 'business correctness' in reason:
                from Generation.structural_replanning.latency import repair_guidance
                feedback.update(repair_guidance(reason), error=reason)
            if side:
                feedback['capacity_failed_side'] = side
            event('repair_or_capacity_replan', family=i, feedback=feedback)
            alive.add(i)
            submit('bootstrap', i, bootstrap, i, reviews, feedback, next_revision(i, family['revision']))
            return True

        for i in range(count):
            submit('bootstrap', i, bootstrap, i, reviews)

        while pending or ready or archive:
            dispatch_parked = False
            if fallback_started and not pending:
                break
            if not validation_active and attempts < final_probes+1:
                candidates = [r for r in ready.values()
                    if transaction_sql_signature(r['item'].transaction) not in validations
                    and joint_error(r['item'], r['case'], settings)[0] <= (
                        .8 if work.available('optimization_trials') else 1.)
                    and semantic_eligible(r) and worth_confirming(r)]
                busy = {index for _, index, _ in pending.values()}
                newest = {}
                for record in archive:
                    newest[record['family']['index']] = record
                candidates.extend(r for i, r in newest.items()
                    if i not in ready and i not in busy
                    and transaction_sql_signature(r['item'].transaction) not in validations
                    and not r['family'].get('correctness_rejected')
                    and semantic_eligible(r)
                    and joint_error(r['item'], r['case'], settings)[0] <= 1.)
                if candidates:
                    record = min(candidates, key=rank)
                    i = record['family']['index']
                    ready.pop(i, None)
                    validation_active = True
                    attempts += 1
                    validations.add(transaction_sql_signature(record['item'].transaction))
                    event('early_validation_start', family=i, attempt=attempts,
                          source='ready_or_parked_archive')
                    submit('validation', i, validation, record, reviews,
                           attempts == final_probes+1, record=record)

            reserve = min(settings.reserved_probes_per_candidate, probes//max(1, count))
            def priority(pair):
                i, record = pair
                error = joint_error(record['item'], record['case'], settings)[0]
                prior = [r for r in archive if r['family'] is record['family'] and r is not record]
                gain = max(0., joint_error(prior[-1]['item'], prior[-1]['case'], settings)[0]-error) if prior else 0.
                seconds = max(record['item'].execution_evidence['latency_sec'], 1e-6)
                return (spent[i] >= reserve, -gain/seconds, rank(record), spent[i])
            for i, record in sorted(list(ready.items()), key=priority):
                if i not in alive:
                    ready.pop(i, None)
                    continue
                family, item = record['family'], record['item']
                if not item.execution_evidence.get('work_quality', {}).get('effective_work'):
                    ready.pop(i)
                    if not repair(record, None, 'executed SQL has no effective business match', invalid=True):
                        alive.discard(i)
                    continue
                failures = range_failures(record, target, ratio, settings)
                if failures:
                    failure = failures[0]
                    if repair(record, *failure, failed_sides=[s for s, _ in failures]):
                        ready.pop(i)
                        continue
                    ready.pop(i)
                    alive.discard(i)
                    event('capacity_branch_parked', family=i, side=failure[0], reason=failure[1])
                    continue
                if not probe_available(i, spent, alive, probes,
                        min(settings.reserved_probes_per_candidate, probes//max(1, count))) or not work.available('optimization_trials'):
                    continue
                if (settings.focused_structural_operations
                        and spent[i] >= reserve):
                    from Generation.structural_replanning.latency import plateau_side
                    side = plateau_side(record, target, ratio,
                                        settings.focused_structural_plateau_gain,
                                        latency_tolerance=settings.optimization_stop_latency_tolerance,
                                        read_ratio_tolerance=settings.read_time_ratio_tolerance)
                    if side:
                        ticket = work.reserve('optimization_trials', 1, 'structural_plateau_probe')
                        if ticket:
                            try:
                                if repair(record, side, 'measured numerical plateau; try an authorized structural operation'):
                                    work.consume(ticket)
                                    spent[i] += 1
                                    ready.pop(i)
                                    continue
                            finally:
                                work.release(ticket)
                proposal = record.pop('timeout_proposal', None) or next_proposal(family)
                if proposal and work.take('optimization_trials', 'fair_numeric_probe'):
                    spent[i] += 1
                    ready.pop(i)
                    event('probe_allocated', family=i, per_candidate_spent=dict(spent),
                          reason='reserved late-candidate opportunities; unchanged global quota')
                    submit('probe', i, measure_child, family, *proposal, record=record)
                else:
                    ready.pop(i)
                    if joint_error(item, record['case'], settings)[0] <= 1.:
                        alive.discard(i)
                        event('numeric_target_ready', family=i, reason='no further safe step; confirm measured target hit')
                        dispatch_parked = True
                        continue
                    if not repair(record, None, 'measured scalar proposals exhausted without reaching joint targets', invalid=True):
                        alive.discard(i)

            if dispatch_parked and not validation_active:
                continue
            if not pending:
                latest = {}
                for r in archive:
                    latest[transaction_sql_signature(r['item'].transaction)] = r
                candidates = [r for sig, r in latest.items() if sig not in validations
                              and not r['family'].get('correctness_rejected')
                              and math.isfinite(joint_error(r['item'], r['case'], settings)[0])]
                parent = last_validation
                alternatives = [r for r in candidates if parent is None or r['family'] is not parent['family']]
                challenger = min(alternatives, key=rank) if alternatives else None
                if (parent is not None and not parent['family'].get('correctness_rejected')
                        and refinements < final_probes and attempts < final_probes+1
                        and not range_failure(parent, target, ratio, settings)
                        and work.available('optimization_trials', protected=False)
                        and (challenger is None or rank(challenger) >= rank(parent)
                             or joint_error(challenger['item'], challenger['case'], settings)[0] > 1.)):
                    proposal = next_proposal(parent['family'])
                    last_validation = None
                    if proposal and work.take('optimization_trials', 'final_refinement', protected=False):
                        refinements += 1
                        i = parent['family']['index']
                        ready.pop(i, None)
                        event('final_refinement', family=i, decision=proposal[1])
                        submit('probe', i, measure_child, parent['family'], *proposal, record=parent)
                if pending:
                    continue
                promising = [r for r in candidates
                    if joint_error(r['item'], r['case'], settings)[0] <= 1.
                    and semantic_eligible(r)
                    and not range_failure(r, target, ratio, settings)
                    and (last_validation is None or r['family'] is not last_validation['family'])]
                exhausted = [r for r in latest.values()
                    if not r['family'].get('correctness_rejected')
                    and math.isfinite(joint_error(r['item'], r['case'], settings)[0])
                    and range_failure(r, target, ratio, settings)]
                can_fund_rescue = all(k not in work.limits or work.available(k) >= n
                    for k, n in (('llm_requests', 3), ('db_executions', 4)))
                if (not promising and not ready and capacity_rescues == 0 and exhausted
                        and attempts < final_probes+1
                        and not verified and can_fund_rescue
                        and work.available('optimization_trials') >= 3):
                    record = min(exhausted, key=rank)
                    failures = range_failures(record, target, ratio, settings)
                    ticket = work.reserve('optimization_trials', 2, 'capacity_rescue_exchange')
                    if ticket:
                        try:
                            work.consume(ticket)
                            work.consume(ticket)
                        finally:
                            work.release(ticket)
                        capacity_rescues += 1
                        i = record['family']['index']
                        feedback = replan_feedback(record, failures[0][1], failures[0][0],
                                                   failed_sides=[s for s, _ in failures])
                        feedback['capacity_failed_side'] = failures[0][0]
                        event('capacity_rescue_exchange', family=i, exchanged_probe_slots=2,
                              feedback=feedback)
                        alive.add(i)
                        submit('bootstrap', i, bootstrap, i, reviews, feedback,
                               next_revision(i, record['family']['revision']))
                        continue
                if promising and attempts < final_probes+1:
                    record = min(promising, key=rank)
                    i = record['family']['index']
                    ready.pop(i, None)
                    validation_active = True
                    attempts += 1
                    validations.add(transaction_sql_signature(record['item'].transaction))
                    event('archive_reselection', family=i, attempt=attempts)
                    submit('validation', i, validation, record, reviews,
                           attempts == final_probes+1, record=record)
                elif ready and refinements < final_probes and attempts < final_probes+1:
                    record = min(ready.values(), key=rank)
                    i, family = record['family']['index'], record['family']
                    proposal = (next_proposal(family) if not range_failure(record, target, ratio, settings)
                        and work.available('optimization_trials', protected=False) else None)
                    if proposal and work.take(
                            'optimization_trials', 'final_refinement', protected=False):
                        refinements += 1
                        ready.pop(i)
                        event('final_refinement', family=i, decision=proposal[1])
                        submit('probe', i, measure_child, family, *proposal, record=record)
                    else:
                        ready.pop(i)
                        alive.discard(i)
                        continue
                elif not fallback_started and attempts < final_probes+1 and latest:
                    fallback_candidates = [r for r in latest.values()
                        if not r['family'].get('correctness_rejected')
                        and math.isfinite(joint_error(r['item'], r['case'], settings)[0])]
                    if not fallback_candidates:
                        break
                    record = min(fallback_candidates, key=rank)
                    incumbent = min(verified, key=rank) if verified else None
                    if incumbent is not None and rank(incumbent) <= rank(record):
                        break
                    fallback_started = True
                    attempts += 1
                    i = record['family']['index']
                    ready.clear()
                    validation_active = True
                    validations.add(transaction_sql_signature(record['item'].transaction))
                    event('best_effort_validation', family=i, attempt=attempts)
                    submit('validation', i, validation, record, reviews, True, record=record)
                else:
                    break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                phase, i, parent = pending.pop(future)
                if phase == 'validation':
                    validation_active = False
                try:
                    record = future.result()
                    if record.pop('semantic_deferred', False):
                        record['family']['semantic_below_target'] = True
                        archive.append(record)
                        ready.pop(i, None)
                        alive.discard(i)
                        attempts -= 1
                        event('semantic_validation_deferred', family=i,
                              semantic_score=record['item'].score.semantic_strength_score,
                              reason='retain fallback; seek an eligible alternative before DB confirmation')
                        continue
                    accept(record)
                    if phase == 'bootstrap':
                        initial_count += int(record['family']['revision'] == 0)
                    elif phase == 'validation':
                        alive.add(i)
                        last_validation = record
                        record['family']['review'] = record['family']['review'].model_copy(update={
                            'semantic_evaluation': record['item'].semantic_evaluation,
                            'case_judgement': record['item'].case_judgement})
                        e = record['item'].execution_evidence
                        if e.get('confirmation_restart_required'):
                            record['item'].execution_evidence['warmup_repetitions'] = 0
                            validations.discard(transaction_sql_signature(record['item'].transaction))
                        elif e.get('validation_complete'):
                            sig = transaction_sql_signature(record['item'].transaction)
                            verified = [r for r in verified if transaction_sql_signature(r['item'].transaction) != sig]
                            verified.append(record)
                        flags = checks(record['item'], record['case'], settings)
                        event('final_validation', family=i, checks=flags,
                              latency_sec=e.get('latency_sec'), read_ratio=e.get('actual_read_time_ratio'),
                              reused_samples=e.get('evidence_reused_samples', 0),
                              confirmation_stop_reason=e.get('confirmation_stop_reason'),
                              new_execution_count=e.get('new_execution_count'))
                        if flags['all']:
                            selected = record
                            event('validated_early_stop', family=i, pending_jobs=len(pending))
                            stop.set()
                            for job in pending:
                                job.cancel()
                            ready.clear()
                            break
                        if fallback_started:
                            ready.clear()
                            alive.clear()
                            continue
                    ready[i] = record
                except Exception as exc:
                    errors.append({'stage': 'morpher_'+phase, 'family': i, 'error': str(exc)})
                    event('branch_failure', family=i, phase=phase, error=str(exc))
                    if phase == 'bootstrap' and bootstrap_rescues == 0 and not archive:
                        from Generation.workflow.recovery import recoverable
                        from Generation.structural_replanning.latency import repair_guidance
                        funded = all(k not in work.limits or work.available(k) >= n
                                     for k, n in (('llm_requests', 3), ('db_executions', 4)))
                        if recoverable(exc) and funded:
                            ticket = work.reserve('optimization_trials', 2, 'no_candidate_recovery_exchange')
                            if ticket:
                                try:
                                    work.consume(ticket)
                                    work.consume(ticket)
                                finally:
                                    work.release(ticket)
                                bootstrap_rescues += 1
                                feedback = {**repair_guidance(str(exc)), 'error': str(exc),
                                    'recovery_instruction': skill_text('refinement/latency', 'fresh_candidate')}
                                event('no_candidate_recovery_exchange', family=i, exchanged_probe_slots=2,
                                      reason='unused numeric budget funds one fresh repair; unchanged ceilings')
                                alive.add(i)
                                submit('bootstrap', i, bootstrap, i, reviews, feedback,
                                       next_revision(i, revisions[i]))
                                continue
                    if phase == 'validation' and parent and 'business correctness' in str(exc):
                        attempts = max(0, attempts-1)
                        parent['family']['correctness_rejected'] = True
                        verified = [r for r in verified if r['family'] is not parent['family']]
                        last_validation = None
                        fallback_started = False
                        if repair(parent, None, str(exc), invalid=True):
                            continue
                    if phase == 'probe' and isinstance(exc, ProbeFailure) and parent:
                        family = parent['family']
                        family['failures'] += 1
                        widths = timeout_widths(family['base'], exc.evidence, exc.widths, parent['widths'])
                        signature = tuple(sorted(widths.items()))
                        if exc.evidence.get('status') == 'TIMEOUT' and family['failures'] <= 2 and signature not in family['visited']:
                            family['visited'].add(signature)
                            ready[i] = {**parent, 'timeout_proposal': (widths, {'method': 'censored_timeout_bracket'})}
                            continue
                    alive.discard(i)
            if selected:
                break
    if selected is None and verified:
        selected = min(verified, key=lambda r: (not checks(r['item'], r['case'], settings)['all'], *rank(r)))
    if (selected is None or not checks(selected['item'], selected['case'], settings)['all']):
        from Generation.workflow.recovery import best_available
        selected = best_available(archive, settings)
        if selected:
            event('best_available_selection', family=selected['family']['index'],
                  checks=checks(selected['item'], selected['case'], settings),
                  reason='newest evidence per SQL; confirmed before unconfirmed; invalid lineages excluded')
    return selected, initial_count
