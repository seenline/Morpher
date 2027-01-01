"""Sequential confirmation; a probe may supply ONE sample, never a fresh check."""
import math
import time
from copy import deepcopy

from Generation.workflow.latency_budget import runtime
from Generation.tools.evidence import (
    aggregate_samples,
    environments_compatible,
    measurement_stability,
    physical_plan_signature,
    transaction_sql_signature,
)


def measurement_disturbed(evidence, target):
    """Keep wall time honest but don't learn SQL amplitude from a host stall."""
    samples = evidence.get('measurement_samples') or [evidence]
    for s in samples:
        wall = s.get('latency_sec')
        read, write = s.get('read_execution_sec'), s.get('write_execution_sec')
        if all(isinstance(v, (int, float)) for v in (wall, read, write)):
            if wall > max(60., 5*target, 10*(read+write)):
                return True
    return False


def can_reuse(prior, tx, worker, environment, settings, *, load_mode=None):
    prior = prior or {}
    samples = prior.get('measurement_samples') or []
    stamp = prior.get('measured_at_monotonic')
    age = time.perf_counter()-stamp if isinstance(stamp, (int, float)) else float('inf')
    run = runtime(settings)
    return bool(run and worker is not None and prior.get('measurement_run_id') == run.run_id
        and prior.get('measured_sql_signature') == transaction_sql_signature(tx)
        and prior.get('database_worker_id') == worker
        and (load_mode is None or prior.get('measurement_load_mode') == load_mode)
        and prior.get('status') == 'SUCCESS' and prior.get('rollback') is True
        and len(samples) == 1 and samples[0].get('status') == 'SUCCESS'
        and samples[0].get('rollback') is True
        and samples[0].get('database_worker_id', worker) == worker
        and all(isinstance(samples[0].get(k), (int, float)) and math.isfinite(samples[0][k])
                for k in ('latency_sec', 'actual_read_time_ratio'))
        and samples[0].get('evidence_warm') is not False
        and not prior.get('confirmation_restart_required')
        and not prior.get('warmup_promoted_to_probe')
        and (prior.get('warmup_repetitions', 0) > 0 or prior.get('skipped_redundant_probe_warmup'))
        and 0 <= age <= settings.evidence_max_age_sec
        and environments_compatible(prior.get('database_environment', {}).get('before'),
                                    prior.get('database_environment', {}).get('after'))
        and environments_compatible(prior.get('database_environment', {}).get('after'), environment))


def near_boundary(samples, case, settings):
    return any(abs(s['latency_sec']/case.target_latency_sec-1) > .8*settings.optimization_stop_latency_tolerance
        or abs(s['actual_read_time_ratio']-case.requested_read_time_ratio) > .8*settings.read_time_ratio_tolerance for s in samples)


def _target_met(sample, case, settings):
    values = (sample.get('latency_sec'), sample.get('actual_read_time_ratio'))
    return (sample.get('status') == 'SUCCESS'
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
        and values[0] > 0 and 0 <= values[1] <= 1
        and abs(values[0] / case.target_latency_sec - 1) <= settings.optimization_stop_latency_tolerance
        and abs(values[1] - case.requested_read_time_ratio) <= settings.read_time_ratio_tolerance)


def _attempted(sample):
    return sample.get('latency_sec') is not None or sample.get('status') not in {
        'REJECTED', 'NOT_MEASURED', 'WORK_BUDGET_EXHAUSTED', 'BUDGET_EXHAUSTED', 'SUPERSEDED'}


def _counts(evidence, samples, warmups):
    """Count actual attempts, including failed executions but not budget denials."""
    warm_count = len(evidence.get('warmup_latencies_sec') or [])
    if not warm_count and evidence.get('status') == 'SUCCESS':
        warm_count = warmups
    attempted = sum(_attempted(s) for s in samples)
    return (evidence.get('new_warmup_repetitions', warm_count),
            evidence.get('new_execution_count', warm_count + attempted))


def confirm(executor, tx, case, schema, prior, worker, before, *, require_complete=False):
    """Take fresh warm samples sequentially, retaining every observed miss.

    Default: stop as soon as a warm miss rules out an all-samples target pass.
    ``require_complete=True`` requests at least two comparable warm samples for
    best-effort selection, even on a miss. Neither mode continues after failure,
    disturbance or changed database identity/settings. Only an all-passing but marginal
    or noisy first pair can request ONE extra sample (within the configured cap).

    ``validation_complete`` means a safe pair was acquired, not that it met the
    targets. ``confirmation_stop_reason`` and ``evidence_new_samples`` explain
    early termination; the latter counts new warm attempts, including failures.
    ``new_execution_count`` also includes actually attempted warmups. The caller
    owns any execution-budget reservation; the executor charges actual work.
    """
    cfg = executor.settings
    prior = prior or {}
    if before is None:
        before = executor.measurement_environment()
    reused = can_reuse(prior, tx, worker, before, cfg,
                       load_mode=getattr(executor, '_measurement_load_mode', None)) and not measurement_disturbed(prior, case.target_latency_sec)
    samples = [deepcopy(prior['measurement_samples'][0])] if reused else []
    for sample in samples:
        sample.setdefault('evidence_warm', True)
        sample.setdefault('database_worker_id', worker)
    new_count = executions = warm_count = requests = 0
    warmup_latencies = []
    extra = restart = False
    environment_changed = plan_changed = False
    failure = None
    rejection = None
    after = before
    stop_reason = 'measurement_failed'
    while True:
        warmups = int(not reused and requests == 0)
        kwargs = {'repetitions': 1, 'warmups': warmups}
        if warmups:
            kwargs['adaptive'] = True
        evidence = executor.measure_repeated(tx, case, schema, **kwargs)
        requests += 1
        acquired = deepcopy(evidence.get('measurement_samples') or [])
        if not acquired and not evidence.get('warmup_failed') and evidence.get('status') != 'SUCCESS':
            if evidence.get('latency_sec') is not None or evidence.get('status') in {'ERROR', 'TIMEOUT'}:
                acquired = [deepcopy(evidence)]
        nw, ne = _counts(evidence, acquired, warmups)
        warm_count += nw
        executions += ne
        warmup_latencies.extend(evidence.get('warmup_latencies_sec') or [])
        for sample in acquired:
            sample.setdefault('database_worker_id', worker)
            sample.setdefault('evidence_warm', not evidence.get('warmup_promoted_to_probe', False))
        samples.extend(acquired)
        new_count += sum(_attempted(s) for s in acquired)
        after = executor.measurement_environment()
        failed = next((s for s in acquired if s.get('status') != 'SUCCESS'), None)
        if evidence.get('status') != 'SUCCESS' or failed:
            source = failed or evidence
            failure = {k: source[k] for k in ('status', 'error', 'rollback', 'warmup_failed') if k in source}
            stop_reason = 'measurement_failed'
            break
        if (len(acquired) != 1 or evidence.get('warmup_promoted_to_probe')
                or evidence.get('evidence_reused_samples', 0)
                or any(s.get('evidence_warm') is not True or s.get('database_worker_id') != worker
                       or s.get('rollback') is not True
                       or not isinstance(s.get('latency_sec'), (int, float))
                       or not math.isfinite(s['latency_sec']) or s['latency_sec'] <= 0
                       or not isinstance(s.get('actual_read_time_ratio'), (int, float))
                       or not math.isfinite(s['actual_read_time_ratio'])
                       or not 0 <= s['actual_read_time_ratio'] <= 1 for s in acquired)):
            failure = {'status': 'INVALID_MEASUREMENT', 'rollback': True,
                       'error': 'confirmation requires one fresh successful warm sample per request'}
            stop_reason = 'invalid_measurement'
            break
        if measurement_disturbed({'measurement_samples': samples}, case.target_latency_sec):
            failure = {'status': 'MEASUREMENT_DISTURBED', 'rollback': True,
                'error': 'client wall time overwhelmingly exceeds measured database work; not SQL response evidence'}
            stop_reason = 'measurement_disturbed'
            break
        comparable_environment = environments_compatible(before, after)
        same_session = bool(before and after and before.get('available') and after.get('available')
            and before.get('instance') and before.get('instance') == after.get('instance')
            and before.get('settings') == after.get('settings'))
        same_plan = (all(s.get('plans') for s in samples)
                    and len({physical_plan_signature(s['plans'], False) for s in samples}) == 1)
        environment_changed |= not comparable_environment
        plan_changed |= not same_plan
        if not same_session or (reused and not comparable_environment):
            restart = True
            stop_reason = 'environment_changed'
        elif reused and not same_plan:
            restart = True
            stop_reason = 'plan_changed'
        if restart:
            if reused:
                rejection = deepcopy(prior)
                samples = samples[1:]
                reused = False
            break
        all_hit = all(_target_met(s, case, cfg) for s in samples)
        if not all_hit and (not require_complete or len(samples) >= 2):
            stop_reason = 'target_miss'
            break
        if len(samples) < 2:
            continue
        if not extra and all_hit and len(samples) < cfg.validation_max_samples and (
                not measurement_stability(samples).get('calibration_reliable') or near_boundary(samples, case, cfg)):
            extra = True
            continue
        stop_reason = 'boundary_or_noise_sample_complete' if extra else 'target_confirmed'
        break


    numeric = all(isinstance(s.get('latency_sec'), (int, float)) and math.isfinite(s['latency_sec'])
                  for s in samples if s.get('status') == 'SUCCESS')
    result = aggregate_samples(samples, 2, failure=failure) if numeric else dict(failure or {})
    result.update(measurement_samples=deepcopy(samples),
        validation_complete=len(samples) >= 2 and failure is None and not restart,
        requested_repetitions=2, repetitions=len(samples), effective_repetitions=len(samples),
        successful_repetitions=sum(s.get('status') == 'SUCCESS' for s in samples),
        evidence_reused_samples=int(reused), evidence_new_samples=new_count,
        new_execution_count=executions, new_warmup_repetitions=warm_count,
        warmup_repetitions=prior.get('warmup_repetitions', 0) if reused else warm_count,
        warmup_latencies_sec=warmup_latencies,
        validation_sample_workers=[s.get('database_worker_id') for s in samples],
        reused_measurement_request_sequence=prior.get('measurement_request_sequence') if reused else None,
        database_environment={'before': before, 'after': after},
        confirmation_extra_for_boundary_or_noise=extra, confirmation_stop_reason=stop_reason,
        confirmation_environment_changed=environment_changed,
        confirmation_plan_changed=plan_changed,
        confirmation_require_complete=require_complete, confirmation_sample_requests=requests,
        confirmation_fail_fast=stop_reason == 'target_miss' and len(samples) < 2,
        confirmation_all_samples_target_met=bool(samples) and all(_target_met(s, case, cfg) for s in samples))
    if restart:
        result['confirmation_restart_required'] = True
    if rejection is not None:
        result.update(evidence_reuse_rejection='plan or environment changed',
            rejected_prior_sequence=prior.get('measurement_request_sequence'), rejected_prior_evidence=rejection)
    return result
