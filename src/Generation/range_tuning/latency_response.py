"""Fit latency responses and propose read and write ranges from comparable probes."""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping

from Generation.tools.evidence import environments_compatible, physical_regime_signature

_CLOSE = .025
_DRIFT = .10
_LOCAL_TRUST_FACTOR = 2.
_COARSE_TRUST_FACTOR = 16.
_CONTINUED_TRUST_FACTOR = 4.
_TIMINGS = ('latency_sec', 'read_execution_sec', 'write_execution_sec')
_METADATA = ('database_worker_id', 'measurement_run_id', 'database_endpoint',
             'database_instance_id', 'measurement_load_mode',
             'measurement_protocol_signature', 'database_environment')


def _samples(observation):
    evidence = observation['evidence']
    raw = evidence.get('measurement_samples') or [evidence]
    result = []
    for sample in raw:
        point = {key: evidence[key] for key in _METADATA if key in evidence}
        point.update(sample)
        point['_warm'] = (
            not evidence.get('warmup_promoted_to_probe')
            and not sample.get('warmup_promoted_to_probe')
            and not evidence.get('confirmation_restart_required')
            and evidence.get('evidence_environment_acceptable') is not False
            and (sample.get('evidence_warm') is True or
                 (sample.get('evidence_warm') is not False and
                  (evidence.get('warmup_repetitions', 0) > 0 or
                   evidence.get('skipped_redundant_probe_warmup') is True))))
        point['_complete'] = (
            evidence.get('status', 'SUCCESS') == 'SUCCESS'
            and sample.get('status', 'SUCCESS') == 'SUCCESS'
            and all(isinstance(point.get(k), (int, float))
                    and math.isfinite(point[k]) and point[k] >= 0 for k in _TIMINGS)
            and point.get('latency_sec', 0) > 0
            and point.get('read_execution_sec', 0) + point.get('write_execution_sec', 0) > 0)
        result.append(point)
    return result


def _referenced_tables(point, side):
    """Plan relations include joined sources as well as an UPDATE target."""
    kind = 'SELECT' if side == 'read' else 'UPDATE'
    names = set()
    def visit(node):
        if isinstance(node, dict):
            if node.get('Relation Name'):
                names.add(node['Relation Name'])
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)
    for k, plan in zip(point.get('statement_kinds') or [], point.get('plans') or []):
        if k == kind:
            visit(plan)
    return names


def _environment_pair(point, current, side):
    a, b = (p.get('database_environment') or {} for p in (point, current))
    envs = [a.get('before'), a.get('after'), b.get('before'), b.get('after')]
    if side:
        names = _referenced_tables(point, side) | _referenced_tables(current, side)
        if names and all(e and names <= {t.get('table') for t in e.get('tables', [])} for e in envs):
            envs = [{**e, 'tables': [t for t in e.get('tables', []) if t.get('table') in names]}
                    for e in envs]
    return envs


def _compatibility_reason(point, current, side=None):
    if not all(p['_complete'] and p['_warm'] for p in (point, current)):
        return 'cold_or_incomplete'
    for key in ('database_worker_id', 'measurement_run_id'):
        if point.get(key) is None or point.get(key) != current.get(key):
            return key+'_mismatch_or_missing'
    for key in ('database_endpoint', 'database_instance_id', 'measurement_load_mode',
                'measurement_protocol_signature'):
        if point.get(key) != current.get(key):
            return key+'_mismatch'
    before, after, now_before, now_after = _environment_pair(point, current, side)
    if not environments_compatible(before, after):
        return 'past_side_environment_changed_or_unknown'
    if not environments_compatible(now_before, now_after):
        return 'current_side_environment_changed_or_unknown'
    if not environments_compatible(after, now_before):
        return 'between_side_environments_changed_or_unknown'
    return None


def _compatible(point, current, side=None):
    return _compatibility_reason(point, current, side) is None


def _regime(point, side):
    kinds, plans = point.get('statement_kinds') or [], point.get('plans') or []
    if not kinds or len(kinds) != len(plans):
        return None
    kind = 'SELECT' if side == 'read' else 'UPDATE'
    selected = [p for k, p in zip(kinds, plans) if k == kind]
    if not selected or any(not isinstance(p, dict) or
                           not isinstance(p.get('Plan', p), dict) or
                           not p.get('Plan', p).get('Node Type') for p in selected):
        return None
    return physical_regime_signature(selected)


def _drift(before, after, goal):
    delta = abs(after - before)
    return (delta > _DRIFT * max(before, after, 1e-9)
            or ((before-goal) * (after-goal) < 0
                and delta > _CLOSE * max(goal, 1e-9)))


def _history(records, current, side, goal):
    latest_by_width, reset = {}, False
    for widths, samples in records:
        for sample in samples:
            if not _compatible(sample, current, side):
                continue
            width, value = widths[side], sample[side + '_execution_sec']
            previous = latest_by_width.get(width)
            if previous and _drift(previous['value'], value, goal):
                latest_by_width.clear()
                reset = True
            latest_by_width[width] = {'width': width, 'value': value,
                                      'regime': _regime(sample, side)}
    return list(latest_by_width.values()), reset


def _continued_response(records, current, side, regime):
    """A later coarse step needs two successive, comparable warm executions.

    A cold initial point is neither an endpoint nor a permanent veto. Require
    a material width change and a positive, roughly proportional response;
    tiny/flat secants do not justify extrapolating beyond the local trust box.
    """
    if len(records) < 2 or len(records[-1][1]) != 1 or regime is None:
        return None
    previous = records[-2][1][-1]
    if not _compatible(previous, current, side) or _regime(previous, side) != regime:
        return None
    old_width, width = records[-2][0][side], records[-1][0][side]
    before, value = previous[side+'_execution_sec'], current[side+'_execution_sec']
    if min(old_width, width, before, value) <= 0 or old_width == width:
        return None
    width_factor = max(width/old_width, old_width/width)
    elasticity = math.log(value/before)/math.log(width/old_width)
    if width_factor < 1.25 or not .5 <= elasticity <= 2.:
        return None
    return {'from_width': old_width, 'to_width': width, 'width_factor': width_factor,
            'elasticity': elasticity, 'database_worker_id': current['database_worker_id'],
            'measurement_run_id': current['measurement_run_id']}


def _side_proposal(records, current, side, axis, goal):
    width = int(records[-1][0][side])
    maximum = int(axis.max_width)
    value = current[side + '_execution_sec']
    close = abs(value-goal) <= _CLOSE * max(goal, 1e-9)
    direction = 0 if close else (1 if goal > value else -1)
    ratio = goal/max(value, 1e-9)
    regime = _regime(current, side)
    coarse = (len(records) == 1 and len(records[0][1]) == 1
              and _compatible(current, current, side) and regime is not None
              and (ratio > 4 or ratio < .25))
    points, reset = _history(records, current, side, goal)
    same = [p for p in points if regime is not None and p['regime'] == regime]
    anchored = any(p['width'] == width and p['value'] == value for p in same)
    neighbors = [p for p in same if p['width'] != width] if anchored else []
    ordered = sorted(points, key=lambda p: p['width'])
    nonmonotonic = any(a['value'] > b['value'] and
                       _drift(a['value'], b['value'], goal)
                       for a, b in zip(ordered, ordered[1:]))
    new_regime = bool(points and any(p['regime'] != regime for p in points))
    continued = (_continued_response(records, current, side, regime)
                 if (ratio > 2 or ratio < .5) and anchored and neighbors
                 and not nonmonotonic and not new_regime else None)
    trust = (_COARSE_TRUST_FACTOR if coarse else
             _CONTINUED_TRUST_FACTOR if continued else _LOCAL_TRUST_FACTOR)
    lower = max(1, math.ceil(width / trust))
    upper = min(maximum, math.floor(width * trust))
    if direction > 0:
        lower = max(lower, width+1)
    elif direction < 0:
        upper = min(upper, width-1)
    method = ('drift_reset_probe' if reset else
              'new_regime_conservative_probe' if new_regime and not neighbors else
              'nonmonotonic_conservative_probe' if nonmonotonic else
              'coarse_proportional_probe' if coarse else 'bounded_proportional_probe')
    proposal = width * min(trust, max(1/trust, ratio))
    slope, bracket = None, None
    pairs = [p for p in neighbors if (p['width']-width)*(p['value']-value) > 0]
    crossing = [p for p in pairs if (p['value']-goal)*(value-goal) <= 0]
    if pairs and not nonmonotonic:
        other = min(crossing or pairs, key=lambda p: abs(p['width']-width))
        slope = (other['value']-value)/(other['width']-width)
        proposal = width + (goal-value)/slope
        method = 'same_instance_bracket_interpolation' if crossing else 'same_instance_local_response_probe'
        if crossing:
            bracket = sorted((width, other['width']))
    envelopes = []
    anchor = {'width': width, 'value': value, 'regime': regime}
    for i, a in enumerate(ordered):
        for b in ordered[i+1:]:
            if not a['value'] < goal < b['value']:
                continue
            left, right = a, b
            if anchored and a['width'] < width < b['width']:
                if direction > 0:
                    left = anchor
                elif direction < 0:
                    right = anchor
            if max(lower, left['width']+1) <= min(upper, right['width']-1):
                envelopes.append((left, right))
    if envelopes and (nonmonotonic or new_regime or not pairs):
        a, b = min(envelopes, key=lambda pair: (pair[1]['width']-pair[0]['width'],
                  abs(pair[0]['width']-width)+abs(pair[1]['width']-width)))
        bracket = [a['width'], b['width']]
        proposal = sum(bracket)/2
        slope, method = None, 'same_instance_plan_envelope_bisection'
    if bracket:
        lower, upper = max(lower, bracket[0]+1), min(upper, bracket[1]-1)
    if close:
        new_width, method, slope = width, 'side_already_close', None
        lower = upper = width
    elif lower > upper:
        new_width, method, slope = width, 'no_safe_integer_step', None
    else:
        new_width = max(lower, min(upper, round(proposal)))
    rejections = {}
    for _, samples in records:
        for point in samples:
            reason = _compatibility_reason(point, current, side)
            if reason:
                rejections[reason] = rejections.get(reason, 0)+1
    return int(new_width), {'method': method, 'from_width': width, 'to_width': int(new_width),
        'observed_sec': value, 'goal_sec': goal, 'direction': direction,
        'comparable_points': len(same), 'distinct_width_points': len(points),
        'drift_reset': reset, 'nonmonotonic': nonmonotonic,
        'trust_factor': trust, 'trust_reason': ('first_warm_large_deficit' if coarse else
            'successive_warm_same_instance_response' if continued else 'local_or_uncertain_response'),
        'coarse_response_evidence': continued,
        'response_rejections': rejections,
        'side_referenced_tables': sorted(_referenced_tables(current, side)),
        'slope_sec_per_width': slope, 'bracket': bracket, 'safe_width_interval': [lower, upper],
        'domain_limit': new_width in (1, maximum)}


def _joint_goals(records, current, axes, target, ratio, overhead, goals, decisions,
                 latency_tolerance, read_ratio_tolerance):
    """Intersect the unchanged acceptance bands with one immovable side.

    The fixed cost is the latest measurement, not a fitted capacity bound. The
    midpoint is an interior search goal only; SQL and every confirmation sample
    still have to meet the original tolerances. No response transfers across DBs.
    """
    widths = records[-1][0]
    trace = {'method': 'target_centers', 'center_goals_sec': dict(goals),
             'latency_tolerance': latency_tolerance, 'read_ratio_tolerance': read_ratio_tolerance}
    for side in sorted(axes):
        if decisions[side]['method'] != 'no_safe_integer_step':
            continue
        fixed = current[side+'_execution_sec']
        if fixed <= 0:
            continue
        partner = 'write' if side == 'read' else 'read'
        share = ratio if side == 'read' else 1-ratio
        share_low, share_high = max(0., share-read_ratio_tolerance), min(1., share+read_ratio_tolerance)
        if share_high <= 0:
            continue
        lower = max(0., target*(1-latency_tolerance)-overhead-fixed,
                    fixed*(1-share_high)/share_high)
        upper = target*(1+latency_tolerance)-overhead-fixed
        if share_low > 0:
            upper = min(upper, fixed*(1-share_low)/share_low)
        value = current[partner+'_execution_sec']
        if widths[partner] == axes[partner].max_width:
            upper = min(upper, value)
        if widths[partner] == 1:
            lower = max(lower, value)
        if upper-lower <= 1e-12*max(target, abs(lower), abs(upper)):
            continue
        candidate = {side: fixed, partner: (lower+upper)/2}
        _, decision = _side_proposal(records, current, partner, axes[partner], candidate[partner])
        if decision['method'] == 'no_safe_integer_step':
            continue
        trace.update(method='interior_joint_tolerance', fixed_side=side,
                     partner_feasible_sec=[lower, upper],
                     proposed_latency_sec=sum(candidate.values())+overhead,
                     proposed_read_ratio=candidate['read']/sum(candidate.values()))
        return candidate, trace
    return goals, trace


def _signature(widths):
    return tuple(sorted(widths.items()))


def _unvisited(result, current, trace, visited):
    seen = {_signature(v) if isinstance(v, Mapping) else tuple(sorted(v)) for v in visited}
    if _signature(result) not in seen:
        return result
    sides = sorted(trace['axes'], key=lambda s: (
        -abs(trace['axes'][s]['observed_sec']-trace['axes'][s]['goal_sec']) /
        max(trace['axes'][s]['goal_sec'], 1e-9), s))
    for base in (current, result):
        for side in sides:
            info = trace['axes'][side]
            direction = info['direction']
            lo, hi = info['safe_width_interval']
            if direction == 0 or lo > hi:
                continue
            candidate = dict(base)
            value = lo if direction > 0 else hi
            while lo <= value <= hi:
                candidate[side] = value
                if _signature(candidate) not in seen:
                    trace['visited_alternative'] = {'side': side, 'method': 'nearest_unvisited_one_axis'}
                    return candidate
                value += direction
    trace['proposal_status'] = 'exhausted'
    trace['reason'] = 'no_safe_unvisited_width_pair'
    return dict(current)


def fit_widths(observations, axes, target, ratio, *, visited=None,
                   latency_tolerance=.10, read_ratio_tolerance=.05):
    """Return ``(widths, decision)``; optional visited uses the caller's signatures.

    Observation order and measurement_samples order must be acquisition order.
    Missing provenance allows bounded probes, but never learned slopes. An
    unchanged pair denotes a close side pair or exhausted safe integer choices;
    the caller remains responsible for measurements, budgets and final checks.
    Optional tolerances describe the acceptance bands for goal selection only;
    defaults match Settings. This function never changes acceptance settings.
    """
    if not observations or not math.isfinite(target) or target <= 0 or not 0 <= ratio <= 1:
        raise ValueError('need observations, a positive finite target and ratio in [0, 1]')
    if set(axes) != {'read', 'write'}:
        raise ValueError('need read and write axes')
    if any(not math.isfinite(t) or not 0 <= t <= 1
           for t in (latency_tolerance, read_ratio_tolerance)):
        raise ValueError('tolerances must be finite fractions in [0, 1]')
    records = [(o['widths'], _samples(o)) for o in observations]
    current = records[-1][1][-1]
    if not current['_complete']:
        raise ValueError('latest feedback must be a complete successful paired measurement')
    widths = dict(records[-1][0])
    for side, axis in axes.items():
        width = widths[side]
        if not math.isfinite(width) or int(width) != width or not 1 <= width <= axis.max_width:
            raise ValueError('current widths must be whole range units inside the measured domain')
        widths[side] = int(width)
    overhead = max(0., current['latency_sec']-current['read_execution_sec']-current['write_execution_sec'])
    useful = max(target*.01, target-overhead)
    goals = {'read': useful*ratio, 'write': useful*(1-ratio)}
    trace = {'overhead_sec': overhead, 'goals_sec': goals, 'axes': {},
             'feedback_source': 'last_measurement_sample' if observations[-1]['evidence'].get('measurement_samples')
                                else 'observation',
             'feedback_sample_index': len(records[-1][1])-1,
             'proposal_status': 'proposed', 'predictions_are_evidence': False}
    result = {}
    for side, axis in axes.items():
        result[side], trace['axes'][side] = _side_proposal(records, current, side, axis, goals[side])
    joint_goals, selection = _joint_goals(records, current, axes, target, ratio, overhead,
        goals, trace['axes'], latency_tolerance, read_ratio_tolerance)
    trace['goal_selection'] = selection
    if joint_goals != goals:
        trace['goals_sec'] = joint_goals
        for side, axis in axes.items():
            result[side], trace['axes'][side] = _side_proposal(records, current, side, axis, joint_goals[side])
    if visited is not None:
        result = _unvisited(result, widths, trace, visited)
    if result == widths and trace['proposal_status'] != 'exhausted':
        trace.update(proposal_status='unchanged', reason='close_or_no_safe_integer_step')
    for side in axes:
        trace['axes'][side]['to_width'] = result[side]
        trace['axes'][side]['applied_factor'] = result[side] / widths[side]
        trace['axes'][side]['domain_limit'] = result[side] in (1, axes[side].max_width)
    return result, trace


def _same_session(a, b, side):
    """Weaker than slope comparability: diagnostic bias only, never evidence reuse."""
    if not all(p['_complete'] and p['_warm'] for p in (a, b)):
        return False
    for key in ('measurement_run_id', 'database_worker_id'):
        if a.get(key) is None or a.get(key) != b.get(key):
            return False
    for key in ('database_endpoint', 'measurement_load_mode', 'measurement_protocol_signature'):
        if a.get(key) != b.get(key):
            return False
    envs = [(p.get('database_environment') or {}).get(k) for p in (a, b) for k in ('before', 'after')]
    if not all(e and e.get('available') and e.get('instance') for e in envs):
        return False
    if any(e['instance'] != envs[0]['instance'] or e.get('settings') != envs[0].get('settings') for e in envs):
        return False
    regime = _regime(a, side)
    return regime is not None and regime == _regime(b, side)


def confirmation_model(observations):
    """Two same-SQL probe/confirmation pairs may guide *local* proposals.

    Table statistics can drift across rolled-back writes, so this is explicitly
    NOT a learned response slope. Require stable identity/plan/session, matching
    exact SQL within each pair, two distinct pairs and consistent side bias.
    Fresh confirmation is still mandatory and uses the unchanged strict checks.
    """
    neutral = {'read': 1., 'write': 1.}
    if not observations or observations[-1]['evidence'].get('confirmation_stop_reason'):
        return neutral, {'active': False, 'reason': 'latest_is_confirmation_or_no_data'}
    current = _samples(observations[-1])[-1]
    current_widths = observations[-1]['widths']
    pairs = {'read': [], 'write': []}
    previous = {}
    seen = set()
    for row in observations:
        evidence = row['evidence']
        signature = evidence.get('measured_sql_signature')
        if not signature:
            continue
        if not evidence.get('confirmation_stop_reason'):
            previous[signature] = row
            continue
        probe = previous.pop(signature, None)
        if (probe is None or signature in seen or probe['widths'] != row['widths']
                or evidence.get('confirmation_restart_required')):
            continue
        seen.add(signature)
        before, after = _samples(probe)[-1], _samples(row)[-1]
        for side in pairs:
            if (not .5 <= row['widths'][side]/current_widths[side] <= 2
                    or not _same_session(before, after, side)
                    or not _same_session(after, current, side)):
                continue
            value = before.get(side+'_execution_sec', 0)
            if value > 0:
                factor = after[side+'_execution_sec']/value
                if .5 <= factor <= 2:
                    pairs[side].append(factor)
    factors, diagnostics = dict(neutral), {}
    for side, values in pairs.items():
        values = values[-3:]
        if len(values) < 2:
            continue
        center = statistics.median(values)
        consistent = all(v < .95 for v in values) or all(v > 1.05 for v in values)
        if consistent and abs(center-1) >= .10 and max(values)/min(values) <= 1.20:
            factors[side] = center
            diagnostics[side] = {'same_sql_pairs': len(values), 'factors': values, 'factor': center}
    return factors, {'active': bool(diagnostics), 'sides': diagnostics,
        'method': 'consistent_same_sql_confirmation_bias', 'prediction_is_evidence': False}


def granularity_failures(record, target, ratio, settings):
    """Adjacent comparable grains that straddle the entire feasible side band.

    Send ONLY the obstructed side for a finer-grain redesign. Do not infer an
    unreachable target from a guessed slope, stale samples or one noisy probe.
    """
    rows = record['family'].get('observations') or []
    if len(rows) < 2 or rows[-1]['widths'] != record['widths']:
        return []
    current = _samples(rows[-1])[-1]
    overhead = max(0., current['latency_sec']-current['read_execution_sec']-current['write_execution_sec'])
    le, re = settings.optimization_stop_latency_tolerance, settings.read_time_ratio_tolerance
    failures = []
    for side in ('read', 'write'):
        share = ratio if side == 'read' else 1-ratio
        low = max(0., target*(1-le)-overhead)*max(0., share-re)
        high = max(0., target*(1+le)-overhead)*min(1., share+re)
        width, cost = rows[-1]['widths'][side], current[side+'_execution_sec']
        seen_widths = {width}
        for earlier in reversed(rows[:-1]):
            point = _samples(earlier)[-1]
            other_width, other_cost = earlier['widths'][side], point[side+'_execution_sec']
            if other_width in seen_widths:
                continue
            seen_widths.add(other_width)
            if (abs(width-other_width) != 1 or _compatibility_reason(point, current, side)
                    or _regime(point, side) is None or _regime(point, side) != _regime(current, side)):
                continue
            ordered = sorted(((width, cost), (other_width, other_cost)))
            if ordered[0][1] < low and ordered[1][1] > high:
                failures.append((side, 'adjacent measured integer grains straddle the entire feasible side-time band; '
                    'use a finer indexed entity grain with leading keys fixed; preserve the tuned partner'))
                break
    return failures


def suggest_widths(observations, axes, target, ratio, *, visited=None,
                   latency_tolerance=.10, read_ratio_tolerance=.05):
    result, trace = fit_widths(observations, axes, target, ratio, visited=visited,
        latency_tolerance=latency_tolerance, read_ratio_tolerance=read_ratio_tolerance)
    current = observations[-1]['widths']
    e = observations[-1]['evidence']
    e = (e.get('measurement_samples') or [e])[-1]
    values = {s: e[s+'_execution_sec'] for s in axes}
    factors, bias = confirmation_model(observations)
    if bias['active']:
        original_goals = dict(trace['goals_sec'])
        planning_goals = {s: original_goals[s]/factors[s] for s in axes}
        planning_total = sum(planning_goals.values())
        result, trace = fit_widths(observations, axes,
            planning_total+trace['overhead_sec'], planning_goals['read']/planning_total,
            visited=visited, latency_tolerance=latency_tolerance, read_ratio_tolerance=read_ratio_tolerance)
        trace['proposal_goals_before_confirmation_sec'] = dict(trace['goals_sec'])
        trace['goals_sec'] = original_goals
        values = {s: values[s]*factors[s] for s in axes}
    trace['confirmation_bias'] = bias
    seen = {tuple(sorted(v.items())) if isinstance(v, dict) else tuple(sorted(v))
            for v in (visited or [])}

    def error(widths):
        costs = {s: values[s]*widths[s]/current[s] for s in axes}
        total = sum(costs.values())
        return max(abs(total+trace['overhead_sec']-target)/max(target*latency_tolerance, 1e-9),
                   abs(costs['read']/max(total, 1e-9)-ratio)/max(read_ratio_tolerance, 1e-9))

    def fresh(widths):
        return widths != current and tuple(sorted(widths.items())) not in seen

    changes = [s for s in axes if result[s] != current[s]]
    action = 'retain_range_proposal'
    original = dict(result)
    if len(changes) == 2 and error(current) <= 3:
        choices = []
        for side in changes:
            candidate = {**current, side: result[side]}
            partner = 'write' if side == 'read' else 'read'
            goal = trace['goals_sec'][partner]
            close = abs(values[partner]-goal) <= latency_tolerance*max(goal, 1e-9)
            if close and fresh(candidate) and error(candidate) <= .75:
                choices.append(candidate)
        if choices:
            result = min(choices, key=error)
            action = 'hold_close_partner_for_single_axis_correction'

    if action == 'retain_range_proposal' and not bias['active'] and len(observations) >= 2 and error(current) <= 3:
        previous = observations[-2]['widths']
        damped = dict(result)
        for side in changes:
            info = trace['axes'][side]
            reversed_direction = (current[side]-previous[side])*(result[side]-current[side]) < 0
            if (reversed_direction and not info.get('bracket')
                    and info.get('slope_sec_per_width') is None):
                value = round(math.sqrt(current[side]*result[side]))
                low, high = info['safe_width_interval']
                damped[side] = max(low, min(high, value))
        if (damped != result and fresh(damped) and error(damped) < error(current)
                and all(1 <= damped[s] <= axes[s].max_width for s in axes)):
            result = damped
            action = 'damp_untrusted_local_direction_reversal'
    trace['local_control'] = {'method': action, 'original_proposal': original,
        'predicted_normalized_joint_error': error(result), 'prediction_is_evidence': False}
    for side in axes:
        trace['axes'][side].update(to_width=result[side], applied_factor=result[side]/current[side],
                                   domain_limit=result[side] in (1, axes[side].max_width))
    return result, trace
