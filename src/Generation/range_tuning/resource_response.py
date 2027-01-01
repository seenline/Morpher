"""Measure target error and choose new bounds from measured resource responses."""

import math
from dataclasses import asdict, dataclass

from Generation.tools.config import skill_text

SESSION_MEMORY_FIELD = "session_memory_mean_mib"
FIELDS = {"cpu": "cpu_utilization_percent_one_core", "memory": "rss_anon_mean_mib",
          "session_memory": SESSION_MEMORY_FIELD}


@dataclass(frozen=True)
class Objective:
    metric: str
    value: float
    read_min: float = .50
    read_max: float = .60
    cpu_tolerance_pp: float = 2.
    memory_relative_tolerance: float = .10
    memory_absolute_tolerance_mib: float = .5
    memory_tolerance_baseline_mib: float = 0.

    def __post_init__(self):
        if self.metric not in FIELDS or not all(math.isfinite(v) for v in
                (self.value, self.read_min, self.read_max, self.cpu_tolerance_pp,
                 self.memory_relative_tolerance, self.memory_absolute_tolerance_mib,
                 self.memory_tolerance_baseline_mib)):
            raise ValueError("Unknown metric or nonfinite target")
        if self.value <= 0 or (self.metric == "cpu" and self.value > 100):
            raise ValueError("Target must be positive; single-core CPU cannot exceed 100")
        if not 0 < self.read_min <= self.read_max < 1:
            raise ValueError("Read-time target or interval must lie strictly between zero and one")
        if min(self.cpu_tolerance_pp, self.memory_relative_tolerance, self.memory_absolute_tolerance_mib) <= 0:
            raise ValueError("Tolerances must be positive")
        if not 0 <= self.memory_tolerance_baseline_mib <= self.value:
            raise ValueError("The memory tolerance baseline must be between zero and the target")
        if self.metric != 'memory' and self.memory_tolerance_baseline_mib:
            raise ValueError("A memory baseline applies only to memory targets")

    @property
    def field(self):
        return FIELDS[self.metric]

    @property
    def tolerance(self):
        if self.metric == "session_memory":
            return max(.02, self.value * self.memory_relative_tolerance)
        return self.cpu_tolerance_pp if self.metric == "cpu" else max(
            self.memory_absolute_tolerance_mib,
            (self.value - self.memory_tolerance_baseline_mib) * self.memory_relative_tolerance)

    @property
    def midpoint(self):
        return (self.read_min + self.read_max) / 2

    @property
    def is_point(self):
        return self.read_min == self.read_max

    @property
    def ratio_scale(self):
        return .05 if self.is_point else (self.read_max - self.read_min) / 2

    def describe(self):
        fields = asdict(self)
        if self.is_point:
            fields.pop('read_min')
            fields.pop('read_max')
            fields['read_time_ratio_target'] = self.midpoint
            fields['read_error_search_scale_pp'] = 100 * self.ratio_scale
        if not self.memory_tolerance_baseline_mib:
            fields.pop('memory_tolerance_baseline_mib')
        return {**fields, "metric_field": self.field, "absolute_tolerance": self.tolerance,
                "unit": "percent_one_core" if self.metric == "cpu" else "MiB",
                "memory_definition": ("arithmetic mean of MySQL Performance Schema thread TOTAL_MEMORY "
                                      "bytes divided by 1048576, sampled during active rollback transactions"
                                      if self.metric == "session_memory"
                                      else "arithmetic mean of active absolute process RssAnon samples"),
                "ratio_definition": "SELECT execution plus full fetch / all statement execution plus full fetch",
                "latency_is_target": False}

    def errors(self, measurement):
        value = measurement.get(self.field)
        ratio = measurement.get("read_time_ratio")
        if value is None or ratio is None or not all(math.isfinite(x) for x in (value, ratio)):
            return math.inf, math.inf
        error = abs(value - self.value) / self.tolerance
        outside = max(self.read_min - ratio, 0, ratio - self.read_max)
        return error, outside / self.ratio_scale

    def checks(self, measurement):
        resource, ratio = self.errors(measurement)
        return {"resource": resource <= 1., "read_time_ratio": ratio <= 1e-12,
                "effective_work": measurement.get("effective_work") is True,
                "rollback": measurement.get("rollback") is True,
                "resource_error_absolute": (abs(measurement[self.field] - self.value)
                    if measurement.get(self.field) is not None else None),
                "resource_error_in_tolerances": resource if math.isfinite(resource) else None}

    def attained(self, measurement):
        c = self.checks(measurement)
        return all(c[k] for k in ("resource", "read_time_ratio", "effective_work", "rollback"))

    def close_to_point(self, measurement, read_error_pp):
        resource, read = self.errors(measurement)
        return (resource <= 1. and read <= (read_error_pp / 100 + 1e-12) / self.ratio_scale
                and measurement.get('effective_work') is True and measurement.get('rollback') is True)

    def rank(self, measurement, s_score=0.):
        if self.is_point:
            return self.search_rank(measurement, s_score)
        resource, ratio = self.errors(measurement)
        return (ratio > 1e-12, ratio if ratio > 1e-12 else resource,
                resource if ratio > 1e-12 else 0., -s_score)

    def loss(self, measurement):
        resource, ratio = self.errors(measurement)
        return max(resource,ratio)+.05*(resource+ratio)

    def search_rank(self,measurement,s_score=0.):
        resource,ratio=self.errors(measurement)
        return (max(resource,ratio),resource+ratio,ratio,-s_score)


def distinct_numeric_probe(widths, visited):
    """Require a measurable search perturbation, without restricting confirmation.

    At large scopes, a one-row change is effectively a costly remeasurement of
    a visited point. Explore at least 1% on one axis; small integer scopes still
    allow a single-row adjustment. This is a search resolution, not an outcome
    tolerance, and repeated final measurements remain untouched.
    """
    key = tuple(widths[s] for s in ('read', 'write'))
    return all(any(abs(a-b) >= max(1, .01*min(a, b)) for a, b in zip(key, old))
               for old in visited)


def pool_repeated_observations(observations):
    """Estimate response at identical widths from repeated sessions, for search only.

    Final acceptance continues to inspect every original confirmation group.
    No values from different widths, instances or SQL families are blended.
    """
    groups={}
    for row in observations:
        key=(id(row.get('family')),row['widths']['read'],row['widths']['write'],row['measurement'].get('instance'))
        groups.setdefault(key,[]).append(row)
    result=[]
    for group in groups.values():
        value=dict(group[-1]['measurement'])
        for name in (*FIELDS.values(), 'read_time_ratio'):
            if all(isinstance(r['measurement'].get(name),(int,float)) for r in group):
                value[name]=sum(r['measurement'][name] for r in group)/len(group)
        result.append({**group[-1],'measurement':value,'repeat_observations':len(group),
                       'confirmation_measurements':[r['measurement'] for r in group if r.get('is_confirmation')]})
    return result


def current_response_window(observations, objective):
    """Retire pre-shift search evidence after three agreeing same-scope checks.

    This is a local model-validity decision, not a diagnosis of server drift.
    All raw observations, spent trials, visited scopes and acceptance checks
    remain unchanged. A single noisy group cannot retire a response model.
    Reconstructing it from chronological evidence also supports resumed runs.
    """
    start = 0
    resets = []
    index = 0
    while index < len(observations):
        row = observations[index]
        if not row.get('is_confirmation'):
            index += 1
            continue
        key = (row['widths'], row['measurement'].get('instance'))
        end = index + 1
        while end < len(observations) and end - index < 3:
            nxt = observations[end]
            if not nxt.get('is_confirmation') or (nxt['widths'], nxt['measurement'].get('instance')) != key:
                break
            end += 1
        prior = [o for o in observations[start:index]
                 if (o['widths'], o['measurement'].get('instance')) == key]
        if end - index >= 3 and prior:
            anchor = pool_repeated_observations(prior)[0]['measurement']
            for field, threshold in ((objective.field, 2 * objective.tolerance),
                                     ('read_time_ratio', 2 * objective.ratio_scale)):
                differences = [o['measurement'][field] - anchor[field] for o in observations[index:end]]
                if all(v > threshold for v in differences) or all(v < -threshold for v in differences):
                    resets.append({'start_observation': index, 'widths': dict(row['widths']),
                        'field': field, 'previous_value': anchor[field],
                        'confirmation_values': [o['measurement'][field] for o in observations[index:end]],
                        'threshold': threshold})
                    start = index
                    break
        index = end
    return observations[start:], resets


def _solve2(a, b, c, d, y, z):
    det = a * d - b * c
    if abs(det) < 1e-9:
        return None
    return ((y * d - b * z) / det, (a * z - y * c) / det)


def suggestion(observations, axes, objective, visited, *, coupled=False):
    """Fit a local 2x2 Jacobian in log-width space from actual same-worker probes.

    Poorly conditioned/flat resource responses never become proportional laws.
    A bounded experiment identifies a missing axis before a response is used.
    The ratio interval is a constraint; its midpoint provides noise margin.
    """
    if not observations:
        return None, {"reason": "missing_measurement"}
    observations, _ = current_response_window(observations, objective)
    observations=pool_repeated_observations(observations)
    best = min(observations, key=lambda o: objective.search_rank(o["measurement"]))
    w, m = best["widths"], best["measurement"]
    confirmed=best.get('confirmation_measurements',[])
    if not objective.is_point and confirmed and all(objective.errors(x)[0]<=1 for x in confirmed) and any(
            not objective.read_min<=x['read_time_ratio']<=objective.read_max for x in confirmed):
        r=m['read_time_ratio'];mid=objective.midpoint
        side='write' if r>mid else 'read'
        scale=(r/(1-r)*(1-mid)/mid) if side=='write' else (mid/(1-mid)*(1-r)/r)
        widths=dict(w)
        widths[side]=max(1,min(int(axes[side].max_width),round(w[side]*min(1.5,max(1.,scale)))))
        if not coupled and distinct_numeric_probe(widths, visited):
            return widths,{'reason':'confirmation_ratio_margin','anchor_widths':w,'predicted':None,
                           'resource_already_repeatable':True,'requires_actual_measurement':True}
        other='read' if side=='write' else 'write'
        widths=dict(w)
        widths[other]=max(1,round(w[other]*max(.95,1/scale)))
        if not coupled and distinct_numeric_probe(widths, visited):
            return widths,{'reason':'confirmation_ratio_margin_contract_other_side',
                           'anchor_widths':w,'predicted':None,'resource_already_repeatable':True,
                           'requires_actual_measurement':True}
    same=[o for o in observations if o['measurement'].get('instance')==m.get('instance')]
    if (objective.metric=='cpu' and len(same)>=3
            and all(o['measurement'][objective.field]>objective.value+objective.tolerance for o in same)
            and min(same[0]['widths'].values())>=256):
        widths={s:max(1,min(int(axes[s].max_width),round(same[0]['widths'][s]/16)))
                for s in ('read','write')}
        if distinct_numeric_probe(widths, visited):
            return widths,{'reason':'bounded_cpu_joint_contraction','anchor_widths':same[0]['widths'],
                           'predicted':None,'scale_divisor':16,'requires_actual_measurement':True}
    if len(observations)>=6 and objective.errors(m)[0]>1:
        values=[o["measurement"][objective.field] for o in observations]
        span=max(values)-min(values)
        if span<objective.tolerance*.35:
            return None,{"reason":"resource_flat_across_actual_range_probes","resource_span":span}
    names = ("read", "write")
    candidates = []
    rows = []
    for o in observations:
        if o is best or o["measurement"].get("instance") != m.get("instance"):
            continue
        dx = [math.log(o["widths"][s] / w[s]) for s in names]
        distance = sum(v*v for v in dx)
        if distance < 1e-8:
            continue
        weight = 1 / (1 + distance)
        rows.append((dx, [(o["measurement"][objective.field] - m[objective.field]) / objective.tolerance,
                         (o["measurement"]["read_time_ratio"] - m["read_time_ratio"]) / .05], weight))
    jacobian = None
    if len(rows) >= 2:
        a = sum(x[0]**2 * wt for x, y, wt in rows)
        b = sum(x[0]*x[1]*wt for x, y, wt in rows)
        d = sum(x[1]**2 * wt for x, y, wt in rows)
        columns = [_solve2(a, b, b, d, sum(x[0]*y[k]*wt for x,y,wt in rows),
                         sum(x[1]*y[k]*wt for x,y,wt in rows)) for k in range(2)]
        if all(c is not None for c in columns):
            jacobian = columns
            resource_residual=(objective.value-m[objective.field])/objective.tolerance
            margin=(objective.read_max-objective.read_min)*.1
            ratio_targets=(objective.midpoint,objective.read_min+margin,objective.read_max-margin,
                           objective.read_min,objective.read_max,
                           min(objective.read_max,max(objective.read_min,m['read_time_ratio'])))
            for ratio_target in dict.fromkeys(ratio_targets):
                step = _solve2(*jacobian[0], *jacobian[1],resource_residual,
                               (ratio_target-m['read_time_ratio'])/.05)
                if step:
                    for shrink in (1., .5, .25):
                        candidates.append(({s: w[s]*math.exp(max(-1.6, min(1.6, step[i]*shrink)))
                                            for i,s in enumerate(names)}, "measured_resource_jacobian"))
            norm=sum(x*x for x in jacobian[0])
            if norm>1e-8:
                step=[resource_residual*x/norm for x in jacobian[0]]
                for shrink in (1.,.95,.5,.25):
                    candidates.append(({s:w[s]*math.exp(max(-1.6,min(1.6,step[i]*shrink)))
                                        for i,s in enumerate(names)},'measured_resource_gradient'))
    r = m["read_time_ratio"]
    if r > 0 and r < 1 and not objective.read_min <= r <= objective.read_max:
        if r<objective.read_min:
            candidates.append(({"read":w["read"],"write":w["write"]*r/(1-r)*(1-objective.midpoint)/objective.midpoint},
                               "contract_write_to_ratio_interval"))
        else:
            candidates.append(({"read":w["read"]*(1-r)/r*objective.midpoint/(1-objective.midpoint),"write":w["write"]},
                               "contract_read_to_ratio_interval"))
        candidates.append(({"read": w["read"] * max(.2,min(5, objective.midpoint/r)),
                            "write": w["write"] * max(.2,min(5, (1-objective.midpoint)/(1-r)))},
                           "measured_side_time_balance"))
    explored_sides = {s: sum(abs(o["widths"][s]/w[s]-1) > .1 for o in observations) for s in names}
    for s in sorted(names, key=lambda s: explored_sides[s]):
        for scale in (2., .5, 4., .25):
            candidates.append(({**w, s: w[s]*scale}, "bounded_axis_identification"))
    for scale in (2., .5, 4., .25):
        candidates.append(({s:w[s]*scale for s in names}, "joint_scale_exploration"))
    available = []
    for widths, reason in candidates:
        widths = {s: max(1,min(int(axes[s].max_width),round(widths[s]))) for s in names}
        if coupled and widths['read'] != widths['write']:
            continue
        if not distinct_numeric_probe(widths, visited):
            continue
        predicted = None
        if jacobian:
            dx = [math.log(widths[s]/w[s]) for s in names]
            predicted = {**m, objective.field: m[objective.field] + objective.tolerance*sum(jacobian[0][i]*dx[i] for i in range(2)),
                         "read_time_ratio": m["read_time_ratio"] + .05*sum(jacobian[1][i]*dx[i] for i in range(2))}
        available.append((widths, {"reason":reason,"jacobian":jacobian,"anchor_widths":w,
                                  "predicted":predicted,"measured_points":len(observations)}))
    if not available:
        return None,{"reason":"all_valid_numeric_probes_exhausted"}
    improved = [p for p in available if p[1]["predicted"] and
                objective.loss(p[1]["predicted"]) < objective.loss(m)*.97]
    if improved:
        return min(improved,key=lambda p:objective.loss(p[1]["predicted"]))
    if jacobian and len(observations)>=6 and objective.errors(m)[0]>1:
        direction=1 if objective.value>m[objective.field] else -1
        gradients=[direction*g for g in jacobian[0]]
        at_improving_limits=all(
            abs(g)<=1e-6 or (g>0 and w[s]>=int(axes[s].max_width)) or (g<0 and w[s]<=1)
            for s,g in zip(names,gradients))
        if any(abs(g)>1e-6 for g in gradients) and at_improving_limits:
            return None,{'reason':'resource_direction_at_probe_limits_without_improving_prediction',
                'jacobian':jacobian,'anchor_widths':w,'measured_points':len(observations),
                'probe_limits':{s:int(axes[s].max_width) for s in names},
                'interpretation': skill_text('refinement/resources', 'probe_limit')}
    if len(observations) >= 6:
        values=[o["measurement"][objective.field] for o in observations]
        if objective.errors(m)[0]>1 and max(values)-min(values) < objective.tolerance*.35:
            return None,{"reason":"resource_flat_across_actual_range_probes","resource_span":max(values)-min(values)}
        last=min(observations[-3:], key=lambda o:objective.loss(o["measurement"]))
        if len(observations)>=9 and objective.loss(last["measurement"]) >= objective.loss(m)*.98:
            return None,{"reason":"no_recent_joint_improvement"}
    return available[0]
