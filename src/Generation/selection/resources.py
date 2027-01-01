"""Decide whether the final resource measurements meet the configured targets."""
from statistics import mean


def evaluate_confirmation(evidence, semantic, objective, policy, close_to_target):
    checks=[objective.checks(m) for m in evidence]
    valid=all(c['effective_work'] and c['rollback'] for c in checks) and semantic>=policy.semantic_threshold
    if objective.is_point:
        if policy.early_read_error_pp is not None:
            confirmed_mean={objective.field:mean(m[objective.field] for m in evidence),
                            'read_time_ratio':mean(m['read_time_ratio'] for m in evidence),
                            'effective_work':all(c['effective_work'] for c in checks),
                            'rollback':all(c['rollback'] for c in checks)}
            passed=valid and close_to_target(confirmed_mean)
        else:
            passed=valid
    else:
        passed=valid and all(objective.attained(m) for m in evidence)
    return checks, valid, passed
