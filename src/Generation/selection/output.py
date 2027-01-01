"""Export the selected SQL, measured metrics and target errors."""
from statistics import mean
from Generation import ENGINE_NAME
from Generation.inputs.target import UNITS

RESOURCE_FIELDS = (
    "latency_sec", "cpu_utilization_percent_one_core", "rss_anon_mean_mib",
    "session_memory_mean_mib", "read_time_ratio", "read_sec", "write_sec",
)


def differences(target, actual, ratio):
    return {
        "primary_actual": actual, "primary_unit": UNITS[target["metric"]],
        "primary_relative_error_pct": 100 * abs(actual - target["target"]) / target["target"],
        "read_time_ratio_actual": ratio,
        "read_time_ratio_signed_error_pp": 100 * (ratio - target["read_time_ratio"]),
        "read_time_ratio_absolute_error_pp": 100 * abs(ratio - target["read_time_ratio"]),
    }


def resource_output(raw, target):
    c = raw.get("confirmation") or {}
    s = raw.get("selected") or {}
    groups = c.get("instances") or []
    result = {"engine": ENGINE_NAME, "engine_status": raw["status"],
              "generation_time_sec": raw["wall_sec"], "transaction": None}
    if not (s.get("sql") and groups and c.get("valid_confirmation")):
        return result
    metrics = {k: mean(group[k] for group in groups) for k in RESOURCE_FIELDS
               if all(isinstance(group.get(k), (float, int)) for group in groups)}
    primary = metrics[raw["objective"]["metric_field"]]
    result.update(
        transaction={"business_purpose": s["business_intent"], "bounds": s["widths"],
                     "sql": s.get("executed_sql") or s["sql"]},
        metrics=metrics, errors=differences(target, primary, metrics["read_time_ratio"]),
        aggregation="arithmetic mean of all final confirmation group estimates",
        confirmation_groups=len(groups), measured_executions=sum(len(g["replays"]) for g in groups),
        confirmed_within_engine_tolerances=c["all_groups_pass"],
        rollback=all(g["rollback"] for g in groups), semantic_score=c["semantic_score"],
        s_score={k: c["s_score"][k] for k in ("value", "components", "weights")},
    )
    return result


def latency_output(raw, target):
    result = {"engine": ENGINE_NAME, "engine_status": raw.get("selection_status", "NO_SELECTED_RESULT"),
              "generation_time_sec": (raw.get("timing") or {}).get("total_wall_sec"), "transaction": None}
    if not raw.get("transactions"):
        return result
    chosen = raw["transactions"][0]
    tx, ev = chosen["transaction"], chosen["execution_evidence"]
    actual = ev.get("median_latency_sec", ev.get("latency_sec"))
    ratio = ev.get("median_read_time_ratio", ev.get("actual_read_time_ratio"))
    if not ev.get("rollback") or actual is None or ratio is None:
        return result
    checks = raw.get("selected_target_checks", {}).get(tx["transaction_id"], {})
    result.update(
        transaction={"business_purpose": tx["business_intent"],
                     "sql": ev.get("executed_sql") or [s["sql"] for s in tx["statements"]]},
        metrics={"latency_sec": actual, "read_time_ratio": ratio},
        errors=differences(target, actual, ratio),
        aggregation=ev.get("measurement_aggregation"), measured_executions=ev.get("successful_repetitions"),
        confirmed_within_engine_tolerances=bool(checks.get("all")), rollback=True,
        semantic_score=(chosen.get("semantic_evaluation") or {}).get("semantic_strength_score"),
        target_checks=checks,
    )
    return result


def sql_script(sql):
    return "BEGIN;\n\n" + "\n\n".join(s.rstrip().rstrip(";") + ";" for s in sql) + "\n\nROLLBACK;\n"
