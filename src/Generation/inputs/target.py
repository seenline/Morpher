"""Validate the user target and define its units."""
import math

UNITS = {"latency": "s", "cpu": "% of one logical CPU", "memory": "MiB"}
def validate_target(target):
    fields = {"metric", "target", "read_time_ratio"}
    if not isinstance(target, dict) or set(target) != fields or target["metric"] not in UNITS:
        raise ValueError("Expected metric (latency/cpu/memory), target and read_time_ratio")
    for k in ("target", "read_time_ratio"):
        if type(target[k]) not in (int, float) or not math.isfinite(target[k]):
            raise ValueError(f"{k} must be a finite number")
    if target["target"] <= 0 or (target["metric"] == "cpu" and target["target"] > 100):
        raise ValueError("Target must be positive; CPU is measured on a 0 to 100 scale")
    if not 0 < target["read_time_ratio"] < 1:
        raise ValueError("read_time_ratio must be strictly between 0 and 1 (e.g. 0.60)")
    return target
