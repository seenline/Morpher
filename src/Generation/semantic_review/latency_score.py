from Generation.tools.models import SemanticEvaluation, TransactionCase, TransactionScore


def latency_proximity_score(measured_sec: float | None, target_sec: float) -> float:
    """Return 1 at the target and decrease smoothly with relative latency error."""
    if measured_sec is None or measured_sec <= 0 or target_sec <= 0:
        return 0.0
    relative_error = abs(measured_sec - target_sec) / target_sec
    return 1.0 / (1.0 + relative_error)


def read_time_score(actual_ratio: float | None, target_ratio: float,
                    tolerance: float, execution_succeeded: bool,
                    continuous: bool = False) -> tuple[float, bool]:
    if not execution_succeeded or actual_ratio is None:
        return 0.0, False
    distance = abs(actual_ratio - target_ratio)
    meets = distance <= tolerance
    if meets:
        return 1.0, True
    if not continuous:
        return 0.0, False
    excess = max(0.0, distance - tolerance)
    scale = max(0.25, 1.0 - tolerance)
    return max(0.0, 1.0 - excess / scale), False


def build_score(case: TransactionCase, evidence: dict, semantic: SemanticEvaluation,
                read_time_ratio_tolerance: float,
                latency_weight: float = 1 / 3,
                read_time_weight: float = 1 / 3,
                semantic_weight: float = 1 / 3,
                continuous_read_score: bool = False) -> TransactionScore:
    succeeded = evidence.get("status") == "SUCCESS"
    measured = evidence.get("latency_sec") if succeeded else None
    read_time = float(evidence.get("read_execution_sec") or 0.0)
    write_time = float(evidence.get("write_execution_sec") or 0.0)
    actual_ratio = evidence.get("actual_read_time_ratio") if succeeded else None
    latency_score = latency_proximity_score(measured, case.target_latency_sec)
    read_score, read_ratio_met = read_time_score(
        actual_ratio, case.requested_read_time_ratio, read_time_ratio_tolerance, succeeded,
        continuous=continuous_read_score,
    )
    weight_sum = latency_weight + read_time_weight + semantic_weight
    if weight_sum <= 0:
        raise ValueError("score weights must sum to a positive value")
    overall = (
        latency_weight * latency_score
        + read_time_weight * read_score
        + semantic_weight * semantic.semantic_strength_score
    ) / weight_sum
    explanation = (
        f"Latency proximity={latency_score:.3f} using 1/(1+relative error); "
        f"measured={measured!r}s, target={case.target_latency_sec}s. "
        f"Read execution-time ratio={actual_ratio!r}, target={case.requested_read_time_ratio}, "
        f"tolerance=+/-{read_time_ratio_tolerance:.3f}; meets={read_ratio_met}. "
        f"Semantic evaluation: {semantic.explanation} "
        f"Overall score uses weights latency={latency_weight / weight_sum:.2f}, "
        f"read/write={read_time_weight / weight_sum:.2f}, semantic={semantic_weight / weight_sum:.2f}."
    )
    return TransactionScore(
        latency_score=latency_score,
        read_write_score=read_score,
        semantic_strength_score=semantic.semantic_strength_score,
        overall_score=overall,
        estimated_latency_sec=None,
        measured_latency_sec=measured,
        target_read_time_ratio=case.requested_read_time_ratio,
        actual_read_time_ratio=actual_ratio,
        read_time_sec=read_time,
        write_time_sec=write_time,
        meets_read_write_requirement=read_ratio_met,
        semantic_strength=semantic.semantic_strength,
        explanation=explanation,
    )
