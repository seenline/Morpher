"""Run the native focused latency search and persist its measured result."""
from __future__ import annotations

import json
import time
from pathlib import Path

from Generation import ENGINE_NAME
from Generation.tools.database import resolve_pool_dsns
from Generation.inputs.schema import load_schema

from Generation.workflow.latency_budget import BudgetExpired, RunBudget
from Generation.workflow.latency_policy import Settings
from Generation.inputs.history import compatible_history, load_data_profile, load_history
from Generation.workflow.latency_search import execute_focused_search


def run_focused(*, target_latency_sec: float, target_read_time_ratio: float,
                schema_path: str | Path, history_path: str | Path, output_path: str | Path,
                settings: Settings, seed: int = 42000,
                parallel_llm: bool = True, llm_concurrency: int = 3) -> dict:
    output = Path(output_path)
    started = time.perf_counter()
    if not parallel_llm:
        settings.database_pool_dsns = resolve_pool_dsns(settings)[0]
    settings._run_budget = RunBudget(settings.generation_wall_budget_sec, target_latency_sec,
        llm_concurrency if parallel_llm else 1, started=started, soft_goal=settings.generation_soft_goal_sec)
    settings._run_budget.progress_path = output.with_suffix('.progress.json')
    settings._run_budget.write_progress()
    events = []
    try:
        schema = load_schema(Path(schema_path).resolve())
        history = load_history(Path(history_path).resolve())
        profile_start = time.perf_counter()
        schema.data_profile = load_data_profile(settings, schema)
        compatible = compatible_history(history, schema)
        events.append({"node": "load_context", "history_count": len(compatible),
                       "excluded_history_profile_mismatch": len(history) - len(compatible),
                       "data_profile_sec": time.perf_counter() - profile_start,
                       "profile_column_count": len(schema.data_profile.get("columns", {}))})
        search = execute_focused_search({
            "settings": settings, "schema": schema, "history": compatible,
            "target_latency_sec": target_latency_sec, "target_read_time_ratio": target_read_time_ratio,
            "parallel_llm": parallel_llm, "llm_concurrency": llm_concurrency,
            "seed": seed, "run_started_monotonic": started, "output_path": str(output),
        })
        result = search["result"]
        events.extend(search["events"])
        events.append({"node": "write_result", "path": str(output)})
    except Exception as exc:
        if not isinstance(exc, BudgetExpired) and settings._run_budget.remaining() > .1:
            raise
        events = []
        result = {"target_latency_sec": target_latency_sec, "selected_transaction_count": 0,
                  "transactions": [], "failure_summary": {"stage": "end_to_end_budget", "error": str(exc)}}
    result["architecture"] = ENGINE_NAME
    result["execution_mode"] = "parallel" if parallel_llm else "serial"
    result["events"] = events
    elapsed = time.perf_counter() - started
    result.setdefault("timing", {}).update(total_wall_sec=elapsed, generation_time_sec=elapsed,
                                         end_to_end_generation_sec=elapsed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf8")
    return result
