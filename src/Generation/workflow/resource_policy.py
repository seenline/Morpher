"""Resource generation settings, execution budgets and final reserves."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Mapping


class Resource(StrEnum):
    LLM_REQUESTS = "llm_requests"
    DB_EXECUTIONS = "db_executions"
    OPTIMIZATION_TRIALS = "optimization_trials"
    REPAIR_ATTEMPTS = "repair_attempts"


def _count(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("resource counts must be nonnegative integers")


@dataclass(frozen=True)
class BudgetPolicy:
    llm_requests: int = 22
    db_executions: int = 39
    optimization_trials: int = 10
    repair_attempts: int = 3
    final_llm_requests: int = 2
    final_db_executions: int = 4
    final_optimization_trials: int = 2

    def __post_init__(self) -> None:
        for value in asdict(self).values():
            _count(value)
        for name in ("llm_requests", "db_executions", "optimization_trials"):
            if getattr(self, "final_" + name) > getattr(self, name):
                raise ValueError(f"final reserve exceeds total {name}")

    def limits(self) -> dict[Resource, int]:
        return {resource: getattr(self, resource.value) for resource in Resource}

    def final_reserves(self) -> dict[Resource, int]:
        return {Resource.LLM_REQUESTS: self.final_llm_requests,
                Resource.DB_EXECUTIONS: self.final_db_executions,
                Resource.OPTIMIZATION_TRIALS: self.final_optimization_trials,
                Resource.REPAIR_ATTEMPTS: 0}


class BudgetExhausted(RuntimeError):
    pass


class WorkBudget:
    def __init__(self, policy: BudgetPolicy):
        self.limits = MappingProxyType(policy.limits())
        self.final_reserves = MappingProxyType(policy.final_reserves())
        self._used = {resource: 0 for resource in Resource}
        self._events: list[dict] = []
        self._tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self._lock = Lock()

    def _available(self, resource: Resource, final: bool) -> int:
        return max(0, self.limits[resource] - self._used[resource]
                   - (0 if final else self.final_reserves[resource]))

    def available(self, resource: Resource, *, final: bool = False) -> int:
        resource = Resource(resource)
        with self._lock:
            return self._available(resource, final)

    def spend(self, resource: Resource, *, purpose: str, final: bool = False) -> None:
        """Charge one issued operation, preserving capacity for final confirmation."""
        resource = Resource(resource)
        with self._lock:
            event = {"resource": resource.value, "count": 1, "purpose": purpose, "final": final}
            if self._available(resource, final) < 1:
                self._events.append({"event": "denied", **event})
                raise BudgetExhausted(f"{resource.value} budget cannot fund {purpose}")
            self._used[resource] += 1
            self._events.append({"event": "reserved", **event})
            self._events.append({"event": "spent", "resource": resource.value, "purpose": purpose})

    def record_tokens(self, usage: Mapping[str, int]) -> None:
        """Record provider-reported counters only; no guessed price or token count."""
        updates = {}
        for name in self._tokens:
            if name in usage:
                _count(usage[name])
                updates[name] = usage[name]
        with self._lock:
            for name, count in updates.items():
                self._tokens[name] += count

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "limits": {r.value: n for r, n in self.limits.items()},
                "used": {r.value: n for r, n in self._used.items()},
                "reserved_for_finalization": {r.value: n for r, n in self.final_reserves.items()},
                "inflight_reserved": {r.value: 0 for r in Resource},
                "token_usage": dict(self._tokens),
                "events": [dict(event) for event in self._events],
            }


@dataclass(frozen=True)
class ResourceConfig:
    initial_candidates: int
    max_replans: int
    trials_per_structure: int
    max_trials: int
    llm_requests: int
    db_executions: int
    generation_attempts: int
    sample_interval_ms: float
    min_measured_sec: float
    min_replays: int
    max_replays: int
    statement_timeout_sec: float
    search_instance: int
    confirmation_instances: tuple
    confirmation_replays: int
    semantic_threshold: float
    early_read_error_pp: float | None
    score_weights: dict

    def __post_init__(self):
        integers = (self.initial_candidates, self.max_replans, self.trials_per_structure,
                    self.max_trials, self.llm_requests, self.db_executions, self.generation_attempts,
                    self.min_replays, self.max_replays, self.confirmation_replays)
        if any(type(x) is not int or x < 0 for x in integers) or self.initial_candidates < 1:
            raise ValueError("Invalid work counts")
        if self.min_replays < 1 or self.max_replays < self.min_replays or self.confirmation_replays < 2:
            raise ValueError("Invalid replay counts")
        if min(self.sample_interval_ms, self.min_measured_sec, self.statement_timeout_sec) <= 0:
            raise ValueError("Invalid measurement windows")
        if self.search_instance not in (1,2,3) or len(self.confirmation_instances)!=3:
            raise ValueError("Choose one of the three configured instances and three confirmation groups")
        if any(type(i) is not int or i not in (1,2,3) for i in self.confirmation_instances):
            raise ValueError("Unknown confirmation instance")
        if self.confirmation_instances[0]!=self.search_instance:
            raise ValueError("The first confirmation must use the search instance")
        if set(self.score_weights) != {"purpose_clarity", "purpose_diversity", "sql_diversity"}:
            raise ValueError("Unknown s-score components")
        if any(v < 0 for v in self.score_weights.values()) or abs(sum(self.score_weights.values()) - 1) > 1e-9:
            raise ValueError("s-score weights must be nonnegative and sum to one")
        if self.early_read_error_pp is not None and (
                not math.isfinite(self.early_read_error_pp) or not 0 < self.early_read_error_pp < 100):
            raise ValueError("The early read-time error must be positive and below 100 percentage points")

    def budget_policy(self):
        reserve = len(self.confirmation_instances) * (1 + max(self.confirmation_replays, self.max_replays))
        return BudgetPolicy(llm_requests=self.llm_requests,
            db_executions=self.db_executions, optimization_trials=self.max_trials,
            repair_attempts=self.llm_requests, final_llm_requests=2, final_db_executions=reserve,
            final_optimization_trials=0)

    def describe(self):
        fields = asdict(self)
        if self.early_read_error_pp is None:
            del fields['early_read_error_pp']
        return fields

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8"))["resource"])
