"""Settings of the latency generation path. Values come from the "latency" section of config.json."""

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, PrivateAttr, SecretStr

from Generation.tools.database import DatabaseSettings

Thinking = Literal['disabled', 'low', 'high', 'max']


class Settings(DatabaseSettings):
    llm_api_key: SecretStr
    llm_base_url: str
    llm_model: str
    scorer_model: str
    llm_timeout_sec: float = Field(gt=0)
    llm_thinking: Thinking
    llm_max_tokens: int | None = Field(ge=512, le=32768)
    llm_max_retries: int = Field(ge=0, le=10)
    llm_retry_base_sec: float = Field(ge=0, le=30)
    llm_retry_max_sec: float = Field(ge=0, le=60)
    focused_candidate_count: int = Field(ge=1, le=4)
    focused_reasoned_candidates: int = Field(ge=0, le=4)
    focused_search_probes: int = Field(ge=0, le=30)
    focused_final_refinements: int = Field(ge=0, le=6)
    focused_side_replans: int = Field(ge=0, le=3)
    focused_structural_operations: bool
    focused_structural_plateau_gain: float = Field(ge=0, le=1)
    focused_generation_thinking: Thinking
    focused_review_thinking: Thinking
    reserved_probes_per_candidate: int = Field(ge=0, le=5)
    validation_max_samples: int = Field(ge=2, le=5)
    measurement_warmups: int = Field(ge=0, le=5)
    evidence_max_age_sec: float = Field(gt=0)
    probe_warm_max_age_sec: float = Field(gt=0)
    extreme_probe_target_multiple: float = Field(ge=2)
    statement_timeout_sec: float = Field(gt=0)
    lock_timeout_ms: int = Field(gt=0)
    max_transaction_statements: int = Field(ge=2, le=100)
    optimization_stop_latency_tolerance: float = Field(ge=0, le=1)
    read_time_ratio_tolerance: float = Field(ge=0, le=1)
    optimization_stop_semantic_score: float = Field(ge=0, le=1)
    generation_wall_budget_sec: float = Field(ge=0)
    generation_soft_goal_sec: float = Field(ge=0)
    _search_stop: object = PrivateAttr(default=None)
    _run_budget: object = PrivateAttr(default=None)
    _work_budget: object = PrivateAttr(default=None)
    _work_phase: str = PrivateAttr(default='search')


def load_settings(path, **runtime):
    """Combine the packaged latency configuration with run-specific model and database values."""
    return Settings(**json.loads(Path(path).read_text(encoding='utf-8'))['latency'], **runtime)
