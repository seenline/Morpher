"""Schema, history, transaction and candidate data models."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class HistoryTransaction(BaseModel):
    latency_sec: float = Field(gt=0)
    tables: int = Field(gt=0)
    columns: int = Field(gt=0)
    statement_read_ratio: float = Field(
        default=0.6, ge=0, le=1, validation_alias=AliasChoices("statement_read_ratio", "read_ratio")
    )
    transaction_id: str | None = None
    business_intent: str | None = None
    table_names: list[str] = Field(default_factory=list)
    column_names: list[str] = Field(default_factory=list)
    statement_counts: dict[str, int] = Field(default_factory=dict)
    sql_statements: list[dict[str, str]] = Field(default_factory=list)
    latency_samples_sec: list[float] = Field(default_factory=list)
    read_time_sec: float | None = None
    write_time_sec: float | None = None
    read_time_ratio: float | None = Field(default=None, ge=0, le=1)
    read_time_samples_sec: list[float] = Field(default_factory=list)
    write_time_samples_sec: list[float] = Field(default_factory=list)
    measured_at_utc: str | None = None
    database_profile: str | None = None
    dataset_row_counts: dict[str, int] = Field(default_factory=dict)
    measurement_method: str | None = None
    rollback: bool = True
    execution_profile: dict[str, Any] = Field(default_factory=dict)
    refresh_metadata: dict[str, Any] = Field(default_factory=dict)
    semantic_evaluation: dict[str, Any] = Field(default_factory=dict)
    business_closure: dict[str, Any] = Field(default_factory=dict)
    repair_metadata: dict[str, Any] = Field(default_factory=dict)
    execution_evidence: dict[str, Any] = Field(default_factory=dict)
    score: dict[str, Any] = Field(default_factory=dict)
    target_latency_sec: float | None = None
    target_read_time_ratio: float | None = Field(default=None, ge=0, le=1)


class Column(BaseModel):
    table: str
    name: str
    data_type: str = "unknown"
    ordinal: int
    is_primary_key: bool = False
    foreign_key_to: str | None = None
    foreign_key_group: str | None = None


class Table(BaseModel):
    name: str
    columns: list[Column]


class SchemaGraph(BaseModel):
    schema_name: str | None = None
    tables: list[Table]
    columns: list[Column]
    data_profile: dict[str, Any] = Field(default_factory=dict)


class BusinessClosureContract(BaseModel):
    """LLM-generated, candidate-specific business-closure contract.

    The fields are intentionally domain-neutral.  The LLM chooses the entity,
    state transition, keys, source values, writes, and invariants for the
    current schema/history context; Python only validates that the proposal is
    internally consistent with the selected physical columns.
    """

    business_entity: str = Field(min_length=1)
    lifecycle_before: str = Field(min_length=1)
    lifecycle_after: str = Field(min_length=1)
    root_keys: list[str] = Field(min_length=1)
    source_columns: list[str] = Field(min_length=1)
    write_targets: list[str] = Field(min_length=1)
    invariants: list[str] = Field(min_length=1)
    idempotency: Literal["required", "preferred", "not_applicable"] = "preferred"
    scope_rationale: str = Field(min_length=1)


class WorkloadControl(BaseModel):
    """A business justification, NOT a claim that a runtime multiplier exists."""
    side: Literal['read', 'write']
    mechanism: Literal['range', 'equivalent_rewrite', 'shared_scope']
    columns: list[str] = Field(min_length=1)
    business_purpose: str = Field(min_length=1)
    preserved_invariants: list[str] = Field(min_length=1)
    statement_indices: list[int] = Field(default_factory=list)
    independent_of_write_population: bool = False
    independent_of_read_population: bool = False


class TransactionCase(BaseModel):
    case_id: str
    shape_id: str = ""
    tables: list[str]
    columns: list[str]
    read_columns: list[str] = Field(default_factory=list)
    write_columns: list[str] = Field(default_factory=list)
    requested_read_time_ratio: float = Field(ge=0, le=1)
    target_latency_sec: float
    seed_columns: list[str]
    update_columns: list[str] = Field(default_factory=list)
    relation_edges: list[dict[str, str]] = Field(default_factory=list)
    business_closure: BusinessClosureContract | None = None
    scope_plan: list[dict[str, Any]] = Field(default_factory=list)
    workload_controls: list[WorkloadControl] = Field(default_factory=list)
    executable_controls: list[dict[str, Any]] = Field(default_factory=list)
    control_warnings: list[str] = Field(default_factory=list)


class CaseJudgement(BaseModel):
    meaningful: bool
    score: float = Field(ge=0, le=1)
    business_intent: str
    rejection_reason: str | None = None


class TransactionStatement(BaseModel):
    kind: Literal["SELECT", "UPDATE"]
    sql: str
    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    read_columns: list[str] = Field(default_factory=list)
    write_columns: list[str] = Field(default_factory=list)


class GeneratedTransaction(BaseModel):
    transaction_id: str
    case_id: str
    business_intent: str
    statements: list[TransactionStatement]
    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    business_closure: BusinessClosureContract | None = None


class SemanticEvaluation(BaseModel):
    semantic_strength_score: float = Field(ge=0, le=1)
    semantic_strength: Literal["weak", "medium", "strong"]
    explanation: str
    issues: list[str] = Field(default_factory=list)
    correctness_violations: list[str] = Field(default_factory=list)


class TransactionScore(BaseModel):
    latency_score: float = Field(ge=0, le=1)
    read_write_score: float = Field(ge=0, le=1)
    semantic_strength_score: float = Field(ge=0, le=1)
    overall_score: float = Field(ge=0, le=1)
    estimated_latency_sec: float | None = None
    measured_latency_sec: float | None = None
    target_read_time_ratio: float = Field(ge=0, le=1)
    actual_read_time_ratio: float | None = Field(default=None, ge=0, le=1)
    read_time_sec: float = Field(ge=0)
    write_time_sec: float = Field(ge=0)
    meets_read_write_requirement: bool
    semantic_strength: Literal["weak", "medium", "strong"]
    explanation: str


class ScoredTransaction(BaseModel):
    transaction: GeneratedTransaction
    score: TransactionScore
    execution_evidence: dict[str, Any] = Field(default_factory=dict)
    case_judgement: CaseJudgement | None = None
    semantic_evaluation: SemanticEvaluation | None = None


class RangeLocator(BaseModel):
    model_config = ConfigDict(extra='forbid')
    column: str
    statement_index: int = Field(ge=0)


class RangeAuthority(BaseModel):
    model_config = ConfigDict(extra='forbid')
    side: Literal['read', 'write']
    bindings: list[RangeLocator] = Field(min_length=1, max_length=8)
    business_purpose: str = Field(min_length=1)
    independence_reason: str = Field(min_length=1)
    preserved_invariants: list[str] = Field(min_length=1)


@dataclass
class BoundAxis:
    authority: RangeAuthority
    lower: float
    upper: float
    maximum: float
    step: float
    locators: list[dict]

    @property
    def width(self):
        return (self.upper - self.lower) / self.step + 1

    @property
    def max_width(self):
        return math.floor((self.maximum - self.lower) / self.step) + 1


class StructuralPermission(BaseModel):
    side: str
    operation: str
    business_reason: str = Field(min_length=1)
    target: str | None = None


class FocusedOperation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: str
    purpose: str
    sql: str


class FocusedProposal(BaseModel):
    model_config = ConfigDict(extra='forbid')
    structure_reason: str
    business_intent: str
    business_closure: BusinessClosureContract
    operations: list[FocusedOperation] = Field(min_length=2, max_length=4)
    range_authorities: list[RangeAuthority] = Field(min_length=2, max_length=2)
    structural_permissions: list[StructuralPermission] = Field(default_factory=list)
