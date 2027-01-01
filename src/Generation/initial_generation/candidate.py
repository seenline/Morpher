"""Validate model proposals and construct executable cases and transactions."""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

import sqlglot
from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp

from Generation.semantic_review.rules import (
    business_closure_violations,
    transaction_closure_violations,
    transaction_contract_violations,
)
from Generation.tools.config import skill_text
from Generation.tools.models import (
    CaseJudgement,
    GeneratedTransaction,
    HistoryTransaction,
    SchemaGraph,
    SemanticEvaluation,
    TransactionCase,
    WorkloadControl,
)
from Generation.range_tuning.ranges import _resolve_column
from Generation.semantic_review.sql import normalize_and_validate, validate_transaction


class CompactOperation(BaseModel):
    """Pre-SQL logical operation, aligned positionally with a SQL statement."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["SELECT", "UPDATE"]
    purpose: str = Field(min_length=1)
    read_columns: list[str] = Field(min_length=1)
    write_columns: list[str] = Field(default_factory=list)


class CompactReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_judgement: CaseJudgement
    semantic_evaluation: SemanticEvaluation


class CompactTransactionCase(TransactionCase):
    """Backward compatible case with pre-SQL operations and control evidence."""

    operations: list[CompactOperation] = Field(default_factory=list)
    control_assessment: dict[str, Any] = Field(default_factory=dict)
    proposal_normalizations: list[dict[str, Any]] = Field(default_factory=list)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _dump(value: Any) -> Any:
    return value.model_dump() if isinstance(value, BaseModel) else value


def _schema_context(schema: SchemaGraph, selected: set[str] | None = None) -> dict:
    columns = {}
    for column in schema.columns:
        key = f"{column.table}.{column.name}"
        if selected is not None and key.lower() not in selected:
            continue
        item = {"type": column.data_type}
        observed = (schema.data_profile or {}).get('columns', {}).get(key, {})
        item.update({k: observed[k] for k in ('sample_lower', 'sample_upper', 'null_fraction', 'n_distinct')
                     if observed.get(k) is not None})
        if column.is_primary_key:
            item["pk"] = True
        if column.foreign_key_to:
            item["fk"] = column.foreign_key_to
            if column.foreign_key_group:
                item["fk_group"] = column.foreign_key_group
        columns[key] = item
    return {"namespace": schema.schema_name or "tpcc", "columns": columns}


def _history_context(history: Sequence[HistoryTransaction], target: float) -> list[dict]:
    result = []
    for item in sorted(history, key=lambda x: abs(x.latency_sec - target))[:12]:
        row = {"latency_sec": item.latency_sec, "tables": item.tables,
               "columns": item.columns, "statement_read_ratio": item.statement_read_ratio}
        if item.read_time_ratio is not None:
            row["read_time_ratio"] = item.read_time_ratio
        row["statement_counts"] = {k: v for k, v in item.statement_counts.items()
                                   if k in {"SELECT", "UPDATE"} and isinstance(v, int) and v >= 0}
        result.append(row)
    return result


def _canonical_column(value: str) -> str:
    return ".".join(part.strip().strip('"').lower() for part in value.split(".")[-2:])


def _sql_signature(sql: str) -> str:
    try:
        roots = sqlglot.parse(sql, read="postgres")
        return ";".join(root.sql(dialect="postgres", normalize=True, comments=False)
                        for root in roots if root is not None)
    except (sqlglot.errors.SqlglotError, ValueError):
        return " ".join(sql.strip().split())


def _history_reuse_errors(case, transaction, history) -> list[str]:
    errors = []
    columns = {_canonical_column(x) for x in case.columns}
    sql = {_sql_signature(s.sql) for s in transaction.statements}
    for record in history:
        if record.column_names and columns == {_canonical_column(x) for x in record.column_names}:
            errors.append("historical complete table/column signature reuse is forbidden")
        if sql & {_sql_signature(s.get("sql", "")) for s in record.sql_statements if s.get("sql")}:
            errors.append("historical SQL statement reuse is forbidden")
    return list(dict.fromkeys(errors))


def _sql_guards(transaction, case, schema, relation_resolver=None) -> list[str]:
    errors, joined = [], set()
    for index, statement in enumerate(transaction.statements):
        roots = sqlglot.parse(statement.sql, read="postgres")
        if len(roots) != 1 or roots[0] is None:
            errors.append(f"statement {index}: expected one SQL statement")
            continue
        root = roots[0]
        if any(node is not root for node in root.find_all(exp.Update, exp.Insert, exp.Delete)):
            errors.append(f"statement {index}: nested data mutation is forbidden")
        if root.find(exp.Into) is not None:
            errors.append(f"statement {index}: SELECT INTO is forbidden")
        if root.find(exp.Placeholder, exp.Parameter) is not None:
            errors.append(f"statement {index}: unbound SQL placeholder")
        if any(t.catalog for t in root.find_all(exp.Table)):
            errors.append(f"statement {index}: cross-catalog table reference")
        if any(not isinstance(star.parent, exp.Count) for star in root.find_all(exp.Star)):
            errors.append(f"statement {index}: wildcard columns cannot prove exact coverage")
        if root.find(exp.Anonymous) is not None:
            errors.append(f"statement {index}: opaque function cannot be statically validated")
        for column in root.find_all(exp.Column):
            if column.table and _resolve_column(column, schema) is None:
                ctes = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
                derived = {s.alias_or_name.lower() for s in root.find_all(exp.Subquery)}
                derived.update(t.alias_or_name.lower() for t in root.find_all(exp.Table) if t.name.lower() in ctes)
                if column.table.lower() not in ctes | derived:
                    errors.append(f"statement {index}: unresolved column {column.sql()}")
        for equality in root.find_all(exp.EQ):
            if not isinstance(equality.this, exp.Column) or not isinstance(equality.expression, exp.Column):
                continue
            if equality.find_ancestor(exp.Where, exp.Join) is None:
                continue
            if equality.find_ancestor(exp.Or, exp.Not, exp.Case) is not None:
                continue
            resolve = relation_resolver or _resolve_column
            left = resolve(equality.this, schema)
            right = resolve(equality.expression, schema)
            if left and right:
                joined.add(frozenset((left, right)))
    for edge in case.relation_edges:
        if frozenset((edge.get("from", ""), edge.get("to", ""))) not in joined:
            errors.append(f"SQL does not implement declared relation edge {edge}")
    return errors





def build_compact_review_prompt(schema: SchemaGraph, case: TransactionCase,
                                transaction: GeneratedTransaction) -> str:
    """Independent semantic review, with no history or execution measurements.

    Review and rollback measurement may run concurrently after static gates.
    Never treat measurement success as semantic acceptance (or vice versa).
    Closure contracts are included in full, even for malformed repair inputs.
    """
    selected = {x.lower() for x in case.columns} | {x.lower() for x in transaction.columns}
    closure = case.business_closure.model_dump() if case.business_closure else None
    if case.business_closure:
        selected.update(case.business_closure.root_keys)
    context = {
        "schema": _schema_context(schema, selected),
        "case": {"case_id": case.case_id, "tables": case.tables, "columns": case.columns,
                 "read_columns": case.read_columns, "write_columns": case.write_columns,
                 "relation_edges": case.relation_edges, "business_closure": closure,
                 "operations": [_dump(x) for x in getattr(case, "operations", [])],
                 "scope_plan": case.scope_plan,
                 "workload_controls": [_dump(x) for x in case.workload_controls],
                 "control_warnings": case.control_warnings},
        "transaction": {"transaction_id": transaction.transaction_id, "case_id": transaction.case_id,
                        "business_intent": transaction.business_intent,
                        "statements": [{"kind": s.kind, "sql": s.sql,
                                        "read_columns": s.read_columns, "write_columns": s.write_columns}
                                       for s in transaction.statements]},
    }
    tx_closure = transaction.business_closure.model_dump() if transaction.business_closure else None
    if tx_closure != closure:
        context["transaction"]["business_closure"] = tx_closure
    return (
        skill_text('review/business', 'business_review')
        + _json(context)
    )


def supported_type(data_type):
    return any(k in data_type.lower() for k in ('int', 'serial', 'numeric', 'decimal', 'real', 'double', 'float', 'date', 'time'))


def prepare_case(proposal, schema, target, ratio, identifier, *, max_statements, resolve_join_lineage, preserve_sql=False):
    """Build the SQL/case pair and derive the declared columns and join identities."""
    tx = GeneratedTransaction(transaction_id=identifier, case_id=identifier,
        business_intent=proposal.business_intent, business_closure=proposal.business_closure,
        statements=[{'kind': o.kind, 'sql': o.sql} for o in proposal.operations])
    tx, changes = normalize_and_validate(tx, None, schema, max_statements)
    from Generation.range_tuning.ranges import (
        partition_aggregates_to_windows,
        resolve_projected_identity,
    )
    if resolve_join_lineage:
        from Generation.semantic_review.lineage import resolve_identity as resolve_projected_identity
    for index, statement in enumerate(tx.statements):
        if preserve_sql:
            continue
        statement.sql, rewrites = partition_aggregates_to_windows(statement.sql, schema)
        changes.extend({**r, 'statement_index': index} for r in rewrites)
    validate_transaction(tx, None, schema, max_statements)
    if {s.kind for s in tx.statements} != {'SELECT', 'UPDATE'}:
        raise ValueError('requires both SELECT and UPDATE')
    reads = sorted({c for s in tx.statements for c in s.read_columns})
    writes = sorted({c for s in tx.statements for c in s.write_columns})
    metadata = {f'{c.table}.{c.name}': c for c in schema.columns}
    touched_tables = {t for s in tx.statements for t in s.tables}
    contract = proposal.business_closure.model_copy(deep=True)
    for name in contract.root_keys + contract.source_columns + contract.write_targets:
        if name not in metadata or metadata[name].table not in touched_tables:
            raise ValueError(f'closure refers to an unknown/unrelated column: {name}')
    for table in {metadata[k].table for k in contract.root_keys}:
        keys = {k for k, c in metadata.items() if c.table == table and c.is_primary_key}
        if not keys <= set(contract.root_keys):
            raise ValueError(f'closure root identity for {table} is an incomplete composite key')
    if set(contract.source_columns) != set(reads):
        changes.append({'action': 'derive_actual_contract_sources_from_SQL',
                        'before': contract.source_columns, 'after': reads})
        contract.source_columns = reads
    tx.business_closure = contract
    edges = []
    for statement in tx.statements:
        root = sqlglot.parse_one(statement.sql, read='postgres')
        for eq in root.find_all(exp.EQ):
            if not isinstance(eq.this, exp.Column) or not isinstance(eq.expression, exp.Column):
                continue
            if eq.find_ancestor(exp.Where, exp.Join) is None or eq.find_ancestor(exp.Or, exp.Not, exp.Case):
                continue
            a, b = resolve_projected_identity(eq.this, schema), resolve_projected_identity(eq.expression, schema)
            if a and b and a.split('.')[0] != b.split('.')[0]:
                edge = {'from': a, 'to': b, 'type': 'logical'}
                if edge not in edges:
                    edges.append(edge)
    case = CompactTransactionCase(case_id=identifier, shape_id=identifier,
        tables=sorted({t for s in tx.statements for t in s.tables}), columns=sorted(set(reads)|set(writes)),
        read_columns=reads, write_columns=writes, update_columns=writes, seed_columns=writes,
        target_latency_sec=target, requested_read_time_ratio=ratio, relation_edges=edges,
        business_closure=contract,
        operations=[CompactOperation(kind=s.kind, purpose=o.purpose, read_columns=s.read_columns,
            write_columns=s.write_columns) for s, o in zip(tx.statements, proposal.operations)],
        proposal_normalizations=changes)
    closure_errors = [e for e in business_closure_violations(case, schema)
        if not (e.startswith('business contract root_keys leaves the selected shape:')
                or e == 'business contract root_keys are not readable by the case'
                or e.startswith('selected tables are not connected by complete readable schema foreign-key paths:')
                or (e.startswith('write table ') and
                    (' is missing primary-key columns ' in e or ' does not read primary-key columns ' in e)))]
    return case, tx, resolve_projected_identity, closure_errors


def business_errors(case, tx, schema, closure_errors):
    return (closure_errors + transaction_contract_violations(tx, case, schema)
            + transaction_closure_violations(tx, schema))


def validate_case(case, errors):
    if set(case.business_closure.write_targets) != set(case.write_columns):
        errors.append('closure write_targets must equal actual SQL write targets')
    if errors:
        raise ValueError('; '.join(dict.fromkeys(errors)))


def record_authority(case, authority, *, coupled=False):
    case.workload_controls.append(WorkloadControl(side=authority.side, mechanism='range',
            columns=sorted({b.column for b in authority.bindings}),
            statement_indices=sorted({b.statement_index for b in authority.bindings}),
            business_purpose=authority.business_purpose + ': ' + authority.independence_reason,
            preserved_invariants=authority.preserved_invariants,
            independent_of_write_population=authority.side == 'read' and not coupled,
            independent_of_read_population=authority.side == 'write' and not coupled))
