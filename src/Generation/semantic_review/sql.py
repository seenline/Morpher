from __future__ import annotations

import sqlglot
from sqlglot import exp

from Generation.semantic_review.rules import transaction_contract_violations
from Generation.tools.models import GeneratedTransaction, SchemaGraph, TransactionCase

_BLOCKED_FUNCTIONS = {
    "PG_SLEEP", "PG_SLEEP_FOR", "PG_SLEEP_UNTIL", "PG_ADVISORY_LOCK", "PG_ADVISORY_XACT_LOCK",
    "PG_TRY_ADVISORY_LOCK", "PG_TRY_ADVISORY_XACT_LOCK", "NEXTVAL", "SETVAL", "SET_CONFIG",
    "PG_READ_FILE", "PG_READ_BINARY_FILE", "PG_WRITE_FILE", "PG_LS_DIR", "PG_STAT_FILE",
    "LO_IMPORT", "LO_EXPORT", "DBLINK", "DBLINK_EXEC",
}


class TransactionValidationError(ValueError):
    pass


def validate_transaction(
    transaction: GeneratedTransaction,
    case: TransactionCase | None,
    schema: SchemaGraph,
    max_statements: int = 12,
) -> dict[str, object]:
    """Parse, constrain, and normalize every model-authored statement before execution.

    ``case=None`` is used by history enrichment. It removes the target shape and
    read/write target constraints, but keeps the schema and SQL safety checks.
    """
    unrestricted = case is None
    if not unrestricted and transaction.case_id != case.case_id:
        raise TransactionValidationError(f"transaction case_id {transaction.case_id} does not match {case.case_id}")
    minimum_statements = 1 if unrestricted else 2
    if not minimum_statements <= len(transaction.statements) <= max_statements:
        raise TransactionValidationError(
            f"transaction must contain between {minimum_statements} and {max_statements} statements"
        )
    actual_counts = {kind: sum(stmt.kind == kind for stmt in transaction.statements)
                     for kind in ("SELECT", "UPDATE")}
    if not unrestricted:
        assert case is not None
        if case.requested_read_time_ratio > 0 and not actual_counts["SELECT"]:
            raise TransactionValidationError("transaction has a positive read-time target but no SELECT")
        if case.requested_read_time_ratio < 1 and not actual_counts["UPDATE"]:
            raise TransactionValidationError("transaction has a positive write-time target but no UPDATE")

    table_columns = {table.name.lower(): {col.name.lower() for col in table.columns} for table in schema.tables}
    allowed_tables = (
        {table.name.lower() for table in schema.tables}
        if unrestricted
        else {name.lower() for name in case.tables}
    )
    schema_name = (schema.schema_name or "tpcc").lower()
    cte_names: set[str] = set()
    planned_update_columns = (
        {
            f"{column.table.lower()}.{column.name.lower()}"
            for column in schema.columns
            if not column.is_primary_key and not column.foreign_key_to
        }
        if unrestricted
        else {
            item.lower()
            for item in (case.write_columns or case.update_columns)
        }
    )
    updated_columns: set[str] = set()
    actual_read_columns: set[str] = set()
    actual_write_columns: set[str] = set()
    for statement in transaction.statements:
        try:
            roots = sqlglot.parse(statement.sql, read="postgres")
        except sqlglot.errors.ParseError as exc:
            raise TransactionValidationError(f"invalid SQL: {exc}") from exc
        if len(roots) != 1 or roots[0] is None:
            raise TransactionValidationError("each transaction statement must contain exactly one SQL statement")
        root = roots[0]
        if statement.kind == "SELECT" and not isinstance(root, exp.Select):
            raise TransactionValidationError("statement declared SELECT is not a SELECT query")
        if statement.kind == "UPDATE" and not isinstance(root, exp.Update):
            raise TransactionValidationError("statement declared UPDATE is not an UPDATE query")
        if isinstance(root, exp.Update) and root.args.get("where") is None:
            raise TransactionValidationError("UPDATE without WHERE is forbidden")

        ctes = {item.alias_or_name.lower() for item in root.find_all(exp.CTE)}
        cte_names.update(ctes)
        physical_tables: set[str] = set()
        alias_to_table: dict[str, str] = {}
        assignment_lhs_ids: set[int] = set()
        assignment_lhs_tables: dict[int, str] = {}
        statement_write_columns: set[str] = set()
        for table_node in root.find_all(exp.Table):
            name = table_node.name.lower()
            if name in ctes:
                continue
            db = (table_node.db or "").lower()
            if db != schema_name:
                raise TransactionValidationError(
                    f"table {table_node.sql(dialect='postgres')} must be explicitly qualified with {schema_name}"
                )
            if name not in table_columns:
                raise TransactionValidationError(f"unknown table {schema_name}.{name}")
            if name not in allowed_tables:
                raise TransactionValidationError(f"table {name} is outside the selected case")
            physical_tables.add(name)
            alias_to_table[table_node.alias_or_name.lower()] = name
            alias_to_table[name] = name
        if not physical_tables:
            raise TransactionValidationError("statement must read or update at least one physical case table")

        if isinstance(root, exp.Update):
            target_node = root.this
            target_name = target_node.name.lower() if isinstance(target_node, exp.Table) else ""
            target_alias = target_node.alias_or_name.lower() if isinstance(target_node, exp.Table) else ""
            target_table = alias_to_table.get(target_alias, alias_to_table.get(target_name, target_name))
            for assignment in root.args.get("expressions", []):
                lhs = assignment.this if isinstance(assignment, exp.EQ) else None
                if not isinstance(lhs, exp.Column):
                    raise TransactionValidationError("UPDATE assignments must target a simple column")
                resolved_table = alias_to_table.get(lhs.table.lower(), target_table)
                target_column = f"{resolved_table}.{lhs.name.lower()}"
                metadata = next((col for col in schema.columns
                                 if f"{col.table}.{col.name}".lower() == target_column), None)
                if metadata is None:
                    raise TransactionValidationError(f"unknown UPDATE target {target_column}")
                if metadata.is_primary_key or metadata.foreign_key_to:
                    raise TransactionValidationError(f"UPDATE of key column {target_column} is forbidden")
                if target_column not in planned_update_columns:
                    raise TransactionValidationError(f"UPDATE target {target_column} is outside case.update_columns")
                updated_columns.add(target_column)
                statement_write_columns.add(target_column)
                assignment_lhs_ids.add(id(lhs))
                assignment_lhs_tables[id(lhs)] = target_table

        for function in root.find_all(exp.Func):
            function_name = function.sql_name().upper()
            if isinstance(function, exp.Anonymous):
                function_name = function.name.upper()
            if function_name in _BLOCKED_FUNCTIONS:
                raise TransactionValidationError(f"unsafe function {function_name} is forbidden")

        select_aliases = {
            node.alias.lower() for node in root.find_all(exp.Alias) if node.alias
        }
        referenced_columns: set[str] = set()
        read_referenced_columns: set[str] = set()
        for column in root.find_all(exp.Column):
            name = column.name.lower()
            if id(column) in assignment_lhs_tables:
                referenced_columns.add(f'{assignment_lhs_tables[id(column)]}.{name}')
                continue
            if not name or name == "*" or (not column.table and name in select_aliases):
                continue
            qualifier = (column.table or "").lower()
            resolved_table = alias_to_table.get(qualifier)
            if resolved_table:
                if name not in table_columns[resolved_table]:
                    raise TransactionValidationError(f"unknown column {resolved_table}.{name}")
                referenced_columns.add(f"{resolved_table}.{name}")
                if id(column) not in assignment_lhs_ids:
                    read_referenced_columns.add(f"{resolved_table}.{name}")
                continue
            if name in select_aliases:
                continue
            if qualifier in ctes:
                if not any(name in columns for columns in table_columns.values()):
                    raise TransactionValidationError(f"unknown CTE column {qualifier}.{name}")
                continue
            matching_tables = [table for table in physical_tables if name in table_columns[table]]
            if not matching_tables:
                raise TransactionValidationError(f"unknown column {name}")
            if len(matching_tables) > 1:
                raise TransactionValidationError(f"ambiguous unqualified column {name}; qualify it with a table alias")
            referenced_columns.add(f"{matching_tables[0]}.{name}")
            if id(column) not in assignment_lhs_ids:
                read_referenced_columns.add(f"{matching_tables[0]}.{name}")

        statement.tables = sorted(physical_tables)
        statement.columns = sorted(referenced_columns)
        statement.read_columns = sorted(read_referenced_columns)
        statement.write_columns = sorted(statement_write_columns)
        actual_read_columns.update(read_referenced_columns)
        actual_write_columns.update(statement_write_columns)
    actual_tables = sorted({table for stmt in transaction.statements for table in stmt.tables})
    actual_columns = sorted({column for stmt in transaction.statements for column in stmt.columns})
    if not unrestricted:
        assert case is not None
        missing_tables = allowed_tables - set(actual_tables)
        if missing_tables:
            raise TransactionValidationError(f"selected case tables not covered: {sorted(missing_tables)}")
        case_columns = {item.lower() for item in case.columns}
        missing_columns = case_columns - set(actual_columns)
        if missing_columns:
            raise TransactionValidationError(f"selected case columns not covered: {sorted(missing_columns)}")
        extra_columns = set(actual_columns) - case_columns
        if extra_columns:
            raise TransactionValidationError(f"columns outside the exact selected case set: {sorted(extra_columns)}")
        missing_updates = planned_update_columns - updated_columns
        if missing_updates:
            raise TransactionValidationError(f"planned UPDATE columns not written: {sorted(missing_updates)}")
        if case.read_columns or case.write_columns:
            expected_read_columns = {item.lower() for item in case.read_columns}
            expected_write_columns = {
                item.lower() for item in (case.write_columns or case.update_columns)
            }
            missing_read_columns = expected_read_columns - actual_read_columns
            extra_read_columns = actual_read_columns - expected_read_columns
            missing_write_columns = expected_write_columns - actual_write_columns
            extra_write_columns = actual_write_columns - expected_write_columns
            if missing_read_columns or extra_read_columns:
                raise TransactionValidationError(
                    "read columns do not match case: "
                    f"missing={sorted(missing_read_columns)} extra={sorted(extra_read_columns)}"
                )
            if missing_write_columns or extra_write_columns:
                raise TransactionValidationError(
                    "write columns do not match case: "
                    f"missing={sorted(missing_write_columns)} extra={sorted(extra_write_columns)}"
                )
    transaction.tables = actual_tables
    transaction.columns = actual_columns
    return {
        "statement_counts": actual_counts,
        "tables": actual_tables,
        "columns": actual_columns,
        "read_columns": sorted(actual_read_columns),
        "write_columns": sorted(actual_write_columns),
        "column_count": len(actual_columns),
    }


def semantic_rejection(review, threshold):
    if review.correctness_violations:
        return 'business correctness: ' + '; '.join(review.correctness_violations)
    if review.semantic_strength_score < threshold:
        return f'score {review.semantic_strength_score:.3f} < {threshold:.3f}: ' + review.explanation
    return None


def _is_cte_reference(table):
    """Resolve lexical WITH visibility, including UPDATE subqueries and shadowing."""
    node = table
    while node.parent is not None:
        parent = node.parent
        clause = parent.args.get("with_")
        if clause is not None:
            visible = list(clause.expressions)
            ancestor = table.parent
            while ancestor is not None and ancestor is not parent:
                if any(ancestor is cte for cte in visible):
                    position = next(i for i, cte in enumerate(visible) if ancestor is cte)
                    visible = visible[:position + int(bool(clause.args.get("recursive")))]
                    break
                ancestor = ancestor.parent
            if any(cte.alias_or_name.lower() == table.name.lower() for cte in visible):
                return True
        node = parent
    return False


def normalize_and_validate(transaction, case, schema, max_statements):
    """Qualify known physical tables, respecting CTE scope, then validate SQL.

    Work on a copy: a failed normalization cannot partially mutate the caller.
    Explicit schema/catalog references are never silently redirected.
    """
    child = transaction.model_copy(deep=True)
    known = {table.name.lower() for table in schema.tables}
    namespace = schema.schema_name or "tpcc"
    changes = []
    for index, statement in enumerate(child.statements):
        roots = sqlglot.parse(statement.sql, read="postgres")
        if len(roots) != 1 or roots[0] is None:
            raise ValueError("each statement must contain exactly one SQL statement")
        root = roots[0]
        changed = False
        for table in root.find_all(exp.Table):
            is_target = isinstance(table.parent, exp.Update) and table.parent.this is table
            if ((is_target or not _is_cte_reference(table)) and table.name.lower() in known
                    and not table.db and not table.catalog):
                table.set("db", exp.to_identifier(namespace))
                changed = True
        if changed:
            statement.sql = root.sql(dialect="postgres")
            changes.append({"statement_index": index, "action": "qualify_known_physical_tables"})
    if case is not None:
        child.business_closure = case.business_closure
    validate_transaction(child, case, schema, max_statements)
    errors = transaction_contract_violations(child, case, schema) if case is not None else []
    if errors:
        raise ValueError("generated transaction violated case contract: " + "; ".join(errors))
    return child, changes
