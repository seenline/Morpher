"""Validate transaction dependencies and business rules."""
from __future__ import annotations

from collections import defaultdict, deque

import sqlglot
from sqlglot import exp

from Generation.tools.models import GeneratedTransaction, SchemaGraph, TransactionCase


def _column_index(schema: SchemaGraph):
    return {
        f"{column.table.lower()}.{column.name.lower()}": column
        for column in schema.columns
    }


def _table_name(column_name: str) -> str:
    return column_name.split(".", 1)[0].lower()


def _relation_graph(case: TransactionCase, schema: SchemaGraph) -> tuple[dict[str, set[str]], list[str]]:
    """Build a graph from validated case relation edges.

    Explicit foreign-key edges are checked against the schema.  Logical edges
    are accepted as case hypotheses, but their endpoints must be selected and
    readable; the LLM semantic judge remains responsible for deciding whether
    a logical relationship is business-valid.
    """
    selected = {item.lower() for item in case.columns}
    selected_tables = {item.lower() for item in case.tables}
    metadata = _column_index(schema)
    graph: dict[str, set[str]] = defaultdict(set)
    violations: list[str] = []
    for edge in case.relation_edges:
        source = str(edge.get("from", "")).lower()
        target = str(edge.get("to", "")).lower()
        edge_type = str(edge.get("type", "")).lower()
        if source not in selected or target not in selected:
            violations.append(f"relation edge {source}->{target} uses an unselected column")
            continue
        if source not in metadata or target not in metadata:
            violations.append(f"relation edge {source}->{target} uses an unknown column")
            continue
        source_table = _table_name(source)
        target_table = _table_name(target)
        if source_table not in selected_tables or target_table not in selected_tables:
            violations.append(f"relation edge {source}->{target} leaves the selected tables")
            continue
        if source_table == target_table:
            violations.append(f"relation edge {source}->{target} does not connect two tables")
            continue
        if edge_type == "foreign_key":
            expected = metadata[source].foreign_key_to
            expected_name = f"{target_table}.{target.split('.', 1)[1]}"
            if (expected or "").lower() != expected_name:
                violations.append(
                    f"foreign-key edge {source}->{target} disagrees with the schema"
                )
                continue
        if source not in {item.lower() for item in case.read_columns} \
                or target not in {item.lower() for item in case.read_columns}:
            violations.append(f"relation edge {source}->{target} is not readable by the case")
            continue
        graph[source_table].add(target_table)
        graph[target_table].add(source_table)
    return graph, violations


def _schema_foreign_key_groups(schema: SchemaGraph) -> dict[tuple[str, str, str], list[tuple[str, str]]]:
    """Group column-level metadata into table-level FK paths.

    The schema model stores one ``foreign_key_to`` value per column.  A
    composite constraint therefore has to be reconstructed by grouping its
    column pairs by source and target table.  Keeping this reconstruction in
    the deterministic checker prevents an LLM from describing a plausible
    single-column edge while omitting the remaining columns of the key.
    """
    groups: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
    for column in schema.columns:
        target = (column.foreign_key_to or "").strip().lower()
        if not target or "." not in target:
            continue
        source = f"{column.table.lower()}.{column.name.lower()}"
        target_table, target_name = target.split(".", 1)
        groups[(column.table.lower(), target_table, column.foreign_key_group or "legacy")].append(
            (source, f"{target_table}.{target_name}")
        )
    return groups


def _schema_fk_closure_violations(
    case: TransactionCase,
    schema: SchemaGraph,
    selected: set[str],
    read_columns: set[str],
    selected_tables: set[str],
) -> list[str]:
    """Require complete, readable FK paths whenever selected tables use one.

    If no schema FK connects the selected tables, the existing logical-edge
    contract remains the fallback for schemas whose business relationships
    are not represented as database constraints.  If at least one FK path is
    available, however, the selected table set must be connected by complete
    FK groups; partial composite keys are rejected before SQL generation.
    """
    groups = _schema_foreign_key_groups(schema)
    potential = [
        (key, pairs)
        for key, pairs in groups.items()
        if key[0] in selected_tables and key[1] in selected_tables
    ]
    if not potential:
        return []

    violations: list[str] = []
    graph: dict[str, set[str]] = defaultdict(set)
    for (source_table, target_table, _group), pairs in potential:
        missing = sorted(
            {
                endpoint
                for pair in pairs
                for endpoint in pair
                if endpoint not in selected or endpoint not in read_columns
            }
        )
        if missing:
            violations.append(
                "selected tables require a complete readable foreign-key closure "
                f"for {source_table}->{target_table}; missing {missing}"
            )
            continue
        graph[source_table].add(target_table)
        graph[target_table].add(source_table)

    start = next(iter(selected_tables), None)
    visited: set[str] = set()
    if start is not None:
        queue = deque([start])
        while queue:
            table = queue.popleft()
            if table in visited:
                continue
            visited.add(table)
            queue.extend(graph.get(table, set()) - visited)
    disconnected = sorted(selected_tables - visited)
    if disconnected:
        violations.append(
            "selected tables are not connected by complete readable schema "
            f"foreign-key paths: {disconnected}"
        )
    return violations if disconnected else []


def business_closure_violations(case: TransactionCase, schema: SchemaGraph) -> list[str]:
    """Return deterministic, schema-level business-closure violations.

    This deliberately does not contain TPC-C-specific business templates.  It
    verifies generic prerequisites that every meaningful read/update case must
    satisfy; the LLM semantic judge still decides whether the resulting
    business intent is coherent.
    """
    metadata = _column_index(schema)
    selected = {item.lower() for item in case.columns}
    read_columns = {item.lower() for item in case.read_columns}
    write_columns = {item.lower() for item in (case.write_columns or case.update_columns)}
    violations: list[str] = []

    contract = case.business_closure
    if contract is None:
        violations.append("case is missing an LLM-generated business-closure contract")
    else:
        contract_keys = {item.lower() for item in contract.root_keys}
        contract_sources = {item.lower() for item in contract.source_columns}
        contract_writes = {item.lower() for item in contract.write_targets}
        known = set(metadata)
        for label, values in (
            ("root_keys", contract_keys),
            ("source_columns", contract_sources),
            ("write_targets", contract_writes),
        ):
            unknown = sorted(values - known)
            outside_shape = sorted(values - selected)
            if unknown:
                violations.append(f"business contract {label} contains unknown columns {unknown}")
            if outside_shape:
                violations.append(f"business contract {label} leaves the selected shape: {outside_shape}")
        if not contract_keys & read_columns:
            violations.append("business contract root_keys are not readable by the case")
        if not contract_sources <= read_columns:
            violations.append(
                "business contract source_columns must be a subset of read_columns: "
                + str(sorted(contract_sources - read_columns))
            )
        if not write_columns <= contract_writes:
            violations.append(
                "business contract write_targets omit declared write_columns: "
                + str(sorted(write_columns - contract_writes))
            )
        if not contract.invariants:
            violations.append("business contract must state at least one invariant")
        if contract.lifecycle_before.strip().lower() == contract.lifecycle_after.strip().lower():
            violations.append("business contract lifecycle_before and lifecycle_after must differ")

    for table in case.tables:
        table_name = table.lower()
        table_columns = [column for column in schema.columns if column.table.lower() == table_name]
        primary_key = {
            f"{column.table.lower()}.{column.name.lower()}"
            for column in table_columns
            if column.is_primary_key
        }
        table_writes = {item for item in write_columns if _table_name(item) == table_name}
        if table_writes and primary_key:
            missing_key = sorted(primary_key - selected)
            unread_key = sorted(primary_key - read_columns)
            if missing_key:
                violations.append(f"write table {table_name} is missing primary-key columns {missing_key}")
            if unread_key:
                violations.append(f"write table {table_name} does not read primary-key columns {unread_key}")

    non_key_read = {
        item for item in read_columns
        if item in metadata and not metadata[item].is_primary_key and not metadata[item].foreign_key_to
    }
    if write_columns and not non_key_read:
        violations.append("write columns have no non-key source value in read_columns")

    selected_tables = {item.lower() for item in case.tables}
    violations.extend(
        _schema_fk_closure_violations(
            case,
            schema,
            selected,
            read_columns,
            selected_tables,
        )
    )
    for table in sorted({_table_name(item) for item in write_columns}):
        own_source = any(_table_name(item) == table for item in non_key_read)
        related_source = any(_table_name(item) != table for item in non_key_read)
        if not own_source and not related_source:
            violations.append(f"write table {table} has no readable source value")

    graph, edge_violations = _relation_graph(case, schema)
    violations.extend(edge_violations)
    if len(selected_tables) > 1:
        start = next(iter(selected_tables), None)
        visited: set[str] = set()
        if start is not None:
            queue = deque([start])
            while queue:
                table = queue.popleft()
                if table in visited:
                    continue
                visited.add(table)
                queue.extend(graph.get(table, set()) - visited)
        disconnected = sorted(selected_tables - visited)
        if disconnected:
            violations.append(f"selected tables are not connected by readable relation edges: {disconnected}")

    return violations


def transaction_contract_violations(
    transaction: GeneratedTransaction,
    case: TransactionCase,
    schema: SchemaGraph,
) -> list[str]:
    """Validate generated SQL metadata against the dynamic case contract.

    This is deliberately generic: it does not prescribe a TPC-C operation.
    It prevents the SQL model from silently changing the LLM-selected read /
    write assignment or referencing decorative/out-of-contract objects.
    """

    violations: list[str] = shared_update_range_errors(transaction, case, schema)
    selected_tables = {item.lower() for item in case.tables}
    selected_columns = {item.lower() for item in case.columns}
    read_columns = {item.lower() for item in case.read_columns}
    write_columns = {item.lower() for item in (case.write_columns or case.update_columns)}
    if transaction.business_closure is None:
        violations.append("generated transaction is missing the case business-closure contract")
    elif case.business_closure is not None and transaction.business_closure.model_dump() != case.business_closure.model_dump():
        violations.append("generated transaction changed the business-closure contract")
    for index, statement in enumerate(transaction.statements):
        statement_tables = {item.lower().removeprefix(f"{(schema.schema_name or '').lower()}.") for item in statement.tables}
        statement_columns = {item.lower().removeprefix(f"{(schema.schema_name or '').lower()}.") for item in statement.columns}
        statement_reads = {item.lower().removeprefix(f"{(schema.schema_name or '').lower()}.") for item in statement.read_columns}
        statement_writes = {item.lower().removeprefix(f"{(schema.schema_name or '').lower()}.") for item in statement.write_columns}
        if not statement_tables <= selected_tables:
            violations.append(f"statement {index} references tables outside the case")
        if not statement_columns <= selected_columns:
            violations.append(f"statement {index} references columns outside the case")
        if not statement_reads <= read_columns:
            violations.append(f"statement {index} reads columns outside case.read_columns")
        if statement.kind == "UPDATE" and not statement_writes <= write_columns:
            violations.append(f"statement {index} writes columns outside case.write_columns")
        if statement.kind == "UPDATE" and not statement_reads:
            violations.append(f"UPDATE statement {index} has no declared source/current-value reads")
        if statement.kind == "SELECT" and not statement_reads:
            violations.append(f"SELECT statement {index} has no declared read columns")
    if not any(statement.kind == "SELECT" for statement in transaction.statements):
        violations.append("transaction must contain at least one SELECT")
    if not any(statement.kind == "UPDATE" for statement in transaction.statements):
        violations.append("transaction must contain at least one UPDATE")
    return violations


def shared_update_range_errors(transaction, case, schema):
    if case.business_closure is None or not case.scope_plan:
        return []
    links = {}
    for column in schema.columns:
        if column.foreign_key_to:
            left, right = f"{column.table}.{column.name}".lower(), column.foreign_key_to.lower()
            links.setdefault(left, set()).add(right)
            links.setdefault(right, set()).add(left)
    protected = {str(x.get("column", "")).lower() for x in case.scope_plan}
    components = {}
    for key in protected:
        reached, pending = {key}, [key]
        while pending:
            for neighbor in links.get(pending.pop(), ()):
                if neighbor not in reached:
                    reached.add(neighbor)
                    pending.append(neighbor)
        representative = min(reached)
        components.update({key: representative for key in reached})
    by_family = {}
    for index, statement in enumerate(transaction.statements):
        if statement.kind != "UPDATE":
            continue
        try:
            root = sqlglot.parse_one(statement.sql, read="postgres")
        except sqlglot.errors.ParseError:
            continue
        spans = {}
        for between in root.find_all(exp.Between):
            if not isinstance(between.this, exp.Column):
                continue
            ancestor = between.parent
            conditional = False
            while ancestor is not None and not isinstance(ancestor, (exp.Select, exp.Update)):
                if isinstance(ancestor, (exp.Or, exp.Not, exp.Case)):
                    break
                if isinstance(ancestor, exp.Where):
                    conditional = True
                    break
                ancestor = ancestor.parent
            if not conditional:
                continue
            low, high = between.args.get("low"), between.args.get("high")
            if not all(isinstance(x, exp.Literal) and not x.is_string for x in (low, high)):
                continue
            col = between.this
            scope = col.find_ancestor(exp.Select, exp.Update)
            physical = None
            while scope is not None:
                direct = [t for t in scope.find_all(exp.Table)
                          if t.find_ancestor(exp.Select, exp.Update) is scope]
                matches = [t.name.lower() for t in direct
                           if (t.alias_or_name.lower() == col.table.lower() if col.table else
                               any(c.table.lower() == t.name.lower() and c.name.lower() == col.name.lower()
                                   for c in schema.columns))]
                if len(set(matches)) == 1:
                    physical = matches[0]
                    break
                scope = scope.find_ancestor(exp.Select, exp.Update)
            family = components.get(f"{physical}.{col.name.lower()}")
            if family:
                lo, hi = float(low.this), float(high.this)
                previous = spans.get(family, (lo, hi))
                spans[family] = (max(previous[0], lo), min(previous[1], hi))
        for family, span in spans.items():
            by_family.setdefault(family, []).append((index, span))
    return [f"shared UPDATE population has inconsistent explicit ranges for {family}: {values}"
            for family, values in by_family.items() if len({span for _, span in values}) > 1]


def _physical_tables(root: exp.Expression, schema_name: str) -> set[str]:
    cte_names = {item.alias_or_name.lower() for item in root.find_all(exp.CTE)}
    result: set[str] = set()
    for table in root.find_all(exp.Table):
        name = table.name.lower()
        if name in cte_names:
            continue
        if (table.db or "").lower() == schema_name.lower():
            result.add(name)
    return result


def transaction_closure_violations(
    transaction: GeneratedTransaction,
    schema: SchemaGraph,
) -> list[str]:
    """Apply conservative, deterministic semantic-closure checks.

    This is intentionally narrower than an LLM business judgement.  It only
    rejects clear defects: an UPDATE with no data-bearing source expression,
    or a top-level SELECT over tables completely unrelated to every UPDATE.
    It does not attempt to prove a domain-specific business formula.
    """
    schema_name = schema.schema_name or "tpcc"
    parsed: list[tuple[str, exp.Expression, set[str]]] = []
    violations: list[str] = []
    for statement in transaction.statements:
        try:
            roots = sqlglot.parse(statement.sql, read="postgres")
        except sqlglot.errors.ParseError:
            continue
        if len(roots) != 1 or roots[0] is None:
            continue
        root = roots[0]
        parsed.append((statement.kind, root, _physical_tables(root, schema_name)))

    updates = [(root, tables) for kind, root, tables in parsed if kind == "UPDATE" and isinstance(root, exp.Update)]
    selects = [(root, tables) for kind, root, tables in parsed if kind == "SELECT" and isinstance(root, exp.Select)]
    if not updates:
        return violations

    update_tables = set().union(*(tables for _, tables in updates))
    data_driven_update_tables: set[str] = set()
    for root, tables in updates:
        target = root.this.name.lower() if isinstance(root.this, exp.Table) else ""
        source_tables = tables - {target}
        rhs_columns: list[exp.Column] = []
        for assignment in root.args.get("expressions", []) or []:
            if isinstance(assignment, exp.EQ):
                rhs_columns.extend(assignment.expression.find_all(exp.Column))
        if not rhs_columns and not source_tables and not root.args.get("where"):
            violations.append(
                "UPDATE has no source/current-value column or restrictive source predicate"
            )
        if source_tables:
            data_driven_update_tables.update(tables)
        elif not root.args.get("where"):
            violations.append(f"UPDATE {target or '<unknown>'} has no source table or restrictive WHERE clause")

    for _, tables in selects:
        if tables and update_tables and tables.isdisjoint(update_tables):
            violations.append(
                "top-level SELECT reads tables unrelated to every UPDATE source: "
                + ", ".join(sorted(tables))
            )

    if len(update_tables) > 1 and not data_driven_update_tables:
        violations.append("multi-table UPDATE set has no data-driven source relation")
    return violations
