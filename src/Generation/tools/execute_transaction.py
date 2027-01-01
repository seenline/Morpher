"""Execute benchmark transactions, drain results and roll back each measurement."""
from contextlib import contextmanager
from threading import Timer
import psycopg
from psycopg.pq import TransactionStatus
import statistics
import time
from typing import Any

from psycopg import Connection, sql

from Generation.workflow.latency_policy import Settings
from Generation.tools.models import GeneratedTransaction, SchemaGraph, TransactionCase
from Generation.semantic_review.sql import TransactionValidationError, validate_transaction

from Generation.workflow.latency_budget import remaining, runtime
from Generation.tools.evidence import measurement_stability, physical_plan_signature


class TransactionExecutor:
    def __init__(self, connection: Connection[Any], settings: Settings) -> None:
        self.connection, self.settings = connection, settings
        self._control_domains = {}

    def load_control_bounds(self, case, schema):
        """Read only requested, schema-validated domains, grouped by table.

        This runs outside latency measurements. Cache per connection; never
        interpolate an LLM-provided identifier into SQL text.
        """
        if getattr(self.connection, 'backend', None) == 'mysql':
            from Generation.tools.client_timing import load_bounds
            return load_bounds(self, case, schema)
        from Generation.initial_generation.candidate import supported_type
        metadata = {f'{c.table}.{c.name}': c for c in schema.columns}
        keys = {e['column'] for e in case.scope_plan if e.get('adjustable') is True
                and e.get('column') in metadata and supported_type(metadata[e['column']].data_type)}
        groups = {}
        for key in sorted(keys - self._control_domains.keys()):
            groups.setdefault(metadata[key].table, []).append(key)
        for table, selected in groups.items():
            expressions = []
            for key in selected:
                col = sql.Identifier(metadata[key].name)
                expressions.extend((sql.SQL('min({})').format(col), sql.SQL('max({})').format(col)))
            query = sql.SQL('SELECT {} FROM {}').format(sql.SQL(', ').join(expressions),
                sql.Identifier(schema.schema_name or 'tpcc', table))
            try:
                with self.connection.transaction():
                    self.connection.execute("SET LOCAL statement_timeout = '10000ms'")
                    row = self.connection.execute(query).fetchone()
            finally:
                self.connection.rollback()
            for i, key in enumerate(selected):
                lo, hi = row[2*i:2*i+2]
                if lo is None or hi is None:
                    continue
                dtype = metadata[key].data_type.lower()
                encode = lambda x: x.isoformat() if hasattr(x, 'isoformat') else float(x)
                self._control_domains[key] = {'min': encode(lo), 'max': encode(hi), 'data_type': dtype,
                    'step': 86400 if dtype == 'date' else 1 if ('int' in dtype or 'serial' in dtype) else .000001,
                    'source': 'measured_min_max'}
        return {key: self._control_domains[key] for key in keys if key in self._control_domains}

    def measurement_environment(self):
        """Read statistics outside the timed transaction; never run maintenance.

        n_live/dead_tup are estimates, not proof of changed logical contents.
        This snapshot distinguishes instance state from the transaction's work.
        """
        if getattr(self.connection, 'backend', None) == 'mysql':
            from Generation.tools.client_timing import mysql_environment
            return mysql_environment(self)
        try:
            rows = self.connection.execute(
                'SELECT schemaname,relname,n_live_tup,n_dead_tup,n_mod_since_analyze,'
                'autovacuum_count,autoanalyze_count,last_autovacuum,last_autoanalyze,'
                'vacuum_count,analyze_count,last_vacuum,last_analyze '
                'FROM pg_stat_user_tables ORDER BY schemaname,relname').fetchall()
            names = ('schema','table','estimated_live_tuples','estimated_dead_tuples','modifications_since_analyze',
                     'autovacuum_count','autoanalyze_count','last_autovacuum','last_autoanalyze',
                     'vacuum_count','analyze_count','last_vacuum','last_analyze')
            instance = self.connection.execute(
                'SELECT current_database(), pg_postmaster_start_time()::text, '
                'inet_server_addr()::text, inet_server_port(), version()').fetchone()
            config = self.connection.execute(
                "SELECT name, setting FROM pg_settings WHERE name IN "
                "('work_mem','shared_buffers','effective_cache_size','random_page_cost',"
                "'seq_page_cost','enable_seqscan','enable_indexscan','enable_hashjoin','enable_nestloop') "
                "ORDER BY name").fetchall()
            return {'available': True, 'instance': list(instance), 'settings': dict(config),
                    'statistics_are_estimates': True, 'tables': [
                {name: value.isoformat() if hasattr(value, 'isoformat') else value for name, value in zip(names, row)} for row in rows]}
        except Exception as exc:
            return {'available': False, 'error_type': type(exc).__name__}
        finally:
            self.connection.rollback()

    def measure(self, transaction: GeneratedTransaction, case: TransactionCase | None, schema: SchemaGraph) -> dict:
        from Generation.tools.client_timing import measure_client
        return measure_client(self, transaction, case, schema)

    def estimate(self, transaction: GeneratedTransaction,
                 case: TransactionCase | None, schema: SchemaGraph) -> dict:
        """Get a cheap, non-executing PostgreSQL plan for candidate screening.

        This deliberately uses ``EXPLAIN (FORMAT JSON)`` without ANALYZE.  It
        does not mutate data and is normally orders of magnitude cheaper than
        executing every candidate.  The estimate is only a ranking signal;
        final candidates still use the real BEGIN/EXPLAIN ANALYZE measurement.
        """
        if getattr(self.connection, 'backend', None) == 'mysql':
            from Generation.tools.client_timing import estimate_mysql
            return estimate_mysql(self, transaction, case, schema)
        try:
            audit = validate_transaction(transaction, case, schema, self.settings.max_transaction_statements)
        except TransactionValidationError as exc:
            return {"status": "REJECTED", "error": str(exc)}
        plans: list[Any] = []
        kinds: list[str] = []
        statement_estimates: list[dict[str, Any]] = []
        started = time.perf_counter()
        conn = self.connection
        try:
            conn.execute("BEGIN")
            conn.execute(
                "SELECT set_config('statement_timeout', %s, true)",
                (f"{int(min(self.settings.statement_timeout_sec, 30.0) * 1000)}ms",),
            )
            for statement in transaction.statements:
                budget = runtime(self.settings)
                if budget is not None:
                    conn.execute("SELECT set_config('statement_timeout', %s, true)",
                                 (f"{max(1, int(min(30, budget.require())*1000))}ms",))
                raw = conn.execute(
                    f"EXPLAIN (FORMAT JSON) {statement.sql}"
                ).fetchone()[0]
                document = raw[0] if isinstance(raw, list) else raw
                plan = document.get("Plan", document) if isinstance(document, dict) else {}
                total_cost = float(plan.get("Total Cost", 0.0) or 0.0)
                plan_rows = float(plan.get("Plan Rows", 0.0) or 0.0)
                statement_estimates.append({
                    "kind": statement.kind,
                    "total_cost": total_cost,
                    "plan_rows": plan_rows,
                })
                plans.append(document)
                kinds.append(statement.kind)
            read_cost = sum(item["total_cost"] for item in statement_estimates if item["kind"] == "SELECT")
            write_cost = sum(item["total_cost"] for item in statement_estimates if item["kind"] == "UPDATE")
            total_cost = read_cost + write_cost
            return {
                "status": "SUCCESS",
                "planning_wall_sec": time.perf_counter() - started,
                "estimated_total_cost": total_cost,
                "estimated_read_cost": read_cost,
                "estimated_write_cost": write_cost,
                "estimated_read_time_ratio": read_cost / total_cost if total_cost else None,
                "estimated_rows_total": sum(item["plan_rows"] for item in statement_estimates),
                "statement_estimates": statement_estimates,
                "physical_plan_signature": physical_plan_signature(plans),
                "plans": plans,
                "audit": audit,
            }
        except Exception as exc:
            return {
                "status": "ERROR",
                "error": str(exc),
                "planning_wall_sec": time.perf_counter() - started,
                "audit": audit,
            }
        finally:
            conn.rollback()

    def measure_repeated(
        self,
        transaction: GeneratedTransaction,
        case: TransactionCase | None,
        schema: SchemaGraph,
        repetitions: int = 3,
        warmups: int | None = None,
        adaptive: bool = False,
    ) -> dict:
        """Measure a candidate repeatedly and return a median-based evidence record.

        Every repetition uses the existing rollback sandbox.  Median aggregation
        keeps one noisy PostgreSQL execution from deciding which branch wins.
        """
        requested_repetitions = max(1, repetitions)
        repetitions = requested_repetitions
        warmups = self.settings.measurement_warmups if warmups is None else max(0, warmups)
        warmup_latencies: list[float | None] = []
        promoted_probe = None
        for _ in range(warmups):
            if remaining(self.settings) < .01:
                return {"status": "BUDGET_EXHAUSTED", "rollback": True, "warmup_latencies_sec": warmup_latencies}
            warmup = self.measure(transaction, case, schema)
            warmup_latencies.append(warmup.get("latency_sec"))
            if warmup.get("status") != "SUCCESS":
                return {**warmup, "warmup_failed": True, "warmup_latencies_sec": warmup_latencies}
            if not adaptive and requested_repetitions == 1 and case is not None:
                useful = _annotate_work_quality(warmup)['work_quality']['effective_work']
                relative = float(warmup.get('latency_sec') or 0)/case.target_latency_sec
                if not useful or relative < .35 or relative > 1.5:
                    promoted_probe = warmup
                    warmups = len(warmup_latencies)-1
                    warmup_latencies.pop()
                    break
            if (not adaptive and requested_repetitions == 1 and case is not None
                    and float(warmup.get('latency_sec') or 0) > self.settings.extreme_probe_target_multiple*case.target_latency_sec):
                promoted_probe = warmup
                warmups = len(warmup_latencies)-1
                warmup_latencies.pop()
                break
        samples: list[dict] = []
        for _ in range(repetitions):
            if promoted_probe is None and (remaining(self.settings) < .01 or (samples and remaining(self.settings) < 1.1 * float(samples[-1].get("latency_sec", 0)))):
                if samples:
                    break
                return {"status": "BUDGET_EXHAUSTED", "rollback": True}
            evidence = promoted_probe if promoted_probe is not None else self.measure(transaction, case, schema)
            samples.append(evidence)
            if evidence.get("status") != "SUCCESS":
                return {
                    **evidence,
                    "requested_repetitions": requested_repetitions,
                    "effective_repetitions": len(samples),
                    "warmup_repetitions": warmups,
                    "warmup_latencies_sec": warmup_latencies,
                    "repetitions": len(samples),
                    "successful_repetitions": sum(item.get("status") == "SUCCESS" for item in samples),
                    "measurement_samples": samples,
                }
            if adaptive and len(samples) >= 2:
                times = [float(item["latency_sec"]) for item in samples]
                ratios_so_far = [float(item["actual_read_time_ratio"]) for item in samples
                                 if item.get("actual_read_time_ratio") is not None]
                stable = (max(times) - min(times)) / max(statistics.median(times), 1e-9) <= 0.10
                stable = stable and len(ratios_so_far) == len(samples) and max(ratios_so_far) - min(ratios_so_far) <= 0.02
                if case is not None:
                    flags = [(
                        abs(item["latency_sec"] / case.target_latency_sec - 1) <= self.settings.optimization_stop_latency_tolerance,
                        abs(item["actual_read_time_ratio"] - case.requested_read_time_ratio) <= self.settings.read_time_ratio_tolerance,
                    ) for item in samples if item.get("actual_read_time_ratio") is not None]
                    stable = stable and len(set(flags)) == 1
                if stable:
                    break

        def median(key: str) -> float | None:
            values = [float(item[key]) for item in samples if item.get(key) is not None]
            return statistics.median(values) if values else None

        ratios = [
            float(item["actual_read_time_ratio"])
            for item in samples
            if item.get("actual_read_time_ratio") is not None
        ]
        representative = min(samples, key=lambda item: abs(float(item["latency_sec"]) - median("latency_sec")))
        result = dict(representative)
        work_metric_names = (
            "actual_rows_total", "shared_blocks_total", "temp_blocks_total", "work_index"
        )
        median_work_metrics = {
            name: statistics.median(
                float((item.get("work_metrics") or {}).get(name, 0) or 0)
                for item in samples
            )
            for name in work_metric_names
        }
        result.update({
            "status": "SUCCESS",
            "requested_repetitions": requested_repetitions,
            "effective_repetitions": len(samples),
            "warmup_repetitions": warmups,
            "warmup_latencies_sec": warmup_latencies,
            "median_latency_sec": median("latency_sec"),
            "median_read_time_ratio": statistics.median(ratios) if ratios else None,
            "measurement_aggregation": "observed sample nearest median latency; paired read/write evidence",
            "latency_relative_spread": (max(item["latency_sec"] for item in samples) - min(item["latency_sec"] for item in samples)) / max(median("latency_sec"), 1e-9),
            "repetitions": len(samples),
            "successful_repetitions": len(samples),
            "validation_complete": len(samples) >= 2,
            "budget_limited": len(samples) < requested_repetitions and remaining(self.settings) < 1.1 * float(samples[-1].get("latency_sec", 0)),
            "latency_samples_sec": [item.get("latency_sec") for item in samples],
            "read_execution_samples_sec": [item.get("read_execution_sec") for item in samples],
            "write_execution_samples_sec": [item.get("write_execution_sec") for item in samples],
            "read_time_ratio_samples": [item.get("actual_read_time_ratio") for item in samples],
            "median_work_metrics": median_work_metrics,
            "measurement_samples": samples,
            "measurement_stability": measurement_stability(samples),
        })
        if promoted_probe is not None:
            result.update(warmup_promoted_to_probe=True,
                probe_reason='completed warmup far exceeds target; reuse as unverified search evidence, not final validation',
                validation_complete=False)
        return result

    @staticmethod
    def _actual_rows(plan: Any) -> int | None:
        """Return the largest observed row count in an EXPLAIN JSON plan.

        PostgreSQL's top-level ModifyTable node can report zero even when its
        child scan found rows.  Looking through the complete plan therefore
        gives a useful, conservative "did this statement hit data?" signal
        without changing the transaction SQL or committing its writes.
        """
        values: list[int] = []

        def visit(node: Any) -> None:
            if not isinstance(node, dict):
                return
            actual = node.get("Actual Rows")
            loops = node.get("Actual Loops", 1)
            if isinstance(actual, (int, float)) and isinstance(loops, (int, float)):
                values.append(max(0, int(actual * max(loops, 1))))
            for child in node.get("Plans", []) or []:
                visit(child)

        if isinstance(plan, dict):
            visit(plan.get("Plan", plan))
        return max(values) if values else None

    @classmethod
    def _statement_row_evidence(cls, plans: list[Any]) -> list[int | None]:
        return [cls._actual_rows(plan) for plan in plans]

    @classmethod
    def _update_input_rows(cls, plan: Any) -> int | None:
        """Rows delivered to ModifyTable, not the largest unrelated inner scan.

        This is a target-input proxy, not a claim to count committed updates.
        PostgreSQL reports zero top-level rows for UPDATE without RETURNING.
        """
        if not isinstance(plan, dict):
            return None
        root = plan.get("Plan", plan)
        if root.get("Node Type") != "ModifyTable" or root.get("Operation") not in (None, "Update"):
            return None
        inputs = [child for child in root.get("Plans", [])
                  if child.get("Parent Relationship") not in {"InitPlan", "SubPlan"}]
        values = [cls._returned_rows(child) for child in inputs]
        return sum(values) if values and all(v is not None for v in values) else None

    @staticmethod
    def _returned_rows(plan: Any) -> int | None:
        """Return rows emitted by the top-level PostgreSQL plan node."""
        if not isinstance(plan, dict):
            return None
        root = plan.get("Plan", plan)
        if not isinstance(root, dict):
            return None
        rows = root.get("Actual Rows")
        loops = root.get("Actual Loops", 1)
        if isinstance(rows, (int, float)) and isinstance(loops, (int, float)):
            return max(0, int(rows * max(loops, 1)))
        return None

    @classmethod
    def _evidence(cls, status: str, wall_latency: float, kinds: list[str], latencies: list[float],
                  plans: list[Any], audit: dict | None = None, error: str | None = None) -> dict:
        read_time = sum(value for kind, value in zip(kinds, latencies) if kind == "SELECT")
        write_time = sum(value for kind, value in zip(kinds, latencies) if kind == "UPDATE")
        measured_time = read_time + write_time
        evidence = {
            "status": status,
            "latency_sec": wall_latency,
            "statement_execution_sum_sec": measured_time,
            "statement_latencies_sec": latencies,
            "statement_kinds": kinds,
            "statement_actual_rows": cls._statement_row_evidence(plans),
            "statement_returned_rows": [cls._returned_rows(plan) for plan in plans],
            "statement_write_input_rows": [cls._update_input_rows(plan) if kind == "UPDATE" else None
                                           for kind, plan in zip(kinds, plans)],
            "statement_work_metrics": [cls._work_metrics([plan]) for plan in plans],
            "read_execution_sec": read_time,
            "write_execution_sec": write_time,
            "actual_read_time_ratio": read_time / measured_time if measured_time > 0 else None,
            "work_metrics": cls._work_metrics(plans),
            "plans": plans,
            "rollback": True,
            "latency_definition": "client wall-clock from BEGIN through final statement; rollback excluded",
            "read_write_time_definition": (
                "sum of PostgreSQL EXPLAIN ANALYZE Execution Time for SELECT divided by total "
                "SELECT+UPDATE Execution Time; client/transaction setup overhead excluded"
            ),
        }
        if audit is not None:
            evidence["audit"] = audit
        if error is not None:
            evidence["error"] = error
        return evidence

    @classmethod
    def _work_metrics(cls, plans: list[Any]) -> dict[str, int | float]:
        """Summarize physical work so a syntactic no-op cannot win feedback."""
        actual_rows = 0
        shared_blocks = 0
        temp_blocks = 0

        def visit(node: Any) -> None:
            nonlocal actual_rows, shared_blocks, temp_blocks
            if not isinstance(node, dict):
                return
            rows = node.get("Actual Rows")
            loops = node.get("Actual Loops", 1)
            if isinstance(rows, (int, float)) and isinstance(loops, (int, float)):
                actual_rows += max(0, int(rows * max(loops, 1)))
            for key in ("Shared Hit Blocks", "Shared Read Blocks"):
                value = node.get(key)
                if isinstance(value, (int, float)):
                    shared_blocks += max(0, int(value))
            for key in ("Temp Read Blocks", "Temp Written Blocks"):
                value = node.get(key)
                if isinstance(value, (int, float)):
                    temp_blocks += max(0, int(value))
            for child in node.get("Plans", []) or []:
                visit(child)

        for plan in plans:
            if isinstance(plan, dict):
                visit(plan.get("Plan", plan))
        work_index = float(actual_rows + 32 * shared_blocks + 128 * temp_blocks)
        return {
            "actual_rows_total": actual_rows,
            "shared_blocks_total": shared_blocks,
            "temp_blocks_total": temp_blocks,
            "work_index": max(1.0, work_index),
        }


def _annotate_work_quality(evidence: dict) -> dict:
    """Attach target-independent validity information to measured evidence.

    A generated transaction can be syntactically valid, use many tables, and
    still do almost no database work because its predicates match no rows.
    Such a candidate must not win merely because an LLM judged its business
    story to be coherent.  This check uses only measured execution evidence;
    it does not depend on a particular latency target or dataset scale.

    The candidate remains in the archive as a fallback, but is ranked behind
    candidates with observable business work.  That preserves robustness for
    genuinely sparse workloads while preventing accidental zero-hit winners.
    """
    annotated = dict(evidence or {})
    if annotated.get("status") != "SUCCESS":
        annotated["work_quality"] = {
            "effective_work": False,
            "reason": "measurement did not succeed",
        }
        return annotated

    kinds = [str(item).upper() for item in (annotated.get("statement_kinds") or [])]
    rows = list(annotated.get("statement_actual_rows") or [])
    normalized_rows = [max(0.0, float(item or 0.0)) for item in rows]
    if len(normalized_rows) < len(kinds):
        normalized_rows.extend([0.0] * (len(kinds) - len(normalized_rows)))
    read_rows = sum(
        normalized_rows[index]
        for index, kind in enumerate(kinds)
        if kind == "SELECT"
    )
    write_rows = sum(
        normalized_rows[index]
        for index, kind in enumerate(kinds)
        if kind == "UPDATE"
    )
    nonzero_statements = sum(item > 0 for item in normalized_rows[:len(kinds)])
    read_count = sum(kind == "SELECT" for kind in kinds)
    write_count = sum(kind == "UPDATE" for kind in kinds)

    no_effective_business_match = (
        read_count > 0
        and read_rows <= 0
        and write_rows <= max(1.0, 0.10 * max(1, write_count))
    )
    write_inputs = annotated.get("statement_write_input_rows") or []
    if not write_inputs and annotated.get("plans"):
        write_inputs = [TransactionExecutor._update_input_rows(plan) if kind == "UPDATE" else None
                        for kind, plan in zip(kinds, annotated["plans"])]
    known_write_inputs = [write_inputs[i] for i, kind in enumerate(kinds)
                          if kind == "UPDATE" and i < len(write_inputs) and write_inputs[i] is not None]
    write_inputs_empty = bool(write_count and len(known_write_inputs) == write_count
                              and sum(known_write_inputs) == 0)
    if not known_write_inputs and len(rows) == len(kinds) and write_count:
        write_inputs_empty = write_rows == 0
    no_observable_work = bool(kinds) and nonzero_statements == 0
    effective = not (no_effective_business_match or no_observable_work or write_inputs_empty)
    if no_observable_work:
        reason = "all statements produced zero actual rows"
    elif no_effective_business_match:
        reason = (
            "all SELECT statements produced zero actual rows and the UPDATE side "
            "changed at most one row"
        )
    else:
        reason = "measured row-producing work is present"
    if write_inputs_empty:
        reason = "UPDATE target input is empty; read scans alone do not establish mixed business work"
    annotated["work_quality"] = {
        "effective_work": effective,
        "reason": reason,
        "read_actual_rows": read_rows,
        "write_actual_rows": write_rows,
        "nonzero_statement_count": nonzero_statements,
        "select_statement_count": read_count,
        "update_statement_count": write_count,
        "write_input_rows": sum(known_write_inputs) if len(known_write_inputs) == write_count and write_count else None,
        "empty_write_input": write_inputs_empty,
    }
    return annotated


FETCH_ROWS = 4096

@contextmanager
def full_fetch_deadline(connection, seconds):
    """Enforce one statement deadline across execution and all FETCH calls."""
    state={'expired':False,'cancel_error':None}
    def cancel():
        state['expired']=True
        try:
            connection.cancel_safe(timeout=2)
        except Exception as exc:
            state['cancel_error']=type(exc).__name__
    timer=Timer(max(.001,seconds),cancel)
    timer.daemon=True
    timer.start()
    try:
        try:
            yield state
        except Exception as exc:
            if state['expired']:
                raise TimeoutError('statement execution/full-fetch deadline exceeded') from exc
            raise
    finally:
        timer.cancel()
        timer.join()
    if state['expired']:
        raise TimeoutError('statement execution/full-fetch deadline exceeded')


def in_transaction(conn, backend):
    if backend == 'mysql':
        from pymysql.constants.SERVER_STATUS import SERVER_STATUS_IN_TRANS
        return bool(conn.raw.server_status & SERVER_STATUS_IN_TRANS)
    return conn.info.transaction_status != TransactionStatus.IDLE


def replay_transaction(conn, backend, statements, kinds, read_cpu=None, timeout_sec=120.):
    is_mysql = backend == 'mysql'
    if read_cpu is not None:
        cpu_before = read_cpu()
    begin_ns = time.monotonic_ns()
    durations, rows = [], []
    try:
        if is_mysql:
            conn.raw.begin()
        else:
            conn.execute("BEGIN").close()
        for index, (statement, kind) in enumerate(zip(statements, kinds)):
            if is_mysql:
                from Generation.tools.mysql_sampling import mysql_cursor, mysql_deadline
                deadline = mysql_deadline(conn, timeout_sec)
                cursor = mysql_cursor(conn, kind)
            else:
                deadline = full_fetch_deadline(conn, timeout_sec)
                cursor = conn.cursor(name=f"resource_{index}") if kind == "SELECT" else conn.cursor()
            started = time.monotonic_ns()
            try:
                with deadline, cursor:
                    cursor.execute(statement)
                    if cursor.description:
                        returned = 0
                        while batch := cursor.fetchmany(FETCH_ROWS):
                            returned += len(batch)
                        rows.append(returned if kind == "SELECT" else cursor.rowcount)
                    else:
                        rows.append(cursor.rowcount)
            except (TimeoutError,psycopg.errors.QueryCanceled) as exc:
                exc.resource_statement_kind=kind
                exc.resource_statement_index=index
                raise
            durations.append(time.monotonic_ns() - started)
        statements_end_ns = time.monotonic_ns()
    finally:
        if not is_mysql or not conn.closed:
            conn.rollback()
    end_ns = time.monotonic_ns()
    cpu_delta = read_cpu() - cpu_before if read_cpu is not None else None
    if in_transaction(conn, backend) or any(count < 0 for count in rows):
        raise RuntimeError("Incomplete statement evidence or rollback")
    if not all(sum(count for count, actual in zip(rows, kinds) if actual == k) > 0 for k in ("SELECT", "UPDATE")):
        raise RuntimeError(f"No effective read/write work on this corpus; kinds={kinds}, actual_rows={rows}")
    if cpu_delta is not None and cpu_delta <= 0:
        raise RuntimeError("Connection task CPU counter did not advance")
    return {"begin_ns": begin_ns, "end_ns": end_ns, "statements_end_ns": statements_end_ns,
            "cpu_ns": cpu_delta, "statement_wall_ns": durations, "statement_rows": rows, "rollback": True}
