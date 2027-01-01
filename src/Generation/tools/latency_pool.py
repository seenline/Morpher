"""Dynamic PostgreSQL measurement resource pool.

Each worker owns one independent PostgreSQL connection.  Measurement callers
submit work to the pool instead of selecting a database by branch id.  A FIFO
queue of available workers assigns the next waiting request to whichever
database becomes free first.
"""

from __future__ import annotations

import time
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field
from queue import Queue
from threading import Lock, Thread
from typing import Any
from urllib.parse import urlsplit

from Generation.workflow.latency_policy import Settings
from Generation.tools.database import Database, resolve_pool_dsns
from Generation.tools.models import GeneratedTransaction, SchemaGraph, TransactionCase

from Generation.workflow.latency_budget import concurrency_summary, ledger, remaining, runtime
from Generation.tools.evidence import transaction_sql_signature
from Generation.tools.execute_transaction import TransactionExecutor


@dataclass
class _DatabaseWorker:
    worker_id: str
    dsn: str
    database: Database
    executor: TransactionExecutor
    warmed_cases: set[str] = field(default_factory=set)
    warmed_shapes: dict[str, float] = field(default_factory=dict)


@dataclass
class _MeasurementRequest:
    sequence: int
    method: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    future: Future
    submitted_at: float
    work_ticket: str | None = None


class DatabaseMeasurementPool:
    """FIFO dynamic scheduler over independent PostgreSQL instances.

    Requests are placed on one shared FIFO queue.  Each database instance has
    one consumer thread and takes the next queued request as soon as it
    becomes idle.  Consequently a branch never owns a database: the next
    request is assigned to whichever instance finishes first.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dsns = resolve_pool_dsns(settings)
        if len({self._endpoint(dsn) for dsn in self.dsns}) != len(self.dsns):
            raise ValueError("measurement pool contains duplicate database DSNs")
        self._request_queue: Queue[_MeasurementRequest | None] = IdleAffinityQueue(self._idle_warmth_score)
        self._workers: list[_DatabaseWorker] = []
        self._worker_threads: list[Thread] = []
        self._planning_queue: Queue[_MeasurementRequest | None] = Queue()
        self._planning_workers: list[_DatabaseWorker] = []
        self._planning_threads: list[Thread] = []
        self._next_sequence = 1
        self._closed = False
        self._submit_lock = Lock()
        self._metrics_lock = Lock()
        self._request_metrics: list[dict] = []
        budget = runtime(settings)
        self._origin = budget.started if budget else time.perf_counter()
        for index, dsn in enumerate(self.dsns, start=1):
            worker_settings = settings.model_copy(update={"sandbox_dsn": dsn})
            database = Database(worker_settings)
            try:
                database.open()
                if database.connection is None:
                    raise RuntimeError(f"database worker db-{index} did not open")
            except BaseException:
                database.close()
                for opened in self._workers:
                    opened.database.close()
                raise
            worker = _DatabaseWorker(
                worker_id=f"db-{index}",
                dsn=dsn,
                database=database,
                executor=TransactionExecutor(database.connection, worker_settings),
            )
            self._workers.append(worker)
        for worker in self._workers:
            thread = Thread(
                target=self._worker_loop,
                args=(worker,),
                name=f"single-txn-{worker.worker_id}",
                daemon=True,
            )
            thread.start()
            self._worker_threads.append(thread)

    @property
    def size(self) -> int:
        return len(self._workers)

    def metadata(self) -> dict[str, Any]:
        with self._metrics_lock:
            requests = list(self._request_metrics)
        return {
            "scheduler": "fifo_measurement_request_queue",
            "pool_size": self.size,
            "workers": [
                {"worker_id": worker.worker_id, "endpoint": self._endpoint(worker.dsn)}
                for worker in self._workers
            ],
            "assignment": "the first idle database consumes the oldest queued measurement request",
            "branch_binding": "none",
            "idle_worker_preference": 'recent_same_shape_if_idle_never_wait_for_busy_worker',
            "independent_planning_connections": bool(self._planning_workers),
            "requests": requests,
            "concurrency": concurrency_summary(requests),
            "measurement_concurrency": concurrency_summary([r for r in requests if r['method'] == 'measure_repeated']),
        }

    @staticmethod
    def _endpoint(dsn: str) -> str:
        parsed = urlsplit(dsn)
        return f"{parsed.hostname}:{parsed.port}{parsed.path}"

    def _idle_warmth_score(self, request, worker):
        if request is None or request.method != 'measure_repeated' or len(request.args) < 2:
            return 0.
        prior = request.kwargs.get('_confirmation_prior')
        if (prior
                and prior.get('database_worker_id') == worker.worker_id):
            return float('inf')
        case_id = getattr(request.args[1], 'case_id', None)
        if case_id is None:
            return 0.
        from Generation.tools.evidence import sql_shape
        key = str(case_id) + ':' + sql_shape(request.args[0])
        stamp = worker.warmed_shapes.get(key)
        return stamp if stamp is not None and 0 <= time.perf_counter()-stamp <= self.settings.probe_warm_max_age_sec else 0.

    def _start_planners(self) -> None:
        """Called under the submission lock; EXPLAIN never borrows a timing connection."""
        if self._planning_workers:
            return
        opened = []
        try:
            for index, dsn in enumerate(self.dsns, 1):
                config = self.settings.model_copy(update={"sandbox_dsn": dsn})
                database = Database(config)
                opened.append(database)
                database.open()
                if database.connection is None:
                    raise RuntimeError("planning connection did not open")
                self._planning_workers.append(_DatabaseWorker(f"plan-{index}", dsn, database,
                    TransactionExecutor(database.connection, config)))
        except BaseException:
            for database in opened:
                database.close()
            self._planning_workers.clear()
            raise
        for worker in self._planning_workers:
            thread = Thread(target=self._worker_loop, args=(worker, self._planning_queue),
                            name=f"single-txn-{worker.worker_id}", daemon=True)
            thread.start()
            self._planning_threads.append(thread)

    def _worker_loop(self, worker: _DatabaseWorker, queue=None) -> None:
        queue = self._request_queue if queue is None else queue
        while True:
            request = queue.get_for(worker) if hasattr(queue, 'get_for') else queue.get()
            if request is None:
                queue.task_done()
                return
            work = ledger(self.settings)
            work_context = work.activate(request.work_ticket) if work and request.work_ticket else nullcontext()
            work_context.__enter__()
            started = time.perf_counter()
            try:
                if not request.future.set_running_or_notify_cancel():
                    continue
                started = time.perf_counter()
                if self.settings._search_stop is not None and self.settings._search_stop.is_set():
                    result = {'status': 'SUPERSEDED', 'rollback': True}
                elif remaining(self.settings) < .01:
                    result = {"status": "BUDGET_EXHAUSTED", "rollback": True}
                else:
                    kwargs = dict(request.kwargs)
                    confirmation_prior = kwargs.pop('_confirmation_prior', None)
                    confirmation_complete = kwargs.pop('_confirmation_require_complete', False)
                    worker.executor._measurement_load_mode = 'parallel_exploration'
                    capture = getattr(worker.executor, 'measurement_environment', None)
                    before_environment = capture() if callable(capture) and request.method == 'measure_repeated' else None
                    case = request.args[1] if request.method == 'measure_repeated' and len(request.args) > 1 else None
                    case_id = getattr(case, 'case_id', None)
                    shape = None
                    reusable_shape = False
                    if case_id:
                        from Generation.tools.evidence import sql_shape
                        shape = str(case_id) + ':' + sql_shape(request.args[0])
                        stamp = worker.warmed_shapes.get(shape)
                        reusable_shape = bool(stamp is not None and 0 <= started-stamp <= self.settings.probe_warm_max_age_sec)
                    if (case_id and not reusable_shape
                            and (work or case_id not in worker.warmed_cases) and not kwargs.get('warmups')):
                        kwargs['warmups'] = 1
                    if confirmation_prior is not None:
                        from Generation.selection.latency import confirm
                        result = confirm(worker.executor, *request.args, confirmation_prior,
                                         worker.worker_id, before_environment,
                                         require_complete=confirmation_complete)
                    else:
                        result = getattr(worker.executor, request.method)(*request.args, **kwargs)
                    if before_environment is not None and isinstance(result, dict):
                        result['database_environment'] = {'before': before_environment, 'after': capture()}
                    if case_id and isinstance(result, dict) and result.get('status') == 'SUCCESS':
                        worker.warmed_cases.add(case_id)
                        if shape:
                            worker.warmed_shapes[shape] = time.perf_counter()
                        if reusable_shape and not kwargs.get('warmups'):
                            result['probe_cache_context'] = 'recent same-instance SQL-shape exposure; not final warm validation'
                            result['skipped_redundant_probe_warmup'] = True
                finished = time.perf_counter()
                if isinstance(result, dict) and request.method != 'load_control_bounds':
                    result.setdefault('measured_at_monotonic', finished)
                    result.setdefault('measurement_run_id', runtime(self.settings).run_id if runtime(self.settings) else None)
                    if request.method == 'measure_repeated' and request.args and request.args[0] is not None:
                        result.setdefault('measured_sql_signature', transaction_sql_signature(request.args[0]))
                    result["database_worker_id"] = worker.worker_id
                    result["database_endpoint"] = self._endpoint(worker.dsn)
                    result.setdefault("queue_wait_sec", started - request.submitted_at)
                    result.setdefault("database_service_sec", time.perf_counter() - started)
                    result.setdefault("database_scheduler", "fifo_measurement_request_queue")
                    result.setdefault("measurement_request_sequence", request.sequence)
                    result['measurement_load_mode'] = ('parallel_exploration' if request.method == 'measure_repeated'
                                                       else 'non_executing_planning')
                with self._metrics_lock:
                    self._request_metrics.append({
                        "sequence": request.sequence, "method": request.method,
                        "worker_id": worker.worker_id,
                        "queue_wait_sec": started - request.submitted_at,
                        "service_sec": time.perf_counter() - started,
                        "submitted_sec": request.submitted_at-self._origin,
                        "started_sec": started-self._origin, "finished_sec": finished-self._origin,
                        "status": result.get("status") if isinstance(result, dict) else "SUCCESS",
                        "transaction_id": getattr(request.args[0], "transaction_id", None) if request.args else None,
                    })
                if work and request.work_ticket:
                    work.release(request.work_ticket)
                request.future.set_result(result)
            except BaseException as exc:
                finished = time.perf_counter()
                with self._metrics_lock:
                    self._request_metrics.append({"sequence": request.sequence, "method": request.method,
                        "worker_id": worker.worker_id, "status": "ERROR", "error_type": type(exc).__name__,
                        "submitted_sec": request.submitted_at-self._origin, "started_sec": started-self._origin,
                        "finished_sec": finished-self._origin, "service_sec": finished-started,
                        "queue_wait_sec": started-request.submitted_at})
                if work and request.work_ticket:
                    work.release(request.work_ticket)
                request.future.set_exception(exc)
            finally:
                work_context.__exit__(None, None, None)
                if work and request.work_ticket:
                    work.release(request.work_ticket)
                queue.task_done()

    def _submit(self, method: str, *args: Any, **kwargs: Any) -> Future:
        if self._closed:
            raise RuntimeError("database measurement pool is closed")
        future: Future = Future()
        final_validation = kwargs.pop('_final_validation', False)
        with self._submit_lock:
            if self._closed:
                raise RuntimeError("database measurement pool is closed")
            planning = method in {'estimate', 'load_control_bounds'}
            if planning:
                self._start_planners()
            work = ledger(self.settings)
            ticket = None
            if work and method == 'measure_repeated':
                validation = kwargs.get('adaptive', False) or final_validation
                warmups = kwargs.get('warmups')
                warmups = self.settings.measurement_warmups if warmups is None else warmups
                cost = kwargs.get('repetitions', 3) + max(1, warmups)
                if '_confirmation_prior' in kwargs:
                    cost = self.settings.validation_max_samples + 1
                ticket = work.reserve('db_executions', cost,
                    label='validation' if validation else self.settings._work_phase,
                    protected=not validation)
                if ticket is None:
                    future.set_result({'status': 'WORK_BUDGET_EXHAUSTED', 'rollback': True,
                                       'error': 'insufficient shared execution units for complete request'})
                    return future
            request = _MeasurementRequest(
                sequence=self._next_sequence, method=method, args=args,
                kwargs=kwargs, future=future, submitted_at=time.perf_counter(), work_ticket=ticket,
            )
            self._next_sequence += 1
            (self._planning_queue if planning else self._request_queue).put(request)
        return future

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self._submit(method, *args, **kwargs).result()

    def load_control_bounds(self, case, schema):
        return self._call('load_control_bounds', case, schema)

    def estimate(self, transaction: GeneratedTransaction, case: TransactionCase,
                 schema: SchemaGraph) -> dict:
        return self._call("estimate", transaction, case, schema)

    def measure_repeated(self, transaction: GeneratedTransaction, case: TransactionCase | None,
                         schema: SchemaGraph, repetitions: int = 3,
                         warmups: int | None = None, *, final_validation: bool = False) -> dict:
        return self._call(
            "measure_repeated", transaction, case, schema,
            repetitions=repetitions, warmups=warmups, _final_validation=final_validation,
        )

    def confirm_candidate(self, transaction, case, schema, prior, *, require_complete=False):
        return self._call('measure_repeated', transaction, case, schema, repetitions=2,
                          warmups=1, adaptive=True, _confirmation_prior=prior,
                          _confirmation_require_complete=require_complete)

    def close(self) -> None:
        with self._submit_lock:
            if self._closed:
                return
            self._closed = True
        self._request_queue.join()
        self._planning_queue.join()
        for _ in self._worker_threads:
            self._request_queue.put(None)
        for _ in self._planning_threads:
            self._planning_queue.put(None)
        self._request_queue.join()
        self._planning_queue.join()
        for thread in self._worker_threads + self._planning_threads:
            thread.join(timeout=5)
        for worker in self._workers + self._planning_workers:
            worker.database.close()


class IdleAffinityQueue(Queue):
    def __init__(self, score):
        super().__init__()
        self.score = score
        self.idle = {}

    def put(self, item, block=True, timeout=None):
        super().put(item, block=block, timeout=timeout)
        with self.not_empty:
            self.not_empty.notify_all()

    def get_for(self, worker):
        with self.not_empty:
            self.idle[worker.worker_id] = worker
            self.not_empty.notify_all()
            try:
                while True:
                    while not self._qsize():
                        self.not_empty.wait()
                    request = self.queue[0]
                    chosen = max(self.idle.values(), key=lambda w: self.score(request, w))
                    if chosen.worker_id == worker.worker_id:
                        item = self._get()
                        self.not_full.notify()
                        return item
                    self.not_empty.wait()
            finally:
                self.idle.pop(worker.worker_id, None)
                self.not_empty.notify_all()
