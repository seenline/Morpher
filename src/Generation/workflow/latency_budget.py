"""Wall-clock deadlines, concurrency and execution quotas for latency search."""

import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Condition, Lock
from uuid import uuid4


class BudgetExpired(TimeoutError):
    pass


class RunBudget:
    def __init__(self, seconds, target_latency, concurrency=4, started=None, soft_goal=None):
        self.started = time.perf_counter() if started is None else started
        self.run_id = uuid4().hex
        self.seconds = float(seconds)
        self.unlimited = self.seconds == 0
        self.soft_goal = min(self.seconds, float(soft_goal)) if soft_goal else self.seconds
        self.admissions = []
        self.deadline = float('inf') if self.unlimited else self.started + self.seconds - min(5, self.seconds * .02)
        self.reserve = min(self.seconds * .35, max(20, 3.2 * target_latency + 5))
        self.finalizing = False
        self.events = []
        self.progress_path = None
        self._active_llm = {}
        self._search_progress = {}
        self._progress_lock = Lock()
        self._lock = Lock()
        self._llm_capacity = max(1, concurrency)
        self._llm_condition = Condition()
        self._llm_waiters = []
        self._llm_running = 0
        self._llm_ticket = 0
        self.work = None

    def remaining(self):
        boundary = self.deadline if self.finalizing else self.deadline - self.reserve
        return max(0., boundary - time.perf_counter())

    def require(self, minimum=.01):
        left = self.remaining()
        if left < minimum:
            raise BudgetExpired("end-to-end generation budget exhausted; reserve final validation")
        return left

    @contextmanager
    def llm_request(self, label, protected=True):
        submitted = time.perf_counter()
        priority = {'SemanticEvaluation': 0, 'GeneratedTransaction': 1,
            'CaseJudgementBatch': 1, 'OptimizationDecisionBatch': 2,
            'SemanticRepairPlan': 2, 'ShapePlanningBatch': 3, 'CaseGenerationBatch': 3}.get(label, 2)
        with self._llm_condition:
            ticket = self._llm_ticket
            self._llm_ticket += 1
            entry = (ticket, priority, submitted)
            self._llm_waiters.append(entry)
            try:
                while True:
                    self.require()
                    now = time.perf_counter()
                    first = min(self._llm_waiters, key=lambda x: (x[1]-(now-x[2])/30, x[0]))
                    if self._llm_running < self._llm_capacity and first == entry:
                        if self.work and not self.work.take('llm_requests', label=label,
                                                           protected=protected and not self.finalizing):
                            raise WorkBudgetExceeded('shared LLM request budget exhausted')
                        self._llm_waiters.remove(entry)
                        self._llm_running += 1
                        self._llm_condition.notify_all()
                        break
                    self._llm_condition.wait(min(.1, self.remaining()))
            except BaseException:
                self._llm_waiters.remove(entry)
                self._llm_condition.notify_all()
                raise
        started = time.perf_counter()
        request_key = (label, started)
        with self._lock:
            self._active_llm[request_key] = {'label': label, 'started_sec': started-self.started}
        self.write_progress()
        status = "SUCCESS"
        try:
            self.require()
            yield
        except BaseException:
            status = "ERROR"
            raise
        finally:
            finished = time.perf_counter()
            with self._lock:
                self._active_llm.pop(request_key, None)
                self.events.append({"kind": "llm", "label": label, "status": status,
                    "submitted_sec": submitted-self.started, "started_sec": started-self.started,
                    "finished_sec": finished-self.started, "service_sec": finished-started,
                    "queue_wait_sec": started-submitted})
            with self._llm_condition:
                self._llm_running -= 1
                self._llm_condition.notify_all()
            self.write_progress()

    def set_search_progress(self, progress):
        with self._lock:
            changed = progress != self._search_progress
            self._search_progress = progress
        if changed:
            self.write_progress()

    def write_progress(self):
        """Best-effort diagnostic checkpoint, without prompts, SQL or secrets."""
        if self.progress_path is None:
            return
        with self._progress_lock:
            try:
                path = Path(self.progress_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(path.suffix+'.tmp')
                temp.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2), encoding='utf-8')
                temp.replace(path)
            except OSError:
                pass

    def snapshot(self):
        with self._lock:
            events = list(self.events)
            active = list(self._active_llm.values())
            search = dict(self._search_progress)
        return {"limit_sec": self.seconds, "elapsed_sec": time.perf_counter()-self.started,
            "unlimited_wall_time": self.unlimited,
            "soft_goal_sec": self.soft_goal, "search_admissions": list(self.admissions),
            "active_llm_requests": active,
            "search_progress": search,
            "validation_reserve_sec": self.reserve, "finalizing": self.finalizing,
            "llm_concurrency": concurrency_summary(events), "llm_requests": events,
            "work_budget": self.work.snapshot() if self.work else None}


def concurrency_summary(events):
    points = []
    for event in events:
        if "started_sec" in event and "finished_sec" in event:
            points.extend(((event["started_sec"], 1), (event["finished_sec"], -1)))
    active = peak = 0
    busy = overlap = 0.
    previous = None
    for timestamp, change in sorted(points):
        if previous is not None:
            duration = timestamp - previous
            busy += duration if active else 0
            overlap += duration if active > 1 else 0
        active += change
        peak = max(peak, active)
        previous = timestamp
    service = sum(e.get("service_sec", max(0., e.get("finished_sec", 0)-e.get("started_sec", 0)))
                  for e in events)
    return {"peak_concurrency": peak, "busy_wall_sec": busy,
            "overlap_wall_sec": overlap, "service_sum_sec": service,
            "mean_active_while_busy": service/busy if busy else 0}


def runtime(settings):
    return getattr(settings, "_run_budget", None)


def remaining(settings):
    budget = runtime(settings)
    return budget.remaining() if budget else float("inf")


_reservation = ContextVar('transaction_work_reservation', default=None)


class WorkBudgetExceeded(RuntimeError):
    pass


class WorkBudget:
    def __init__(self, limits, reserves=None):
        self.limits = dict(limits)
        self.reserves = dict(reserves or {})
        self.used = {key: 0 for key in limits}
        self.held = {}
        self.events = []
        self.tokens = {}
        self._lock = Lock()

    def available(self, resource, protected=True):
        with self._lock:
            return self._available(resource, protected)

    def _available(self, resource, protected):
        held = sum(x['remaining'] for x in self.held.values() if x['resource'] == resource)
        return max(0, self.limits[resource] - self.used[resource] - held
                   - (self.reserves.get(resource, 0) if protected else 0))

    def reserve(self, resource, count=1, label='search', protected=True):
        with self._lock:
            if count > self._available(resource, protected):
                self.events.append({'event': 'denied', 'resource': resource, 'count': count, 'label': label})
                return None
            ticket = uuid4().hex
            self.held[ticket] = {'resource': resource, 'remaining': count, 'label': label}
            return ticket

    def consume(self, ticket):
        with self._lock:
            item = self.held.get(ticket)
            if not item or item['remaining'] <= 0:
                return False
            item['remaining'] -= 1
            self.used[item['resource']] += 1
            self.events.append({'event': 'spent', 'resource': item['resource'], 'label': item['label']})
            return True

    def release(self, ticket):
        with self._lock:
            item = self.held.pop(ticket, None)
            if item and item['remaining']:
                self.events.append({'event': 'refunded', 'resource': item['resource'],
                                    'count': item['remaining'], 'label': item['label']})

    def take(self, resource, label='search', protected=True):
        ticket = self.reserve(resource, label=label, protected=protected)
        if ticket is None:
            return False
        try:
            return self.consume(ticket)
        finally:
            self.release(ticket)

    @contextmanager
    def activate(self, ticket):
        token = _reservation.set((self, ticket))
        try:
            yield
        finally:
            _reservation.reset(token)

    def execution(self, label='measurement'):
        active = _reservation.get()
        if active is not None and active[0] is self:
            return self.consume(active[1])
        return self.take('db_executions', label=label)

    def add_tokens(self, usage):
        with self._lock:
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                self.tokens[key] = self.tokens.get(key, 0) + int(usage.get(key, 0) or 0)

    def snapshot(self):
        with self._lock:
            return {'limits': dict(self.limits), 'used': dict(self.used),
                    'reserved_for_finalization': dict(self.reserves),
                    'inflight_reserved': {key: sum(x['remaining'] for x in self.held.values()
                                                   if x['resource'] == key) for key in self.limits},
                    'token_usage': dict(self.tokens), 'events': list(self.events)}


def ledger(settings):
    return getattr(settings, '_work_budget', None)
