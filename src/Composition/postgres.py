from __future__ import annotations

import glob
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import CPU, MEM, TPS, TemplateProfile, profile_from_utilization, residence

RETRYABLE_SQLSTATES = {"40001", "40P01"}
METRICS_FILE = "metrics.json"
METRIC_KEYS = ("latency_ms", "cpu_util", "memory_mib")


class MixMeasurement:
    def __init__(self, w: np.ndarray, tps: float, cpu: float, mem: float, latencies: np.ndarray,
                 commits: Optional[np.ndarray] = None):
        self.w = np.asarray(w, dtype=float)
        self.tps = float(tps)
        self.cpu = float(cpu)
        self.mem = float(mem)
        self.latencies = np.asarray(latencies, dtype=float)
        self.commits = commits

    def metrics(self) -> Dict[str, float]:
        return {TPS: self.tps, CPU: self.cpu, MEM: self.mem}

    def residence(self) -> np.ndarray:
        return residence(self.w, self.latencies)


class Transaction:
    def __init__(self, name: str, statements: Sequence[str], profile: Optional[TemplateProfile]):
        self.name = name
        self.statements = list(statements)
        self.profile = profile


class TransactionPool:
    def __init__(self, folder: str, metrics: Dict[str, dict], transactions: List[Transaction]):
        self.folder = folder
        self.metrics = metrics
        self.transactions = transactions
        self.names = [t.name for t in transactions]

    def profiles(self) -> List[TemplateProfile]:
        missing = [t.name for t in self.transactions if t.profile is None]
        if missing:
            raise ValueError(f"no metrics for {missing} in {os.path.join(self.folder, METRICS_FILE)}")
        return [t.profile for t in self.transactions]

    def save_metrics(self, updates: Dict[str, Dict[str, float]]) -> None:
        for name, values in updates.items():
            self.metrics.setdefault(name, {}).update(values)
        ordered = {n: self.metrics.get(n, {k: None for k in METRIC_KEYS}) for n in self.names}
        with open(os.path.join(self.folder, METRICS_FILE), "w", encoding="utf-8") as fh:
            json.dump(ordered, fh, indent=2, ensure_ascii=False)
            fh.write("\n")


def split_sql(text: str) -> List[str]:
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def load_pool(folder: str) -> TransactionPool:
    path = os.path.join(folder, METRICS_FILE)
    metrics: Dict[str, dict] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            metrics = json.load(fh)
    files = sorted(glob.glob(os.path.join(folder, "*.sql")))
    if not files:
        raise ValueError(f"no .sql files in {folder}")
    transactions = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        with open(f, encoding="utf-8") as fh:
            statements = split_sql(fh.read())
        m = metrics.get(name, {})
        prof = None
        if all(m.get(k) is not None for k in METRIC_KEYS):
            prof = profile_from_utilization(name, m["latency_ms"] / 1e3, m["cpu_util"], m["memory_mib"])
        transactions.append(Transaction(name, statements, prof))
    unknown = sorted(set(metrics) - {t.name for t in transactions})
    if unknown:
        raise ValueError(f"{path} lists {unknown} without a matching .sql file")
    return TransactionPool(folder, metrics, transactions)


_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def cpu_seconds(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/schedstat") as fh:
            return int(fh.read().split()[0]) / 1e9
    except (OSError, ValueError, IndexError):
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / _CLK_TCK


def rss_anon_mib(pid: int) -> float:
    with open(f"/proc/{pid}/status") as fh:
        for line in fh:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError(f"RssAnon not found for pid {pid}")


def default_connect(dsn: str) -> Callable[[], Any]:
    try:
        import psycopg

        def _c():
            return psycopg.connect(dsn, autocommit=True)
    except ImportError:
        import psycopg2

        def _c():
            conn = psycopg2.connect(dsn)
            conn.autocommit = True
            return conn
    return _c


def _sqlstate(exc: BaseException) -> Optional[str]:
    return getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)


class ClientState:
    def __init__(self, conn: Any, pid: int, idle_mem: float):
        self.conn = conn
        self.pid = pid
        self.idle_mem = idle_mem
        self.busy = False
        self.records: List[Tuple[int, float, float, int]] = []
        self.error: Optional[BaseException] = None


class _RunResult:
    def __init__(self, duration: float, latencies: Dict[int, List[float]], commits: np.ndarray,
                 cpu: float, mem_total: float, retries: int):
        self.duration = duration
        self.latencies = latencies
        self.commits = commits
        self.cpu = cpu
        self.mem_total = mem_total
        self.retries = retries


class PostgresExecutor:
    def __init__(self, connect: Callable[[], Any], transactions: Sequence[Transaction],
                 cores: Optional[int] = None, shared_memory: float = 0.0, warmup: float = 2.0,
                 pair_duration: float = 5.0, mix_duration: float = 60.0,
                 max_duration: float = 180.0, min_completions: int = 2,
                 mem_interval: float = 0.001, idle_seconds: float = 0.5, repeats: int = 1,
                 max_retries: int = 100, seed: int = 0):
        self.connect = connect
        self.transactions = list(transactions)
        self.n_templates = len(self.transactions)
        self.cores = cores or os.cpu_count() or 1
        self.shared_memory = shared_memory
        self.warmup = warmup
        self.pair_duration = pair_duration
        self.mix_duration = mix_duration
        self.max_duration = max_duration
        self.min_completions = min_completions
        self.mem_interval = mem_interval
        self.idle_seconds = idle_seconds
        self.repeats = repeats
        self.max_retries = max_retries
        self.seed = seed
        self._runs = 0

    def open_client(self) -> ClientState:
        conn = self.connect()
        cur = conn.cursor()
        cur.execute("SELECT pg_backend_pid()")
        pid = int(cur.fetchone()[0])
        for txn in self.transactions:
            for sql in txn.statements:
                cur.execute("EXPLAIN " + sql)
                cur.fetchall()
        samples = []
        end = time.perf_counter() + self.idle_seconds
        while True:
            samples.append(rss_anon_mib(pid))
            if time.perf_counter() >= end:
                break
            time.sleep(self.mem_interval)
        return ClientState(conn, pid, float(np.mean(samples)))

    def execute(self, st: ClientState, i: int) -> int:
        txn = self.transactions[i]
        cur = st.conn.cursor()
        retries = 0
        while True:
            try:
                cur.execute("BEGIN")
                for sql in txn.statements:
                    cur.execute(sql)
                    if cur.description is not None:
                        cur.fetchall()
                cur.execute("COMMIT")
                return retries
            except Exception as exc:
                try:
                    cur.execute("ROLLBACK")
                except Exception:
                    pass
                if _sqlstate(exc) in RETRYABLE_SQLSTATES and retries < self.max_retries:
                    retries += 1
                    continue
                raise

    def _client_loop(self, st: ClientState, choose: Callable[[np.random.Generator], int],
                     rng: np.random.Generator, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                i = choose(rng)
                st.busy = True
                t0 = time.perf_counter()
                r = self.execute(st, i)
                t1 = time.perf_counter()
                st.busy = False
                st.records.append((i, t0, t1, r))
        except BaseException as exc:
            st.error = exc
            stop.set()

    def _run(self, choosers: Sequence[Callable[[np.random.Generator], int]],
             min_duration: float) -> _RunResult:
        self._runs += 1
        clients = [self.open_client() for _ in choosers]
        stop = threading.Event()
        measuring = threading.Event()
        mem_sum: List[float] = []

        def sampler():
            while not stop.is_set():
                if measuring.is_set():
                    mem_sum.append(sum(rss_anon_mib(st.pid) - st.idle_mem for st in clients))
                time.sleep(self.mem_interval)

        threads = [threading.Thread(target=self._client_loop,
                                    args=(st, ch, np.random.default_rng([self.seed, self._runs, k]), stop),
                                    daemon=True)
                   for k, (st, ch) in enumerate(zip(clients, choosers))]
        smp = threading.Thread(target=sampler, daemon=True)
        for t in threads:
            t.start()
        smp.start()
        try:
            stop.wait(self.warmup)
            cpu0 = [cpu_seconds(st.pid) for st in clients]
            w0 = time.perf_counter()
            measuring.set()
            while not stop.is_set():
                stop.wait(0.05)
                now = time.perf_counter()
                if now - w0 >= self.max_duration:
                    break
                if now - w0 >= min_duration and all(
                        sum(1 for _, a, _, _ in st.records if a >= w0) >= self.min_completions
                        for st in clients):
                    break
            measuring.clear()
            w1 = time.perf_counter()
            cpu1 = [cpu_seconds(st.pid) for st in clients]
        finally:
            stop.set()
            for st in clients:
                try:
                    st.conn.cancel()
                except Exception:
                    pass
            for t in threads:
                t.join()
            smp.join()
            for st in clients:
                try:
                    st.conn.close()
                except Exception:
                    pass
        for st in clients:
            if st.error is not None and _sqlstate(st.error) != "57014":
                raise RuntimeError(f"client failed: {st.error!r}") from st.error

        lat: Dict[int, List[float]] = {}
        commits = np.zeros(self.n_templates)
        retries = 0
        for st in clients:
            for i, t0, t1, r in st.records:
                if t0 >= w0 and t1 <= w1:
                    lat.setdefault(i, []).append(t1 - t0)
                    commits[i] += 1
                    retries += r
        cpu = float(sum(b - a for a, b in zip(cpu0, cpu1)))
        mem = float(np.mean(mem_sum)) if mem_sum else float("nan")
        return _RunResult(w1 - w0, lat, commits, cpu, mem, retries)

    def run_pair(self, i: int, j: int) -> Tuple[float, float]:
        r = self._run([lambda rng, i=i: i, lambda rng, j=j: j], self.pair_duration)
        for t in {i, j}:
            if t not in r.latencies:
                raise RuntimeError(f"{self.transactions[t].name}: no completion in the pair run")
        return float(np.mean(r.latencies[i])), float(np.mean(r.latencies[j]))

    def run_mix(self, w: Sequence[float], clients: int) -> MixMeasurement:
        w = np.clip(np.asarray(w, dtype=float), 0, None)
        w = w / w.sum()
        n = self.n_templates

        def choose(rng):
            return int(rng.choice(n, p=w))

        tps, cpu, mem, lat_sum, commits = [], [], [], np.zeros(n), np.zeros(n)
        for _ in range(self.repeats):
            r = self._run([choose] * clients, self.mix_duration)
            tps.append(r.commits.sum() / r.duration)
            cpu.append(r.cpu / (r.duration * self.cores))
            mem.append(r.mem_total)
            for i, xs in r.latencies.items():
                lat_sum[i] += sum(xs)
                commits[i] += len(xs)
        with np.errstate(invalid="ignore", divide="ignore"):
            lat = np.where(commits > 0, lat_sum / commits, np.nan)
        return MixMeasurement(w, float(np.mean(tps)), float(np.mean(cpu)),
                              self.shared_memory + float(np.mean(mem)), lat, commits)
