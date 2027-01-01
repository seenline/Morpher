from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .postgres import MixMeasurement, PostgresExecutor, default_connect, load_pool
from .feedback import FeedbackHistory, update_interference
from .model import CPU, MEM, TPS, ContentionModel, relative_errors, validate_targets
from .profiling import build_model
from .reachability import ReachabilityReport, check_reachability
from .search import SearchResult, weight_search

log = logging.getLogger(__name__)


class RoundRecord:
    def __init__(self, round_no: int, search: SearchResult, w: np.ndarray,
                 measurement: MixMeasurement, measured_errors: Dict[str, float],
                 measured_error: float, A: np.ndarray, solver_seconds: float):
        self.round = round_no
        self.search = search
        self.w = w
        self.measurement = measurement
        self.measured_errors = measured_errors
        self.measured_error = measured_error
        self.A = A
        self.solver_seconds = solver_seconds


class CompositionResult:
    def __init__(self, status: str, w: Optional[np.ndarray], wt: Optional[np.ndarray],
                 measured: Optional[Dict[str, float]], errors: Optional[Dict[str, float]],
                 error: float, rounds: Optional[List[RoundRecord]] = None,
                 reachability: Optional[ReachabilityReport] = None,
                 model: Optional[ContentionModel] = None, solver_seconds: float = 0.0):
        self.status = status
        self.success = status == "met"
        self.w = w
        self.wt = wt
        self.measured = measured
        self.errors = errors
        self.error = error
        self.rounds = rounds or []
        self.reachability = reachability
        self.model = model
        self.solver_seconds = solver_seconds

    def summary(self) -> str:
        lines = [f"status: {self.status}"]
        if self.status == "unreachable" and self.reachability is not None:
            lines.append(f"  lower bound of the error: {self.reachability.min_error:.2%}")
            for m in self.reachability.misses:
                lines.append(f"  {m.metric}: target {m.target:g} -> {m.direction} "
                             f"(closest reachable {m.closest:g}, range "
                             f"{m.reachable_range[0]:g}..{m.reachable_range[1]:g})")
            return "\n".join(lines)
        if self.w is None:
            return "\n".join(lines)
        names = self.model.names if self.model else [f"T{i + 1}" for i in range(len(self.w))]
        lines.append("  w  = " + ", ".join(f"{n}:{x:.4f}" for n, x in zip(names, self.w)))
        lines.append("  w~ = " + ", ".join(f"{n}:{x:.4f}" for n, x in zip(names, self.wt)))
        for r, v in self.measured.items():
            if r in self.errors:
                lines.append(f"  {r}: measured {v:.4g}  error {self.errors[r]:+.2%}")
        lines.append(f"  rounds: {len(self.rounds)}  max error: {self.error:.2%}  "
                     f"solver time: {self.solver_seconds:.2f}s")
        return "\n".join(lines)


class WorkloadComposer:
    def __init__(self, model: ContentionModel, executor: PostgresExecutor,
                 tolerance: float = 0.10, max_rounds: int = 10, n_starts: int = 8,
                 ridge_lambda: float = 1.0, seed: int = 0,
                 progress: Optional[Callable[[str], None]] = None):
        self.model = model.copy()
        self.executor = executor
        self.tolerance = tolerance
        self.max_rounds = max_rounds
        self.n_starts = n_starts
        self.ridge_lambda = ridge_lambda
        self.rng = np.random.default_rng(seed)
        self.progress = progress or log.info

    def compose(self, targets: Dict[str, float]) -> CompositionResult:
        targets = validate_targets(targets)
        model = self.model

        report = check_reachability(model, targets, self.tolerance)
        if not report.reachable:
            self.progress(f"targets unreachable (error >= {report.min_error:.2%}); return to generation")
            return CompositionResult("unreachable", None, None, None, None, report.min_error,
                                     reachability=report, model=model)

        history = FeedbackHistory()
        rounds: List[RoundRecord] = []
        best: Optional[RoundRecord] = None
        solver_total = 0.0
        for k in range(1, self.max_rounds + 1):
            extra = [best.search.wt] if best is not None else []
            t0 = time.monotonic()
            res = weight_search(model, targets, self.n_starts, self.rng, extra)
            secs = time.monotonic() - t0
            solver_total += secs
            w = res.w
            meas = self.executor.run_mix(w, model.clients)
            measured = meas.metrics()
            errs = relative_errors(measured, targets)
            err = max(abs(e) for e in errs.values())
            rec = RoundRecord(k, res, w, meas, errs, err, model.A.copy(), secs)
            rounds.append(rec)
            self.progress(f"round {k}: predicted error {res.error:.2%}, measured error {err:.2%} "
                          + " ".join(f"{r}={measured[r]:.4g}({errs[r]:+.1%})" for r in targets))
            if best is None or err < best.measured_error:
                best = rec
            if err <= self.tolerance:
                break
            history.add(meas)
            update_interference(model, history, self.ridge_lambda)

        if best is None:
            return CompositionResult("best_effort", None, None, None, None, float("inf"),
                                     rounds, report, model, solver_total)
        status = "met" if best.measured_error <= self.tolerance else "best_effort"
        return CompositionResult(status, best.w, best.search.wt, best.measurement.metrics(),
                                 best.measured_errors, best.measured_error, rounds, report,
                                 model, solver_total)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Pair-wise profiling on PostgreSQL and SQP-based workload composition.")
    ap.add_argument("--pool", required=True, help="candidate folder: one .sql per transaction + metrics.json")
    ap.add_argument("--dsn", required=True, help="libpq connection string")
    ap.add_argument("--clients", type=int, required=True, help="number of clients c")
    ap.add_argument("--tps", type=float, help="target TPS")
    ap.add_argument("--cpu", type=float, help="target CPU utilization (fraction of all cores)")
    ap.add_argument("--mem", type=float, help="target mean memory (MiB)")
    ap.add_argument("--shared-memory", type=float, default=0.0,
                    help="workload-independent memory g_shared of Eq. memory (MiB)")
    ap.add_argument("--tolerance", type=float, default=0.10, help="allowed relative error per metric")
    ap.add_argument("--rounds", type=int, default=10, help="rounds of Algorithm 1")
    ap.add_argument("--out", help="write the result as JSON")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    targets = {r: v for r, v in ((TPS, args.tps), (CPU, args.cpu), (MEM, args.mem)) if v is not None}
    if not targets:
        ap.error("give at least one of --tps, --cpu, --mem")

    say = logging.getLogger("morpher").info
    pool = load_pool(args.pool)
    executor = PostgresExecutor(default_connect(args.dsn), pool.transactions,
                                shared_memory=args.shared_memory)
    model = build_model(executor, pool.profiles(), args.clients, args.shared_memory, progress=say)
    result = WorkloadComposer(model, executor, tolerance=args.tolerance, max_rounds=args.rounds,
                              progress=say).compose(targets)
    print(result.summary())
    if args.out:
        doc = {"status": result.status, "targets": targets, "error": result.error}
        if result.w is not None:
            doc.update(selection_probabilities=dict(zip(model.names, map(float, result.w))),
                       residence_probabilities=dict(zip(model.names, map(float, result.wt))),
                       measured=result.measured, errors=result.errors, rounds=len(result.rounds))
        if result.reachability is not None and not result.reachability.reachable:
            doc["feedback_for_generation"] = result.reachability.feedback_for_generation()
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
