from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Dict, List

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from Composition.model import CPU, MEM, TPS, TemplateProfile, relative_errors, validate_targets
from Composition.postgres import PostgresExecutor, default_connect, load_pool

WINDOW_SECONDS = 60.0
OCCUPANCY_SLACK = 0.01
TIME_LIMIT_SECONDS = 60.0

log = logging.getLogger("pbench")


def additive_rows(profiles: List[TemplateProfile], cores: int, window: float,
                  shared_memory: float) -> Dict[str, tuple]:
    L = np.array([p.latency for p in profiles])
    cpu = np.array([p.cpu_seconds for p in profiles])
    mem = np.array([p.memory for p in profiles])
    return {
        TPS: (np.ones(len(profiles)) / window, 0.0),
        CPU: (cpu / (window * cores), 0.0),
        MEM: (L * mem / window, shared_memory),
    }


def solve_counts(profiles: List[TemplateProfile], clients: int, cores: int,
                 targets: Dict[str, float], shared_memory: float = 0.0,
                 window: float = WINDOW_SECONDS) -> np.ndarray:
    n = len(profiles)
    L = np.array([p.latency for p in profiles])
    rows = additive_rows(profiles, cores, window, shared_memory)
    A, lo, hi = [], [], []
    for r, tau in targets.items():
        a, const = rows[r]
        s = abs(tau)
        A.append(np.append(a, -s))
        lo.append(-np.inf)
        hi.append(tau - const)
        A.append(np.append(a, s))
        lo.append(tau - const)
        hi.append(np.inf)
    capacity = clients * window
    A.append(np.append(L, 0.0))
    lo.append((1.0 - OCCUPANCY_SLACK) * capacity)
    hi.append(capacity)
    cost = np.zeros(n + 1)
    cost[-1] = 1.0
    upper = np.append(np.floor(capacity / L), np.inf)
    res = milp(cost, constraints=LinearConstraint(np.array(A), lo, hi),
               integrality=np.append(np.ones(n), 0), bounds=Bounds(np.zeros(n + 1), upper),
               options={"time_limit": TIME_LIMIT_SECONDS})
    if res.x is None:
        raise RuntimeError(f"PBench ILP failed: {res.message}")
    return np.round(res.x[:n])


def predict(profiles: List[TemplateProfile], cores: int, counts: np.ndarray,
            targets: Dict[str, float], shared_memory: float = 0.0,
            window: float = WINDOW_SECONDS) -> Dict[str, float]:
    rows = additive_rows(profiles, cores, window, shared_memory)
    return {r: float(rows[r][0] @ counts + rows[r][1]) for r in targets}


def run_pbench(executor: PostgresExecutor, profiles: List[TemplateProfile], clients: int,
               targets: Dict[str, float], shared_memory: float = 0.0,
               tolerance: float = 0.10) -> dict:
    targets = validate_targets(targets)
    counts = solve_counts(profiles, clients, executor.cores, targets, shared_memory)
    if counts.sum() <= 0:
        raise RuntimeError("PBench ILP selected no transaction")
    predicted = predict(profiles, executor.cores, counts, targets, shared_memory)
    w = counts / counts.sum()
    measured = executor.run_mix(w, clients).metrics()
    errs = relative_errors(measured, targets)
    err = max(abs(e) for e in errs.values())
    log.info("predicted " + " ".join(f"{r}={predicted[r]:.4g}" for r in targets)
             + f"; measured error {err:.2%} "
             + " ".join(f"{r}={measured[r]:.4g}({errs[r]:+.1%})" for r in targets))
    return {"status": "met" if err <= tolerance else "best_effort", "counts": counts, "w": w,
            "predicted": predicted, "measured": measured, "errors": errs, "error": err,
            "executions": 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PBench baseline: additive isolated statistics, "
                                             "one integer linear program, one execution.")
    ap.add_argument("--pool", required=True, help="candidate folder: one .sql per transaction + metrics.json")
    ap.add_argument("--dsn", required=True, help="libpq connection string")
    ap.add_argument("--clients", type=int, required=True, help="number of clients c")
    ap.add_argument("--tps", type=float, help="target TPS")
    ap.add_argument("--cpu", type=float, help="target CPU utilization (fraction of all cores)")
    ap.add_argument("--mem", type=float, help="target mean memory (MiB)")
    ap.add_argument("--shared-memory", type=float, default=0.0,
                    help="workload-independent memory g_shared (MiB)")
    ap.add_argument("--tolerance", type=float, default=0.10, help="allowed relative error per metric")
    ap.add_argument("--out", help="write the result as JSON")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    targets = {r: v for r, v in ((TPS, args.tps), (CPU, args.cpu), (MEM, args.mem)) if v is not None}
    if not targets:
        ap.error("give at least one of --tps, --cpu, --mem")

    pool = load_pool(args.pool)
    executor = PostgresExecutor(default_connect(args.dsn), pool.transactions,
                                shared_memory=args.shared_memory)
    res = run_pbench(executor, pool.profiles(), args.clients, targets, args.shared_memory,
                     args.tolerance)
    print(f"status: {res['status']}  max error: {res['error']:.2%}")
    print("  counts = " + ", ".join(f"{n}:{int(x)}" for n, x in zip(pool.names, res["counts"]) if x))
    print("  w = " + ", ".join(f"{n}:{x:.4f}" for n, x in zip(pool.names, res["w"])))
    for r in targets:
        print(f"  {r}: predicted {res['predicted'][r]:.4g}  measured {res['measured'][r]:.4g}  "
              f"error {res['errors'][r]:+.2%}")
    if args.out:
        doc = {"method": "PBench", "status": res["status"], "targets": targets,
               "error": res["error"], "executions": res["executions"],
               "counts": dict(zip(pool.names, map(int, res["counts"]))),
               "selection_probabilities": dict(zip(pool.names, map(float, res["w"]))),
               "predicted": res["predicted"], "measured": res["measured"], "errors": res["errors"]}
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
    return 0 if res["status"] == "met" else 1


if __name__ == "__main__":
    sys.exit(main())
