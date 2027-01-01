from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.optimize import linprog

from Composition.model import CPU, MEM, TPS, TemplateProfile, relative_errors, validate_targets
from Composition.postgres import PostgresExecutor, default_connect, load_pool

INITIAL_SAMPLES = 3
RIDGE_LAMBDA = 0.01

log = logging.getLogger("stitcher")


def isolated_prior(profiles: List[TemplateProfile], clients: int, cores: int,
                   shared_memory: float) -> Dict[str, np.ndarray]:
    L = np.array([p.latency for p in profiles])
    cpu = np.array([p.cpu_seconds for p in profiles])
    mem = np.array([p.memory for p in profiles])
    return {TPS: clients / L, CPU: clients * cpu / (cores * L), MEM: shared_memory + clients * mem}


class LinearModel:
    def __init__(self, prior: Dict[str, np.ndarray], scale: Dict[str, float], lam: float):
        self.prior = prior
        self.scale = scale
        self.lam = lam
        self.beta = {r: b.copy() for r, b in prior.items()}

    def fit(self, Q: np.ndarray, Y: Dict[str, np.ndarray]) -> None:
        n = Q.shape[1]
        for r, y in Y.items():
            s = self.scale[r]
            b0 = self.prior[r] / s
            X = Q * b0
            d = np.linalg.solve(X.T @ X + self.lam * np.eye(n), X.T @ (y / s - Q @ b0))
            self.beta[r] = b0 * (1.0 + d) * s

    def predict(self, w: np.ndarray) -> Dict[str, float]:
        return {r: float(b @ w) for r, b in self.beta.items()}


def search(model: LinearModel, targets: Dict[str, float]) -> np.ndarray:
    names = list(targets)
    n = len(next(iter(model.beta.values())))
    cost = np.zeros(n + 1)
    cost[-1] = 1.0
    rows, rhs = [], []
    for r in names:
        tau, s = targets[r], abs(targets[r])
        rows.append(np.append(model.beta[r], -s))
        rhs.append(tau)
        rows.append(np.append(-model.beta[r], -s))
        rhs.append(-tau)
    A_eq = np.append(np.ones(n), 0.0)[None, :]
    res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (n + 1), method="highs")
    if not res.success:
        raise RuntimeError(f"Stitcher search failed: {res.message}")
    q = np.clip(res.x[:n], 0.0, None)
    return q / q.sum()


def selection_from_share(q: np.ndarray, latency: np.ndarray) -> np.ndarray:
    w = q / latency
    return w / w.sum()


def run_stitcher(executor: PostgresExecutor, profiles: List[TemplateProfile], clients: int,
                 targets: Dict[str, float], shared_memory: float = 0.0, tolerance: float = 0.10,
                 rounds: int = 10, seed: int = 0,
                 progress: Optional[Callable[[str], None]] = None) -> dict:
    targets = validate_targets(targets)
    say = progress or log.info
    rng = np.random.default_rng(seed)
    n = len(profiles)
    latency = np.array([p.latency for p in profiles])
    prior = isolated_prior(profiles, clients, executor.cores, shared_memory)
    model = LinearModel({r: prior[r] for r in targets}, {r: abs(t) for r, t in targets.items()},
                        RIDGE_LAMBDA)
    Q: List[np.ndarray] = []
    Y: Dict[str, List[float]] = {r: [] for r in targets}
    history = []
    best = None
    for k in range(1, rounds + 1):
        if k <= min(INITIAL_SAMPLES, rounds - 1):
            q, kind = rng.dirichlet(np.ones(n)), "sample"
        else:
            model.fit(np.array(Q), {r: np.array(v) for r, v in Y.items()})
            q, kind = search(model, targets), "model"
        w = selection_from_share(q, latency)
        predicted = model.predict(q)
        meas = executor.run_mix(w, clients)
        measured = meas.metrics()
        errs = relative_errors(measured, targets)
        err = max(abs(e) for e in errs.values())
        Q.append(meas.residence())
        for r in targets:
            Y[r].append(measured[r])
        rec = {"round": k, "kind": kind, "w": w, "predicted": predicted, "measured": measured,
               "errors": errs, "error": err}
        history.append(rec)
        say(f"round {k} ({kind}): measured error {err:.2%} "
            + " ".join(f"{r}={measured[r]:.4g}({errs[r]:+.1%})" for r in targets))
        if best is None or err < best["error"]:
            best = rec
        if err <= tolerance:
            break
    best = dict(best)
    best["status"] = "met" if best["error"] <= tolerance else "best_effort"
    best["executions"] = len(history)
    best["history"] = history
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stitcher baseline: linear model from the templates' "
                                             "time shares to metrics, searched and refitted.")
    ap.add_argument("--pool", required=True, help="candidate folder: one .sql per transaction + metrics.json")
    ap.add_argument("--dsn", required=True, help="libpq connection string")
    ap.add_argument("--clients", type=int, required=True, help="number of clients c")
    ap.add_argument("--tps", type=float, help="target TPS")
    ap.add_argument("--cpu", type=float, help="target CPU utilization (fraction of all cores)")
    ap.add_argument("--mem", type=float, help="target mean memory (MiB)")
    ap.add_argument("--shared-memory", type=float, default=0.0,
                    help="workload-independent memory g_shared (MiB)")
    ap.add_argument("--tolerance", type=float, default=0.10, help="allowed relative error per metric")
    ap.add_argument("--rounds", type=int, default=10, help="executed mixes, initial samples included")
    ap.add_argument("--out", help="write the result as JSON")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    targets = {r: v for r, v in ((TPS, args.tps), (CPU, args.cpu), (MEM, args.mem)) if v is not None}
    if not targets:
        ap.error("give at least one of --tps, --cpu, --mem")

    pool = load_pool(args.pool)
    executor = PostgresExecutor(default_connect(args.dsn), pool.transactions,
                                shared_memory=args.shared_memory)
    res = run_stitcher(executor, pool.profiles(), args.clients, targets, args.shared_memory,
                       args.tolerance, args.rounds)
    print(f"status: {res['status']}  executions: {res['executions']}  max error: {res['error']:.2%}")
    print("  w = " + ", ".join(f"{n}:{x:.4f}" for n, x in zip(pool.names, res["w"])))
    for r in targets:
        print(f"  {r}: measured {res['measured'][r]:.4g}  error {res['errors'][r]:+.2%}")
    if args.out:
        doc = {"method": "Stitcher", "status": res["status"], "targets": targets,
               "error": res["error"], "executions": res["executions"],
               "selection_probabilities": dict(zip(pool.names, map(float, res["w"]))),
               "measured": res["measured"], "errors": res["errors"]}
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
    return 0 if res["status"] == "met" else 1


if __name__ == "__main__":
    sys.exit(main())
