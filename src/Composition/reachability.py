from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linprog

from .model import CPU, MEM, TPS, ContentionModel


class Miss:
    def __init__(self, metric: str, target: float, closest: float, direction: str,
                 reachable_range: tuple):
        self.metric = metric
        self.target = target
        self.closest = closest
        self.direction = direction
        self.reachable_range = reachable_range


class ReachabilityReport:
    def __init__(self, reachable: bool, min_error: float, closest: Dict[str, float],
                 ranges: Dict[str, tuple], misses: Optional[List[Miss]] = None):
        self.reachable = reachable
        self.min_error = min_error
        self.closest = closest
        self.ranges = ranges
        self.misses = misses or []

    def feedback_for_generation(self) -> List[dict]:
        return [{"metric": m.metric, "direction": m.direction, "target": m.target,
                 "closest_reachable": m.closest, "range": m.reachable_range} for m in self.misses]


def polytope_vertices(model: ContentionModel, metrics: List[str]) -> np.ndarray:
    c, k = model.clients, model.cores
    A = model.A
    lo = model.L * np.maximum(1 + (c - 1) * A.min(axis=1), model.min_slowdown)
    hi = model.L * np.maximum(1 + (c - 1) * A.max(axis=1), model.min_slowdown)
    rows = []
    for Lb in (lo, hi):
        cols = {TPS: c / Lb, CPU: c * model.p / (k * Lb), MEM: model.shared_memory + c * model.m}
        rows.append(np.column_stack([cols[r] for r in metrics]))
    return np.vstack(rows)


def check_reachability(model: ContentionModel, targets: Dict[str, float],
                       tolerance: float) -> ReachabilityReport:
    names = list(targets)
    V = polytope_vertices(model, names)
    tau = np.array([targets[r] for r in names])
    s = np.abs(tau)
    nv = V.shape[0]
    cost = np.zeros(nv + 1)
    cost[-1] = 1.0
    A_ub = np.vstack([np.hstack([V.T, -s[:, None]]),
                      np.hstack([-V.T, -s[:, None]])])
    b_ub = np.concatenate([tau, -tau])
    A_eq = np.zeros((1, nv + 1))
    A_eq[0, :nv] = 1.0
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * nv + [(0, None)], method="highs")
    if not res.success:
        raise RuntimeError(f"reachability LP failed: {res.message}")
    lam, t = res.x[:nv], float(res.x[-1])
    g = V.T @ lam
    closest = {r: float(g[q]) for q, r in enumerate(names)}
    ranges = {r: (float(V[:, q].min()), float(V[:, q].max())) for q, r in enumerate(names)}
    reachable = t <= tolerance + 1e-12
    misses = []
    if not reachable:
        for q, r in enumerate(names):
            dev = (g[q] - tau[q]) / s[q]
            if abs(dev) > tolerance + 1e-9:
                misses.append(Miss(r, float(tau[q]), float(g[q]),
                                   "increase" if dev < 0 else "decrease", ranges[r]))
    return ReachabilityReport(reachable, t, closest, ranges, misses)
