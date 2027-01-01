from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from .model import ContentionModel, max_abs_error


class SearchResult:
    def __init__(self, wt: np.ndarray, w: np.ndarray, predicted: Dict[str, float], error: float,
                 converged: bool, iterations: int):
        self.wt = wt
        self.w = w
        self.predicted = predicted
        self.error = error
        self.converged = converged
        self.iterations = iterations


def project_simplex(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    idx = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / idx > 0)[0][-1]
    theta = css[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def sqp_search(model: ContentionModel, targets: Dict[str, float], start: np.ndarray,
               max_iter: int = 300, ftol: float = 1e-10) -> SearchResult:
    n = model.n
    names = list(targets)
    scale = np.abs(np.array([targets[r] for r in names]))
    floor = model.min_slowdown + 1e-9

    def devs(wt):
        g = model.metrics(wt)
        return np.array([(g[r] - targets[r]) / scale[q] for q, r in enumerate(names)])

    def dev_jac(wt):
        grads = model.gradients(wt)
        return np.vstack([grads[r] / scale[q] for q, r in enumerate(names)])

    def fun(x):
        return x[n]

    def fun_jac(x):
        g = np.zeros(n + 1)
        g[n] = 1.0
        return g

    def ineq(x):
        wt, t = x[:n], x[n]
        d = devs(wt)
        lat = 1.0 + (model.clients - 1) * (model.A @ wt) - floor
        return np.concatenate([t - d, t + d, lat])

    def ineq_jac(x):
        J = dev_jac(x[:n])
        m = len(names)
        out = np.zeros((2 * m + n, n + 1))
        out[:m, :n], out[:m, n] = -J, 1.0
        out[m:2 * m, :n], out[m:2 * m, n] = J, 1.0
        out[2 * m:, :n] = (model.clients - 1) * model.A
        return out

    def eq(x):
        return np.array([x[:n].sum() - 1.0])

    def eq_jac(x):
        out = np.zeros((1, n + 1))
        out[0, :n] = 1.0
        return out

    wt0 = project_simplex(start)
    x0 = np.append(wt0, np.abs(devs(wt0)).max())
    res = minimize(fun, x0, jac=fun_jac, method="SLSQP",
                   bounds=[(0.0, 1.0)] * n + [(0.0, None)],
                   constraints=[{"type": "ineq", "fun": ineq, "jac": ineq_jac},
                                {"type": "eq", "fun": eq, "jac": eq_jac}],
                   options={"maxiter": max_iter, "ftol": ftol})
    wt = project_simplex(res.x[:n])
    pred = model.metrics(wt)
    return SearchResult(wt, model.selection_from_residence(wt), pred,
                        max_abs_error(pred, targets), bool(res.success), int(res.nit))


def sample_starts(n: int, count: int, rng: np.random.Generator,
                  extra: Iterable[np.ndarray] = ()) -> List[np.ndarray]:
    starts = [project_simplex(np.asarray(e, dtype=float)) for e in extra]
    starts.append(np.full(n, 1.0 / n))
    while len(starts) < count:
        starts.append(rng.dirichlet(np.full(n, 0.5 if n > 3 else 1.0)))
    return starts


def weight_search(model: ContentionModel, targets: Dict[str, float], n_starts: int = 8,
                  rng: Optional[np.random.Generator] = None,
                  extra_starts: Sequence[np.ndarray] = (), max_iter: int = 300) -> SearchResult:
    rng = rng or np.random.default_rng(0)
    best: Optional[SearchResult] = None
    for s in sample_starts(model.n, max(n_starts, len(extra_starts) + 1), rng, extra_starts):
        r = sqp_search(model, targets, s, max_iter=max_iter)
        if best is None or r.error < best.error - 1e-12:
            best = r
    return best

