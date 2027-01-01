from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from .postgres import PostgresExecutor
from .model import ContentionModel, TemplateProfile


def interference_matrix(isolated_latency: Sequence[float], pair_latency: np.ndarray) -> np.ndarray:
    L = np.asarray(isolated_latency, dtype=float)
    P = np.asarray(pair_latency, dtype=float)
    return P / L[:, None] - 1.0


def profile_pairs(executor: PostgresExecutor, profiles: Sequence[TemplateProfile],
                  progress: Optional[Callable[[str], None]] = None) -> np.ndarray:
    n = executor.n_templates
    if len(profiles) != n:
        raise ValueError(f"{len(profiles)} profiles for {n} templates")
    P = np.empty((n, n))
    total, k = n * (n + 1) // 2, 0
    for i in range(n):
        for j in range(i, n):
            k += 1
            li, lj = executor.run_pair(i, j)
            if i == j:
                P[i, i] = 0.5 * (li + lj)
            else:
                P[i, j], P[j, i] = li, lj
            if progress:
                progress(f"pair {k}/{total} ({profiles[i].name}, {profiles[j].name}): "
                         f"{P[i, j] * 1e3:.3f} / {P[j, i] * 1e3:.3f} ms")
    return interference_matrix([p.latency for p in profiles], P)


def build_model(executor: PostgresExecutor, profiles: Sequence[TemplateProfile], clients: int,
                shared_memory: float = 0.0, A: Optional[np.ndarray] = None,
                progress: Optional[Callable[[str], None]] = None) -> ContentionModel:
    if A is None:
        A = profile_pairs(executor, profiles, progress)
    return ContentionModel(profiles, A, clients, executor.cores, shared_memory,
                           A_pair=np.array(A, dtype=float))
