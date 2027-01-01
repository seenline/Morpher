from __future__ import annotations

import numpy as np

from .postgres import MixMeasurement
from .model import ContentionModel


class FeedbackHistory:
    def __init__(self):
        self.residences = []
        self.latencies = []

    def add(self, measurement: MixMeasurement) -> None:
        self.residences.append(measurement.residence())
        self.latencies.append(np.asarray(measurement.latencies, dtype=float))

    def __len__(self) -> int:
        return len(self.residences)


def refit_row(L_i: float, a_pair: np.ndarray, residences: np.ndarray, latencies_i: np.ndarray,
              clients: int, lam: float) -> np.ndarray:
    ok = np.isfinite(latencies_i) & (latencies_i > 0)
    if not ok.any() or clients <= 1:
        return a_pair.copy()
    X = (clients - 1) * residences[ok]
    y = latencies_i[ok] / L_i - 1.0
    n = len(a_pair)
    d = np.linalg.solve(X.T @ X + lam * np.eye(n), X.T @ (y - X @ a_pair))
    return a_pair + d


def update_interference(model: ContentionModel, history: FeedbackHistory, lam: float = 1.0) -> np.ndarray:
    if lam <= 0:
        raise ValueError("lambda must be > 0")
    if not len(history):
        return model.A
    R = np.vstack(history.residences)
    Lbar = np.vstack(history.latencies)
    A_new = np.empty_like(model.A)
    for i in range(model.n):
        A_new[i] = refit_row(model.L[i], model.A_pair[i], R, Lbar[:, i], model.clients, lam)
    model.A = A_new
    return A_new
