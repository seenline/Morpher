from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

TPS, CPU, MEM = "tps", "cpu", "mem"
METRICS = (TPS, CPU, MEM)


class TemplateProfile:
    def __init__(self, name: str, latency: float, cpu_seconds: float, memory: float):
        self.name = name
        self.latency = float(latency)
        self.cpu_seconds = float(cpu_seconds)
        self.memory = float(memory)

    def __repr__(self) -> str:
        return (f"TemplateProfile({self.name!r}, latency={self.latency:g}, "
                f"cpu_seconds={self.cpu_seconds:g}, memory={self.memory:g})")


def profile_from_utilization(name: str, latency: float, cpu_util_single_core: float,
                             memory: float) -> TemplateProfile:
    return TemplateProfile(name, latency, cpu_util_single_core * latency, memory)


class ContentionModel:
    def __init__(self, profiles: Sequence[TemplateProfile], A: np.ndarray, clients: int, cores: int,
                 shared_memory: float = 0.0, A_pair: Optional[np.ndarray] = None,
                 min_slowdown: float = 0.05):
        self.profiles: List[TemplateProfile] = list(profiles)
        self.n = len(self.profiles)
        self.A = np.array(A, dtype=float)
        if self.A.shape != (self.n, self.n):
            raise ValueError(f"A must be {self.n}x{self.n}, got {self.A.shape}")
        if clients < 1 or cores < 1:
            raise ValueError("clients and cores must be >= 1")
        self.clients = int(clients)
        self.cores = int(cores)
        self.shared_memory = float(shared_memory)
        self.A_pair = self.A.copy() if A_pair is None else np.array(A_pair, dtype=float)
        self.min_slowdown = min_slowdown
        self.names = [p.name for p in self.profiles]
        self.L = np.array([p.latency for p in self.profiles], dtype=float)
        self.p = np.array([p.cpu_seconds for p in self.profiles], dtype=float)
        self.m = np.array([p.memory for p in self.profiles], dtype=float)

    def copy(self) -> "ContentionModel":
        return ContentionModel(self.profiles, self.A.copy(), self.clients, self.cores,
                               self.shared_memory, self.A_pair.copy(), self.min_slowdown)

    def slowdown(self, wt: np.ndarray) -> np.ndarray:
        return 1.0 + (self.clients - 1) * (self.A @ wt)

    def latency(self, wt: np.ndarray) -> np.ndarray:
        return self.L * np.maximum(self.slowdown(wt), self.min_slowdown)

    def selection_from_residence(self, wt: np.ndarray) -> np.ndarray:
        wt = np.asarray(wt, dtype=float)
        r = wt / self.latency(wt)
        return r / r.sum()

    def metrics(self, wt: np.ndarray) -> Dict[str, float]:
        wt = np.asarray(wt, dtype=float)
        Lt = self.latency(wt)
        c, k = self.clients, self.cores
        return {
            TPS: float(c * np.sum(wt / Lt)),
            CPU: float(c / k * np.sum(wt * self.p / Lt)),
            MEM: float(self.shared_memory + c * np.sum(wt * self.m)),
        }

    def gradients(self, wt: np.ndarray) -> Dict[str, np.ndarray]:
        wt = np.asarray(wt, dtype=float)
        c, k = self.clients, self.cores
        Lt = self.latency(wt)
        active = (self.slowdown(wt) > self.min_slowdown).astype(float)
        dL = (c - 1) * (self.L * active)[:, None] * self.A
        return {
            TPS: c / Lt - c * ((wt / Lt ** 2) @ dL),
            CPU: c * self.p / (k * Lt) - (c / k) * ((wt * self.p / Lt ** 2) @ dL),
            MEM: c * self.m,
        }

def residence(w: np.ndarray, latencies: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    lat = np.nan_to_num(np.asarray(latencies, dtype=float), nan=0.0)
    x = w * lat
    return x / x.sum()


def relative_errors(values: Dict[str, float], targets: Dict[str, float]) -> Dict[str, float]:
    return {r: (values[r] - t) / abs(t) for r, t in targets.items()}


def max_abs_error(values: Dict[str, float], targets: Dict[str, float]) -> float:
    return max(abs(e) for e in relative_errors(values, targets).values())


def validate_targets(targets: Dict[str, float]) -> Dict[str, float]:
    if not targets:
        raise ValueError("at least one target is required")
    out = {}
    for r, t in targets.items():
        if r not in METRICS:
            raise ValueError(f"unknown metric {r!r}; expected one of {METRICS}")
        if t == 0:
            raise ValueError(f"target of {r} must be non-zero (relative error)")
        out[r] = float(t)
    return out
