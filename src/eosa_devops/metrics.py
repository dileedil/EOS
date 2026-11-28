"""Historical test result matrix, cumulative failure rate and the fitness
function of the paper (Eqs. 1, 2 and 15), plus evaluation metrics (Sect. 4.2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from .data import FAIL, TestSuite


# --------------------------------------------------------------------------- #
# Eq. (1)  HTM[i, j] = +1 if s_j passed in run i, -1 if it failed
# --------------------------------------------------------------------------- #
def historical_test_matrix(history: np.ndarray) -> np.ndarray:
    """Return the n x m HTM of Eq. (1). Not-executed runs stay 0."""
    htm = np.asarray(history, dtype=int)
    if not np.isin(htm, (-1, 0, 1)).all():
        raise ValueError("HTM entries must be +1 (pass), -1 (fail) or 0 (not run)")
    return htm


def recency_weights(n_runs: int, scheme: str = "linear") -> np.ndarray:
    """Per-run weights nu_i used in Eq. (2) (oldest run first).

    The paper does not define nu_i; ``linear`` (default) gives recent runs more
    weight (nu_i = i), ``uniform`` weights every run equally, ``exponential``
    halves the weight for every step back in time.
    """
    i = np.arange(1, n_runs + 1, dtype=float)
    if scheme == "linear":
        w = i
    elif scheme == "uniform":
        w = np.ones(n_runs)
    elif scheme == "exponential":
        w = 0.5 ** (n_runs - i)
    else:
        raise ValueError(f"unknown weighting scheme '{scheme}'")
    return w / w.sum()


def cfr_literal(htm: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Eq. (2) exactly as printed: CFR(s_j) = sum_i HTM[i, j] * nu_i.

    With HTM = +1 for a pass this value is *higher for tests that pass*, so it
    cannot be maximised directly (see ``failure_rate``).
    """
    return np.asarray(nu, dtype=float) @ np.asarray(htm, dtype=float)


def failure_rate(htm: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Weighted cumulative failure rate in [0, 1], the quantity maximised in Eq. (15).

    CFR_j = sum_i nu_i * [HTM[i, j] == -1] / sum_i nu_i

    For tests without 'not executed' runs this equals (1 - cfr_literal) / 2,
    i.e. it is Eq. (2) with the sign flipped so that failures count up.
    """
    nu = np.asarray(nu, dtype=float)
    return nu @ (np.asarray(htm) == FAIL).astype(float) / nu.sum()


# --------------------------------------------------------------------------- #
# Eq. (15)  F = minimize(E), maximize(CFR), maximize(R)  -> weighted sum
# --------------------------------------------------------------------------- #
class SelectionObjective:
    """Single-objective weighted sum of Eq. (15), to be *minimised*.

    For a selection mask x (x_j = 1 if test j is in S'):

        T(x) = sum(d_j x_j) / sum(d_j)            (execution-time share)
        C(x) = sum(cfr_j x_j) / sum(cfr_j)        (failure-rate share)
        R(x) = sum(r_j x_j) / sum(r_j)            (risk-coverage share)

        f(x) = w_t T - w_c C - w_r R + penalty * max(0, T - budget)

    ``budget`` is the "available run time" of Sect. 3.2 as a fraction of the
    retest-all time (None = unconstrained). An empty selection scores +1.
    """

    def __init__(
        self,
        runtime: np.ndarray,
        cfr: np.ndarray,
        risk: np.ndarray,
        weights: Sequence[float] = (1 / 3, 1 / 3, 1 / 3),
        time_budget: float | None = 0.5,
        penalty: float = 10.0,
    ) -> None:
        self.runtime = np.asarray(runtime, dtype=float)
        self.cfr = np.asarray(cfr, dtype=float)
        self.risk = np.asarray(risk, dtype=float)
        w = np.asarray(weights, dtype=float)
        if w.shape != (3,) or np.any(w < 0) or w.sum() == 0:
            raise ValueError("weights must be three non-negative numbers (time, cfr, risk)")
        self.w_t, self.w_c, self.w_r = w / w.sum()
        if time_budget is not None and not 0 < time_budget <= 1:
            raise ValueError("time_budget must be in (0, 1] or None")
        self.time_budget = time_budget
        self.penalty = penalty
        # normalised per-test contributions (guard against all-zero vectors)
        self._t = self.runtime / self.runtime.sum()
        self._c = self.cfr / self.cfr.sum() if self.cfr.sum() > 0 else np.zeros_like(self.cfr)
        self._r = self.risk / self.risk.sum() if self.risk.sum() > 0 else np.zeros_like(self.risk)

    @property
    def n_dims(self) -> int:
        return self.runtime.size

    def components(self, mask: np.ndarray) -> Dict[str, float]:
        m = np.asarray(mask, dtype=float)
        return {"time": float(self._t @ m), "cfr": float(self._c @ m), "risk": float(self._r @ m)}

    def __call__(self, mask: np.ndarray) -> float:
        m = np.asarray(mask, dtype=float)
        if m.sum() == 0:
            return 1.0
        t, c, r = self._t @ m, self._c @ m, self._r @ m
        f = self.w_t * t - self.w_c * c - self.w_r * r
        if self.time_budget is not None and t > self.time_budget:
            f += self.penalty * (t - self.time_budget)
        return float(f)

    @classmethod
    def from_suite(cls, suite: TestSuite, history: np.ndarray, weighting: str = "linear", **kw):
        htm = historical_test_matrix(history)
        cfr = failure_rate(htm, recency_weights(htm.shape[0], weighting))
        return cls(suite.runtime, cfr, suite.risk, **kw)


# --------------------------------------------------------------------------- #
# Evaluation (Figs. 4-6, Table 2)
# --------------------------------------------------------------------------- #
@dataclass
class SelectionReport:
    method: str
    suite: str
    n_selected: int
    n_total: int
    exec_time_s: float  # total runtime of the selected tests
    exec_time_pct: float  # vs. retest-all (Fig. 6)
    risk_coverage_pct: float  # Fig. 4
    fault_detection_pct: float  # Fig. 5: failures in the evaluation run caught
    faults_found: int
    faults_total: int
    optimizer_time_s: float
    fitness: float

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def evaluate_selection(
    method: str,
    suite: TestSuite,
    mask: np.ndarray,
    eval_run: np.ndarray,
    objective: SelectionObjective,
    optimizer_time_s: float = 0.0,
) -> SelectionReport:
    """Score a selection on a run it has not seen (the held-out run)."""
    m = np.asarray(mask, dtype=bool)
    failing = np.asarray(eval_run) == FAIL
    n_faults = int(failing.sum())
    found = int((failing & m).sum())
    total_t = suite.runtime.sum()
    return SelectionReport(
        method=method,
        suite=suite.name,
        n_selected=int(m.sum()),
        n_total=suite.n_tests,
        exec_time_s=float(suite.runtime[m].sum()),
        exec_time_pct=float(100 * suite.runtime[m].sum() / total_t),
        risk_coverage_pct=float(100 * suite.risk[m].sum() / suite.risk.sum()) if suite.risk.sum() else 0.0,
        fault_detection_pct=float(100 * found / n_faults) if n_faults else 100.0,
        faults_found=found,
        faults_total=n_faults,
        optimizer_time_s=float(optimizer_time_s),
        fitness=objective(m),
    )
