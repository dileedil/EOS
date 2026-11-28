"""Ebola Optimization Search Algorithm (EOSA), Sect. 3.2 / Algorithm 1.

Follows the paper's equations (3)-(14), which come from Oyelade & Ezugwu
(2021, ref. [22]). Where the printed equations are ambiguous, the choice made
here is stated in the comment next to the code (see also CHANGES.md).

Population model
----------------
Each of the N individuals is a candidate solution (a point in [lb, ub]^d) and
is in exactly one compartment:

    S  susceptible     I  infected      H  hospitalised   R  recovered
    V  vaccinated      D  dead          Q  quarantined

Only infected individuals search: they move (Eq. 3-5) and infect
susceptibles, who are placed near their infector. Every epoch, infected
individuals leave I at the rates that appear as inflow terms in Eqs. (10)-(14)
and later return to S at the outflow rates of the same equations. Dead
individuals are buried (rate rho) and replaced by newly recruited, randomly
initialised susceptibles (Eq. 6). Eqs. (8)-(14) are also integrated
(Euler) on population fractions and logged so the epidemic curve can be
inspected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

S, I, H, R, V, D, Q = range(7)
COMPARTMENTS = ("S", "I", "H", "R", "V", "D", "Q")


@dataclass
class EOSAConfig:
    pop_size: int = 100
    epochs: int = 500
    # --- movement, Eqs. (3)-(5) -------------------------------------------
    gamma: float = 1.0  # scalar displacement factor in Eq. (3)
    W: float = 0.1  # short movement distance (exploitation), Eq. (4)
    V: float = 0.5  # average neighbourhood distance (exploration), Eq. (5)
    neighbourhood: float = 0.5  # nr > this  -> exploration (Sect. 3.2)
    max_new_infections: int = 3  # infections per spreader when exploring
    # --- ODE rates, Eqs. (8)-(14) (symbols as in the paper) ---------------
    pi: float = 0.1  # recruitment / quarantine inflow rate
    alpha1: float = 0.1  # contact rate with infected / hospitalisation & vaccination inflow
    alpha2: float = 0.1  # contact rate with pathogen in environment
    alpha3: float = 0.1  # contact rate with dead
    alpha4: float = 0.1  # contact rate with recovered
    PE: float = 0.1  # environmental pathogen level
    Gamma: float = 0.1  # disease death rate
    beta: float = 0.1  # recovery rate
    lam: float = 0.1  # natural death rate (lambda)
    omega: float = 0.1  # discharge rate from H / V
    rho: float = 0.1  # burial rate
    zeta: float = 0.1  # release rate from quarantine
    dt: float = 1.0  # time step per epoch for the compartment flows
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.pop_size < 2:
            raise ValueError("pop_size must be >= 2")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        rates = [self.pi, self.alpha1, self.beta, self.Gamma]
        if self.dt * (2 * self.alpha1 + self.beta + self.Gamma + self.pi) > 1:
            raise ValueError("dt * (2*alpha1 + beta + Gamma + pi) must be <= 1 (exit probabilities from I)")
        if any(r < 0 for r in rates):
            raise ValueError("rates must be non-negative")

    @classmethod
    def from_dict(cls, d: Dict) -> "EOSAConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown EOSA parameters: {sorted(unknown)}")
        return cls(**d)


@dataclass
class EOSAResult:
    best_position: np.ndarray
    best_fitness: float
    convergence: List[float]
    n_evaluations: int
    compartment_log: List[Dict[str, float]] = field(default_factory=list)
    config: Dict = field(default_factory=dict)


class EOSA:
    """Minimise ``fn`` over the box [lb, ub]^n_dims."""

    def __init__(
        self,
        fn: Callable[[np.ndarray], float],
        n_dims: int,
        lb: float | np.ndarray = 0.0,
        ub: float | np.ndarray = 1.0,
        config: Optional[EOSAConfig] = None,
    ) -> None:
        self.fn = fn
        self.d = int(n_dims)
        self.lb = np.broadcast_to(np.asarray(lb, dtype=float), (self.d,)).copy()
        self.ub = np.broadcast_to(np.asarray(ub, dtype=float), (self.d,)).copy()
        if np.any(self.ub <= self.lb):
            raise ValueError("ub must be greater than lb in every dimension")
        self.cfg = config or EOSAConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.n_evals = 0

    # ------------------------------------------------------------------ #
    def _eval(self, x: np.ndarray) -> float:
        self.n_evals += 1
        return float(self.fn(x))

    def _init_individual(self) -> np.ndarray:
        # Eq. (6) is printed as M + rand*(UP + LO); the standard (and intended)
        # form LO + rand*(UP - LO) is used so individuals lie inside the bounds.
        return self.lb + self.rng.random(self.d) * (self.ub - self.lb)

    def _displacement(self, x: np.ndarray, gbest: np.ndarray, explore: bool) -> np.ndarray:
        # Eqs. (4)/(5): L = W*rand + L(BestInd)  or  V*rand + L(BestInd).
        # rand is drawn in [-1, 1] and scaled to the search range so movement
        # can go in any direction; L(BestInd) is the pull towards the best
        # individual, r * (gbest - x).
        step = self.cfg.V if explore else self.cfg.W
        rand = self.rng.uniform(-1.0, 1.0, self.d) * (self.ub - self.lb)
        return step * rand + self.rng.random(self.d) * (gbest - x)

    def _move(self, x: np.ndarray, gbest: np.ndarray, explore: bool) -> np.ndarray:
        # Eq. (3): l_{t+1} = l_t + gamma * L
        return np.clip(x + self.cfg.gamma * self._displacement(x, gbest, explore), self.lb, self.ub)

    def _ode(self, f: Dict[str, float]) -> Dict[str, float]:
        """Right-hand sides of Eqs. (8)-(14) on population fractions."""
        c = self.cfg
        Sc, In, Hs, Rc, Vc, De, Qu = (f[k] for k in COMPARTMENTS)
        contact = c.alpha1 * In + c.alpha3 * De + c.alpha4 * Rc
        return {
            "I": (contact + c.alpha2 * c.PE * c.gamma) * Sc - (c.Gamma + c.beta) * In - c.lam * Sc,  # (8)
            "S": c.pi - (contact + c.alpha2 * c.PE) * Sc - (c.lam * Sc + c.Gamma * In),  # (9)
            "H": c.alpha1 * In - (c.beta + c.omega) * Hs,  # (10)
            "R": c.beta * In - c.Gamma * Rc,  # (11)
            "V": c.alpha1 * In - (c.beta + c.omega) * Vc,  # (12)
            "D": (c.lam * Sc + c.Gamma * In) - c.rho * De,  # (13)
            "Q": (c.pi * In - (c.beta * Rc + c.Gamma * De)) - c.zeta * Qu,  # (14)
        }

    # ------------------------------------------------------------------ #
    def minimize(self) -> EOSAResult:
        c, rng, N = self.cfg, self.rng, self.cfg.pop_size
        self.n_evals = 0

        # Algorithm 1: initialise population (Eq. 6) and evaluate fitness
        X = np.array([self._init_individual() for _ in range(N)])
        fit = np.array([self._eval(x) for x in X])
        status = np.full(N, S)
        status[rng.integers(N)] = I  # index case

        g = int(np.argmin(fit))
        gbest, gbest_f = X[g].copy(), float(fit[g])
        frac = {k: 0.0 for k in COMPARTMENTS}
        frac["S"], frac["I"] = (N - 1) / N, 1 / N
        curve, log = [], []

        for _ in range(c.epochs):
            infected = np.flatnonzero(status == I)
            if infected.size == 0:
                # Algorithm 1 stops when no one is infected; to use the full
                # epoch budget a new index case is seeded next to the best.
                sus = np.flatnonzero(status == S)
                k = int(rng.choice(sus)) if sus.size else int(rng.integers(N))
                X[k] = self._move(gbest, gbest, explore=False)
                fit[k] = self._eval(X[k])
                status[k] = I
                infected = np.array([k])

            for k in rng.permutation(infected):
                explore = rng.random() > c.neighbourhood
                # infected individual moves (Eq. 3); kept only if better
                cand = self._move(X[k], gbest, explore)
                fc = self._eval(cand)
                if fc < fit[k]:
                    X[k], fit[k] = cand, fc
                # it infects susceptibles nearby (more when travelling far)
                sus = np.flatnonzero(status == S)
                if sus.size:
                    n_new = int(rng.integers(1, c.max_new_infections + 1)) if explore else 1
                    for j in rng.choice(sus, size=min(n_new, sus.size), replace=False):
                        X[j] = self._move(X[k], gbest, explore)
                        fit[j] = self._eval(X[j])
                        status[j] = I

            # Eq. (7): current best among infected vs. global best (keep better)
            inf_idx = np.flatnonzero(status == I)
            cb = inf_idx[np.argmin(fit[inf_idx])]
            if fit[cb] < gbest_f:
                gbest, gbest_f = X[cb].copy(), float(fit[cb])

            self._update_compartments(X, fit, status)

            # Eqs. (8)-(14) integrated on fractions (logged)
            dd = self._ode(frac)
            frac = {k: max(0.0, frac[k] + c.dt * dd[k]) for k in COMPARTMENTS}
            tot = sum(frac.values()) or 1.0
            frac = {k: v / tot for k, v in frac.items()}
            log.append({**{f"ode_{k}": v for k, v in frac.items()},
                        **{f"n_{k}": int((status == i).sum()) for i, k in enumerate(COMPARTMENTS)}})
            curve.append(gbest_f)

        return EOSAResult(gbest, gbest_f, curve, self.n_evals, log, asdict(c))

    def _update_compartments(self, X: np.ndarray, fit: np.ndarray, status: np.ndarray) -> None:
        """Agent-level flows matching the I-inflow / outflow terms of Eqs. (10)-(14)."""
        c, rng, dt = self.cfg, self.rng, self.cfg.dt
        # leave I: H (alpha1), V (alpha1), R (beta), D (Gamma), Q (pi)
        inf = np.flatnonzero(status == I)
        if inf.size:
            p = np.array([c.alpha1, c.alpha1, c.beta, c.Gamma, c.pi]) * dt
            dest = np.array([H, V, R, D, Q])
            u = rng.random(inf.size)
            edges = np.cumsum(p)
            for e, lo, hi in zip(dest, np.r_[0, edges[:-1]], edges):
                status[inf[(u >= lo) & (u < hi)]] = e
        # return to S: H, V (beta + omega), R (Gamma), Q (zeta)
        for comp, rate in ((H, c.beta + c.omega), (V, c.beta + c.omega), (R, c.Gamma), (Q, c.zeta)):
            idx = np.flatnonzero(status == comp)
            status[idx[rng.random(idx.size) < min(1.0, rate * dt)]] = S
        # D: buried at rate rho and replaced by a newly recruited individual (Eq. 6)
        dead = np.flatnonzero(status == D)
        for j in dead[rng.random(dead.size) < min(1.0, c.rho * dt)]:
            X[j] = self._init_individual()
            fit[j] = self._eval(X[j])
            status[j] = S
        # never leave the population without a spreader
        sus = np.flatnonzero(status == S)
        if not np.any(status == I) and sus.size:
            status[sus[np.argmin(fit[sus])]] = I


def binary_eosa(objective: Callable[[np.ndarray], float], n_dims: int,
                config: Optional[EOSAConfig] = None, threshold: float = 0.5,
                local_search: bool = False):
    """Run EOSA on a 0/1 selection problem: test j is selected if x_j > threshold.

    ``local_search=True`` adds a bit-flip hill climb on EOSA's best solution
    (an extension, not part of the paper; reported as method "EOSA+LS").
    """
    opt = EOSA(lambda x: objective(x > threshold), n_dims, 0.0, 1.0, config)
    res = opt.minimize()
    mask = res.best_position > threshold
    if local_search:
        mask, f, n = bit_flip_local_search(objective, mask)
        res.best_fitness = min(res.best_fitness, f)
        res.n_evaluations += n
    return mask, res


def bit_flip_local_search(objective: Callable[[np.ndarray], float], mask: np.ndarray,
                          max_passes: int = 50):
    """First-improvement hill climb over single flips and add/remove swaps."""
    mask = np.asarray(mask, dtype=bool).copy()
    best, n_evals = objective(mask), 1
    for _ in range(max_passes):
        improved = False
        for j in range(mask.size):  # single flips
            mask[j] = ~mask[j]
            f = objective(mask)
            n_evals += 1
            if f < best - 1e-12:
                best, improved = f, True
            else:
                mask[j] = ~mask[j]
        on, off = np.flatnonzero(mask), np.flatnonzero(~mask)
        for a in on:  # swap one selected test for one unselected test
            for b in off:
                mask[a], mask[b] = False, True
                f = objective(mask)
                n_evals += 1
                if f < best - 1e-12:
                    best, improved = f, True
                    break
                mask[a], mask[b] = True, False
            else:
                continue
            break
        if not improved:
            break
    return mask, best, n_evals
