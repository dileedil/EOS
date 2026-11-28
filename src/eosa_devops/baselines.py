"""Reference selection strategies.

* retest-all-impacted: the baseline used in Sect. 4.1
* random selection under the same time budget (Sect. 4.1)
* greedy value/time ratio under the same budget (a simple, strong heuristic
  included so the EOSA result can be sanity-checked)

FLC, SPReaD, FAHP and M-AB from Figs. 4-6 are not test-selection algorithms
with public implementations, so they are not re-implemented here.
"""
from __future__ import annotations

import numpy as np

from .metrics import SelectionObjective


def retest_all(objective: SelectionObjective) -> np.ndarray:
    return np.ones(objective.n_dims, dtype=bool)


def _budget(objective: SelectionObjective) -> float:
    return 1.0 if objective.time_budget is None else objective.time_budget


def random_selection(objective: SelectionObjective, seed: int | None = None) -> np.ndarray:
    """Add tests in random order while they fit in the time budget."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(objective.n_dims, dtype=bool)
    used, budget = 0.0, _budget(objective)
    for j in rng.permutation(objective.n_dims):
        if used + objective._t[j] <= budget + 1e-12:
            mask[j] = True
            used += objective._t[j]
    return mask


def greedy_selection(objective: SelectionObjective) -> np.ndarray:
    """Add tests by (failure + risk value) / time while fitness improves and the budget holds."""
    value = objective.w_c * objective._c + objective.w_r * objective._r
    ratio = value / np.maximum(objective._t, 1e-12)
    mask = np.zeros(objective.n_dims, dtype=bool)
    best = objective(mask)
    used, budget = 0.0, _budget(objective)
    for j in np.argsort(-ratio):
        if used + objective._t[j] > budget + 1e-12:
            continue
        mask[j] = True
        f = objective(mask)
        if f < best:
            best, used = f, used + objective._t[j]
        else:
            mask[j] = False
    return mask
