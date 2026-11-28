"""Loading test-execution data (Sect. 3.1 of the paper).

The paper's inputs for every test case s_i in a suite S are:

* the pass/fail history over the previous n runs  -> HTM (Eq. 1)
* the debugging / execution time D = {d_1..d_m}
* the risk index R = {r_1..r_m} (assigned by domain experts)

Three sources are supported:

1. ``load_history_csv``  - a tidy CSV with one row per test case
   (columns: ``test_id, runtime, risk, run_1 .. run_n`` and optional ``suite``).
2. ``load_tfs_export``   - one or more TFS / Azure DevOps test-case exports in
   the format of the original ``TestCase.csv`` (step, expected, actual,
   outcome). A test case that appears k times is treated as k successive runs.
3. ``generate_synthetic_suites`` - seeded synthetic data matching the
   experimental setup of Sect. 4 (5 suites x 100 tests x 5 historical runs).
"""
from __future__ import annotations

import csv
import re
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

PASS, FAIL, NOT_RUN = 1, -1, 0


def parse_status(value: str) -> int:
    """Map an outcome string to the HTM encoding of Eq. (1).

    Pass -> +1, Fail -> -1. "Not executed", "Suspended", "Blocked" and empty
    values are not defined in Eq. (1); they are encoded as 0 (no evidence).
    """
    v = str(value).strip().lower()
    if v in {"pass", "passed", "p", "1", "+1", "ok", "success", "succeeded"}:
        return PASS
    if v in {"fail", "failed", "f", "-1", "failure", "error"}:
        return FAIL
    return NOT_RUN


@dataclass
class TestSuite:
    """One test suite S with its history, runtimes and risk indexes."""

    name: str
    test_ids: List[str]
    history: np.ndarray  # shape (n_runs, m), values in {+1, -1, 0}  (HTM, Eq. 1)
    runtime: np.ndarray  # shape (m,), seconds                        (D)
    risk: np.ndarray  # shape (m,), in [0, 1]                         (R)
    runtime_synthetic: bool = False
    risk_synthetic: bool = False
    notes: List[str] = field(default_factory=list)

    __test__ = False  # stop pytest from collecting this class

    def __post_init__(self) -> None:
        self.history = np.asarray(self.history, dtype=int)
        self.runtime = np.asarray(self.runtime, dtype=float)
        self.risk = np.asarray(self.risk, dtype=float)
        if self.history.ndim != 2:
            raise ValueError("history must be 2-D (n_runs x m)")
        m = len(self.test_ids)
        if self.history.shape[1] != m or self.runtime.shape != (m,) or self.risk.shape != (m,):
            raise ValueError(
                f"suite '{self.name}': inconsistent sizes (tests={m}, "
                f"history={self.history.shape}, runtime={self.runtime.shape}, risk={self.risk.shape})"
            )
        if m == 0:
            raise ValueError(f"suite '{self.name}' has no test cases")
        if np.any(self.runtime <= 0):
            raise ValueError(f"suite '{self.name}': runtimes must be > 0")

    @property
    def n_tests(self) -> int:
        return len(self.test_ids)

    @property
    def n_runs(self) -> int:
        return self.history.shape[0]


# --------------------------------------------------------------------------- #
# 1. Tidy history CSV
# --------------------------------------------------------------------------- #
def load_history_csv(path: str | Path) -> List[TestSuite]:
    """Read ``test_id, runtime, risk, run_1..run_n[, suite]``.

    ``run_*`` columns are ordered oldest -> newest. Values may be Pass/Fail
    strings or +1/-1/0. If a ``suite`` column exists, one TestSuite is
    returned per suite value.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file")
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        for req in ("test_id", "runtime", "risk"):
            if req not in cols:
                raise ValueError(f"{path}: missing required column '{req}'")
        run_cols = [cols[c] for c in cols if re.fullmatch(r"run[_ ]?\d+", c)]
        run_cols.sort(key=_run_sort_key)
        if not run_cols:
            raise ValueError(f"{path}: no run_* columns with pass/fail history")
        groups: "OrderedDict[str, list]" = OrderedDict()
        for row in reader:
            suite = row.get(cols.get("suite", ""), "") or path.stem
            groups.setdefault(suite, []).append(row)

    suites = []
    for name, rows in groups.items():
        suites.append(
            TestSuite(
                name=str(name),
                test_ids=[r[cols["test_id"]].strip() for r in rows],
                history=np.array([[parse_status(r[c]) for r in rows] for c in run_cols]),
                runtime=np.array([float(r[cols["runtime"]]) for r in rows]),
                risk=np.clip([float(r[cols["risk"]]) for r in rows], 0.0, 1.0),
            )
        )
    return suites


def _run_sort_key(col: str):
    digits = "".join(ch for ch in col if ch.isdigit())
    return int(digits) if digits else 0


# --------------------------------------------------------------------------- #
# 2. TFS / Azure DevOps test-case export (format of the original TestCase.csv)
# --------------------------------------------------------------------------- #
_STATUS_HINTS = ("pass", "fail", "outcome", "status", "result state")
_RUNTIME_HINTS = ("duration", "runtime", "run time", "execution time", "time")
_RISK_HINTS = ("risk", "priority", "severity")


def _find_col(header: Sequence[str], hints: Iterable[str], exclude: Iterable[int] = ()) -> Optional[int]:
    low = [h.strip().lower() for h in header]
    for hint in hints:
        for i, h in enumerate(low):
            if i not in exclude and hint in h:
                return i
    return None


def load_tfs_export(
    paths: Sequence[str | Path],
    name: Optional[str] = None,
    seed: int = 0,
) -> TestSuite:
    """Read one or more TFS-style test exports into a single TestSuite.

    * The test-case key is the first two columns (step + expected result).
    * The outcome column is the one whose header mentions pass/fail/outcome.
    * A test appearing k times (in one file or across files) gives k runs,
      in file order. Tests with fewer occurrences are padded with 0 (not run).
    * Optional duration and risk/priority columns are used when present;
      otherwise seeded synthetic values are generated and the suite is flagged.
    """
    paths = [Path(p) for p in paths]
    occurrences: "OrderedDict[str, list]" = OrderedDict()
    runtimes: dict = {}
    risks: dict = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
        if len(rows) < 2:
            raise ValueError(f"{path}: needs a header row and at least one test row")
        header, body = rows[0], rows[1:]
        st = _find_col(header, _STATUS_HINTS)
        if st is None:
            st = len(header) - 1  # original export: outcome is the last column
        rt = _find_col(header, _RUNTIME_HINTS, exclude={st})
        rk = _find_col(header, _RISK_HINTS, exclude={st})
        for r in body:
            r = r + [""] * (len(header) - len(r))
            key = " | ".join(c.strip() for c in r[:2]) if st >= 2 else r[0].strip()
            occurrences.setdefault(key, []).append(parse_status(r[st]))
            if rt is not None and r[rt].strip():
                runtimes[key] = float(r[rt])
            if rk is not None and r[rk].strip():
                risks[key] = _parse_risk(r[rk])

    ids = list(occurrences)
    n_runs = max(len(v) for v in occurrences.values())
    history = np.zeros((n_runs, len(ids)), dtype=int)
    for j, k in enumerate(ids):
        seq = occurrences[k]
        history[n_runs - len(seq):, j] = seq  # align most recent runs at the end

    rng = np.random.default_rng(seed)
    notes = []
    rt_syn = len(runtimes) < len(ids)
    rk_syn = len(risks) < len(ids)
    runtime = np.array([runtimes.get(k, np.nan) for k in ids])
    risk = np.array([risks.get(k, np.nan) for k in ids])
    if rt_syn:
        fill = np.round(rng.lognormal(mean=2.5, sigma=0.6, size=len(ids)), 2)
        runtime = np.where(np.isnan(runtime), fill, runtime)
        notes.append("runtime column missing -> synthetic runtimes (seeded) were used")
    if rk_syn:
        fill = np.round(rng.beta(2.0, 3.0, size=len(ids)), 3)
        risk = np.where(np.isnan(risk), fill, risk)
        notes.append("risk column missing -> synthetic risk indexes (seeded) were used")
    if n_runs < 2:
        notes.append("only one run per test -> history and evaluation use the same run")
    for n in notes:
        warnings.warn(f"[{name or paths[0].stem}] {n}", stacklevel=2)

    return TestSuite(
        name=name or paths[0].stem,
        test_ids=ids,
        history=history,
        runtime=runtime,
        risk=np.clip(risk, 0, 1),
        runtime_synthetic=rt_syn,
        risk_synthetic=rk_syn,
        notes=notes,
    )


def _parse_risk(value: str) -> float:
    v = value.strip().lower()
    words = {"critical": 1.0, "high": 0.8, "medium": 0.5, "low": 0.2}
    if v in words:
        return words[v]
    x = float(v)
    if x > 1:  # e.g. TFS priority 1 (highest) .. 4 (lowest)
        return float(np.clip((5 - x) / 4, 0, 1))
    return x


# --------------------------------------------------------------------------- #
# 3. Synthetic data (Sect. 4: five suites, 100 tests, five consecutive runs)
# --------------------------------------------------------------------------- #
def generate_synthetic_suites(
    n_suites: int = 5,
    n_tests: int = 100,
    n_runs: int = 6,
    seed: int = 42,
) -> List[TestSuite]:
    """Seeded synthetic CI data.

    ``n_runs`` includes the final run that is held out for evaluation, so the
    default (6) gives the paper's five historical runs plus one to score on.

    Failure model: each test has a latent fault-proneness that grows with its
    risk index; a test that failed in the previous run is more likely to fail
    again (failures cluster, as in real CI logs). About 3 % of executions are
    'not executed'.
    """
    rng = np.random.default_rng(seed)
    suites = []
    for s in range(n_suites):
        risk = np.round(rng.beta(2.0, 3.0, n_tests), 3)
        runtime = np.round(rng.lognormal(mean=2.5, sigma=0.8, size=n_tests), 2)
        base = np.clip(0.02 + 0.25 * risk**2 + rng.normal(0, 0.03, n_tests), 0.0, 0.6)
        flaky = rng.random(n_tests) < 0.15
        base[flaky] += 0.2
        hist = np.empty((n_runs, n_tests), dtype=int)
        prev_fail = np.zeros(n_tests, dtype=bool)
        for t in range(n_runs):
            p = np.clip(np.where(prev_fail, base + 0.45, base), 0, 0.95)
            fail = rng.random(n_tests) < p
            row = np.where(fail, FAIL, PASS)
            row[rng.random(n_tests) < 0.03] = NOT_RUN
            hist[t] = row
            prev_fail = fail
        suites.append(
            TestSuite(
                name=f"S{s + 1}",
                test_ids=[f"S{s + 1}_TC{j + 1:03d}" for j in range(n_tests)],
                history=hist,
                runtime=runtime,
                risk=risk,
                runtime_synthetic=True,
                risk_synthetic=True,
                notes=["synthetic data"],
            )
        )
    return suites


def save_history_csv(suites: Sequence[TestSuite], path: str | Path) -> None:
    """Write suites in the tidy history format read by ``load_history_csv``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_runs = max(s.n_runs for s in suites)
    names = {PASS: "Pass", FAIL: "Fail", NOT_RUN: "Not Executed"}
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["suite", "test_id", "runtime", "risk"] + [f"run_{i + 1}" for i in range(n_runs)])
        for s in suites:
            pad = n_runs - s.n_runs
            for j, tid in enumerate(s.test_ids):
                runs = ["Not Executed"] * pad + [names[int(v)] for v in s.history[:, j]]
                w.writerow([s.name, tid, s.runtime[j], s.risk[j]] + runs)
