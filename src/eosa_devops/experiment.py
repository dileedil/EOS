"""Run the Sect. 4 experiment: optimise each suite, score on a held-out run."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .baselines import greedy_selection, random_selection, retest_all
from .data import TestSuite
from .eosa import EOSAConfig, binary_eosa
from .metrics import SelectionObjective, SelectionReport, evaluate_selection

DEFAULT_CONFIG: Dict = {
    "seed": 42,
    "objective": {"weights": [1 / 3, 1 / 3, 1 / 3], "time_budget": 0.5, "penalty": 10.0, "cfr_weighting": "linear"},
    "eosa": {"pop_size": 100, "epochs": 500},
    "methods": ["EOSA", "EOSA+LS", "Greedy", "Random", "Retest-all"],
}


def merge_config(user: Dict | None) -> Dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    for key, val in (user or {}).items():
        if isinstance(val, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(val)
        else:
            cfg[key] = val
    return cfg


def split_history(suite: TestSuite):
    """History = all runs but the last; the last run is used for scoring."""
    if suite.n_runs >= 2:
        return suite.history[:-1], suite.history[-1]
    return suite.history, suite.history[-1]


def run_suite(suite: TestSuite, cfg: Dict, seed: int):
    train, eval_run = split_history(suite)
    oc = cfg["objective"]
    objective = SelectionObjective.from_suite(
        suite, train, weighting=oc["cfr_weighting"], weights=oc["weights"],
        time_budget=oc["time_budget"], penalty=oc["penalty"],
    )
    reports: List[SelectionReport] = []
    masks: Dict[str, np.ndarray] = {}
    convergence = None
    for method in cfg["methods"]:
        t0 = time.perf_counter()
        if method in ("EOSA", "EOSA+LS"):
            mask, res = binary_eosa(objective, suite.n_tests, EOSAConfig.from_dict({**cfg["eosa"], "seed": seed}),
                                    local_search=(method == "EOSA+LS"))
            if method == "EOSA":
                convergence = res.convergence
        elif method == "Greedy":
            mask = greedy_selection(objective)
        elif method == "Random":
            mask = random_selection(objective, seed=seed)
        elif method == "Retest-all":
            mask = retest_all(objective)
        else:
            raise ValueError(f"unknown method '{method}'")
        dt = time.perf_counter() - t0
        masks[method] = mask
        reports.append(evaluate_selection(method, suite, mask, eval_run, objective, dt))
    return reports, masks, convergence, objective


def run_experiment(suites: Sequence[TestSuite], cfg: Dict, out_dir: str | Path, plots: bool = True) -> List[SelectionReport]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_reports: List[SelectionReport] = []
    conv: Dict[str, List[float]] = {}
    for i, suite in enumerate(suites):
        reports, masks, convergence, objective = run_suite(suite, cfg, seed=cfg["seed"] + i)
        all_reports += reports
        if convergence is not None:
            conv[suite.name] = convergence
        _write_selection(out / f"selected_{_safe(suite.name)}.csv", suite, masks, objective)

    _write_reports(out / "results.csv", all_reports)
    if conv:
        _write_convergence(out / "eosa_convergence.csv", conv)
    notes = {s.name: s.notes for s in suites if s.notes}
    (out / "run_info.json").write_text(json.dumps({"config": cfg, "data_notes": notes}, indent=2))
    if plots:
        from .plots import make_all_plots
        make_all_plots(all_reports, conv, out)
    return all_reports


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def _write_reports(path: Path, reports: Sequence[SelectionReport]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(reports[0].as_dict()))
        w.writeheader()
        for r in reports:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.as_dict().items()})


def _write_selection(path: Path, suite: TestSuite, masks: Dict[str, np.ndarray], obj: SelectionObjective) -> None:
    order = np.argsort(-(obj._c * obj.w_c + obj._r * obj.w_r) / obj._t)  # priority order
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["priority", "test_id", "runtime_s", "risk", "cfr"] + list(masks))
        for rank, j in enumerate(order, 1):
            w.writerow([rank, suite.test_ids[j], suite.runtime[j], suite.risk[j], round(obj.cfr[j], 4)]
                       + [int(m[j]) for m in masks.values()])


def _write_convergence(path: Path, conv: Dict[str, List[float]]) -> None:
    names = list(conv)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch"] + names)
        for e in range(max(len(v) for v in conv.values())):
            w.writerow([e + 1] + [round(conv[n][e], 6) if e < len(conv[n]) else "" for n in names])


def format_table(reports: Sequence[SelectionReport]) -> str:
    head = f"{'suite':<14}{'method':<12}{'tests':>9}{'time %':>9}{'risk %':>9}{'faults %':>10}{'opt s':>8}"
    lines = [head, "-" * len(head)]
    for r in reports:
        lines.append(f"{r.suite[:13]:<14}{r.method:<12}{f'{r.n_selected}/{r.n_total}':>9}"
                     f"{r.exec_time_pct:>9.1f}{r.risk_coverage_pct:>9.1f}"
                     f"{f'{r.fault_detection_pct:.1f}':>10}{r.optimizer_time_s:>8.2f}")
    return "\n".join(lines)
