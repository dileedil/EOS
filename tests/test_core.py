import json
from pathlib import Path

import numpy as np
import pytest

from eosa_devops.baselines import greedy_selection, random_selection, retest_all
from eosa_devops.cli import main
from eosa_devops.data import (FAIL, NOT_RUN, PASS, generate_synthetic_suites, load_history_csv,
                              load_tfs_export, parse_status, save_history_csv)
from eosa_devops.eosa import EOSA, EOSAConfig, binary_eosa
from eosa_devops.metrics import (SelectionObjective, cfr_literal, evaluate_selection, failure_rate,
                                 historical_test_matrix, recency_weights)

DATA = Path(__file__).resolve().parents[1] / "data"


# ----------------------------------------------------------------- data ---
def test_parse_status():
    assert parse_status("Pass") == PASS and parse_status(" pass ") == PASS
    assert parse_status("Fail") == FAIL
    assert parse_status("Not Executed") == NOT_RUN and parse_status("Suspended") == NOT_RUN


def test_load_original_tfs_export():
    with pytest.warns(UserWarning, match="synthetic"):
        s = load_tfs_export([DATA / "TestCase.csv"])
    assert s.n_tests == 13 and s.n_runs == 2  # 13 tests listed twice
    assert s.runtime_synthetic and s.risk_synthetic
    j = s.test_ids.index("test2 | user validation")
    assert list(s.history[:, j]) == [FAIL, FAIL]
    j = s.test_ids.index("test8 | location")
    assert list(s.history[:, j]) == [NOT_RUN, NOT_RUN]


def test_tfs_export_uses_duration_and_priority(tmp_path):
    f = tmp_path / "e.csv"
    f.write_text("Title,Expected,Outcome,Duration,Priority\nA,x,Passed,3.5,1\nB,y,Failed,2,4\n")
    s = load_tfs_export([f])
    assert not s.runtime_synthetic and not s.risk_synthetic
    assert np.allclose(s.runtime, [3.5, 2.0]) and np.allclose(s.risk, [1.0, 0.25])


def test_history_roundtrip(tmp_path):
    suites = generate_synthetic_suites(2, 10, 4, seed=1)
    save_history_csv(suites, tmp_path / "h.csv")
    back = load_history_csv(tmp_path / "h.csv")
    assert [b.name for b in back] == ["S1", "S2"]
    for a, b in zip(suites, back):
        assert np.array_equal(a.history, b.history)
        assert np.allclose(a.runtime, b.runtime) and np.allclose(a.risk, b.risk)


def test_synthetic_is_seeded():
    a, b = generate_synthetic_suites(seed=7), generate_synthetic_suites(seed=7)
    assert all(np.array_equal(x.history, y.history) for x, y in zip(a, b))
    assert len(a) == 5 and a[0].n_tests == 100 and a[0].n_runs == 6


# -------------------------------------------------------------- metrics ---
def test_eq1_and_eq2():
    htm = historical_test_matrix(np.array([[1, -1, 1], [-1, -1, 1]]))
    nu = recency_weights(2, "uniform")
    assert np.allclose(cfr_literal(htm, nu), [0.0, -1.0, 1.0])
    assert np.allclose(failure_rate(htm, nu), [0.5, 1.0, 0.0])
    assert np.allclose(failure_rate(htm, nu), (1 - cfr_literal(htm, nu)) / 2)
    with pytest.raises(ValueError):
        historical_test_matrix(np.array([[2]]))


def test_recency_weights_favour_recent_runs():
    w = recency_weights(5, "linear")
    assert np.isclose(w.sum(), 1) and np.all(np.diff(w) > 0)


def test_objective_prefers_fast_failing_risky_tests():
    obj = SelectionObjective(runtime=[1, 10], cfr=[1, 0], risk=[1, 0], time_budget=None)
    assert obj(np.array([1, 0])) < obj(np.array([0, 1]))
    assert obj(np.array([0, 0])) == 1.0  # empty selection is worst


def test_objective_budget_penalty():
    obj = SelectionObjective(runtime=[1, 1], cfr=[1, 1], risk=[1, 1], time_budget=0.5)
    assert obj(np.array([1, 1])) > obj(np.array([1, 0]))


def test_evaluate_selection_counts_faults():
    s = generate_synthetic_suites(1, 4, 2, seed=0)[0]
    obj = SelectionObjective(s.runtime, np.ones(4), s.risk, time_budget=None)
    ev = np.array([FAIL, PASS, FAIL, PASS])
    r = evaluate_selection("x", s, np.array([1, 0, 0, 0], bool), ev, obj)
    assert r.faults_total == 2 and r.faults_found == 1 and r.fault_detection_pct == 50.0


# ----------------------------------------------------------------- EOSA ---
def test_eosa_minimises_sphere():
    res = EOSA(lambda x: float(np.sum(x ** 2)), 5, -5, 5, EOSAConfig(epochs=150, seed=0)).minimize()
    assert res.best_fitness < 0.5
    assert all(a >= b for a, b in zip(res.convergence, res.convergence[1:]))  # monotone
    assert np.all(res.best_position >= -5) and np.all(res.best_position <= 5)


def test_eosa_is_reproducible():
    f = lambda x: float(np.sum((x - 0.3) ** 2))  # noqa: E731
    a = EOSA(f, 4, 0, 1, EOSAConfig(epochs=30, seed=3)).minimize()
    b = EOSA(f, 4, 0, 1, EOSAConfig(epochs=30, seed=3)).minimize()
    assert a.best_fitness == b.best_fitness


def test_eosa_compartments_conserve_population():
    res = EOSA(lambda x: float(np.sum(x)), 3, 0, 1, EOSAConfig(pop_size=30, epochs=40, seed=1)).minimize()
    for row in res.compartment_log:
        assert sum(row[f"n_{k}"] for k in "SIHRVDQ") == 30
        assert np.isclose(sum(row[f"ode_{k}"] for k in "SIHRVDQ"), 1.0)


def test_eosa_config_validation():
    with pytest.raises(ValueError):
        EOSAConfig.from_dict({"not_a_param": 1})
    with pytest.raises(ValueError):
        EOSAConfig(pop_size=1)


def test_binary_eosa_respects_budget_and_beats_random():
    s = generate_synthetic_suites(1, 60, 6, seed=5)[0]
    obj = SelectionObjective.from_suite(s, s.history[:-1], time_budget=0.4)
    mask, _ = binary_eosa(obj, s.n_tests, EOSAConfig(epochs=200, seed=0))
    assert obj.components(mask)["time"] <= 0.4 + 1e-9
    assert obj(mask) < obj(random_selection(obj, seed=0))
    ls_mask, _ = binary_eosa(obj, s.n_tests, EOSAConfig(epochs=200, seed=0), local_search=True)
    assert obj(ls_mask) <= obj(mask)


def test_baselines():
    s = generate_synthetic_suites(1, 30, 4, seed=2)[0]
    obj = SelectionObjective.from_suite(s, s.history[:-1], time_budget=0.5)
    assert retest_all(obj).all()
    for m in (random_selection(obj, 0), greedy_selection(obj)):
        assert obj.components(m)["time"] <= 0.5 + 1e-9


# ------------------------------------------------------------------ CLI ---
def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "res"
    assert main(["--suites", "2", "--tests", "20", "--epochs", "20", "--out", str(out)]) == 0
    for f in ("results.csv", "run_info.json", "eosa_convergence.csv", "selected_S1.csv",
              "fig4_risk_coverage.png", "fig5_fault_detection.png", "fig6_execution_time.png"):
        assert (out / f).exists(), f
    assert "EOSA" in capsys.readouterr().out
    assert json.loads((out / "run_info.json").read_text())["config"]["eosa"]["epochs"] == 20


def test_cli_on_original_csv(tmp_path):
    assert main(["--tfs-export", str(DATA / "TestCase.csv"), "--epochs", "20", "--no-plots",
                 "--out", str(tmp_path)]) == 0
    assert (tmp_path / "results.csv").read_text().count("\n") == 6  # header + 5 methods
