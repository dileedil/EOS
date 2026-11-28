# EOSA test-case selection for DevOps / CI

Python implementation of

> S. R. DileepKumar and J. Mathew, **"Ebola optimization search algorithm for the
> enhancement of devops and cycle time reduction"**, *Int. J. Inf. Technol.* (2023).
> https://doi.org/10.1007/s41870-023-01217-7

Given the pass/fail history, execution time and risk index of every test case,
the Ebola Optimization Search Algorithm (EOSA) selects a subset S' that
**minimises execution time** and **maximises cumulative failure rate (CFR)** and
**risk coverage** (Eq. 15). The selection is then scored on a run it has not seen.

## Quick start (Windows, macOS, Linux; Python ≥ 3.8)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run.py                                   # synthetic experiment: 5 suites x 100 tests (Sect. 4)
python run.py --tfs-export data/TestCase.csv    # your original TFS export
python run.py --history data/example_history.csv
```

Optional: `pip install -e .` installs the package and adds an `eosa-devops` command.
Tests: `pip install -r requirements-dev.txt` and then `pytest`.

Only **NumPy** and **Matplotlib** are required. The full synthetic experiment takes
about 3 seconds on a laptop CPU, and no GPU is needed.

## Command-line options

| Option | Meaning |
|---|---|
| `--synthetic` | seeded synthetic data (the default when no input is given) |
| `--history FILE` | tidy CSV (format below) |
| `--tfs-export FILE [FILE ...]` | one or more TFS / Azure DevOps test exports |
| `--config FILE` | JSON config; see `config/default.json` |
| `--budget 0.5` | available run time as a fraction of retest-all (`1` = no limit) |
| `--epochs N`, `--seed N` | override the EOSA epochs / random seed |
| `--suites/--tests/--runs` | size of the synthetic data |
| `--save-data FILE` | write the loaded or generated data as a history CSV |
| `--out DIR` | output folder (default `results/`) |
| `--no-plots` | skip the figures |

## Input formats

**1. History CSV** (recommended). One row per test case, with runs ordered oldest to newest:

```csv
suite,test_id,runtime,risk,run_1,run_2,run_3,run_4,run_5,run_6
S1,TC001,12.4,0.65,Pass,Fail,Pass,Pass,Fail,Pass
```

* `runtime`: seconds (D in the paper)
* `risk`: 0–1 risk index (R), assigned by domain experts
* `run_k`: `Pass` / `Fail` / `Not Executed` (or `1` / `-1` / `0`)
* `suite`: optional

**2. TFS export** (like `data/TestCase.csv`). The test key is the first two columns,
and the outcome column is the one whose header mentions pass/fail/outcome. A test
that appears *k* times gives *k* runs, and several files can be passed as successive runs.
If a `Duration` and `Risk`/`Priority` column exist they are used. **If not, seeded
synthetic runtimes and risk values are filled in and a NOTE is printed.** Add those
columns to get meaningful results from real data.

The last run of each suite is held out for scoring. Every earlier run is used as history.

## Outputs (`results/`)

| File | Content |
|---|---|
| `results.csv` | per suite × method: tests selected, execution time %, risk coverage %, fault detection %, optimiser time |
| `selected_<suite>.csv` | every test with its runtime, risk and CFR, a priority rank, and 0/1 per method |
| `fig4_risk_coverage.png`, `fig5_fault_detection.png`, `fig6_execution_time.png` | the paper's Figs. 4–6, recomputed |
| `eosa_convergence.png/.csv` | best fitness per epoch |
| `run_info.json` | the exact config used and any data notes (for reproducibility) |

## Methods compared

* **EOSA**: the paper's method (Eqs. 3–14, Algorithm 1)
* **EOSA+LS**: EOSA followed by a bit-flip local search (an extension, as suggested by
  the paper's future-work note on hybrid techniques). It is not part of the published method.
* **Greedy**: tests ranked by (failure + risk value) / time within the same budget
* **Random**: random tests within the same budget (the paper's Sect. 4.1 comparison)
* **Retest-all**: the paper's baseline

FLC, SPReaD, FAHP and M-AB (Figs. 4–6) are not test-selection algorithms with public
code, so they are not re-implemented.

## Project layout

```
src/eosa_devops/
  data.py        loading TFS exports / history CSVs, synthetic data (Sect. 3.1, 4)
  metrics.py     HTM (Eq. 1), CFR (Eq. 2), weighted-sum fitness (Eq. 15), evaluation
  eosa.py        Ebola Optimization Search Algorithm (Eqs. 3–14, Algorithm 1)
  baselines.py   retest-all, random, greedy
  experiment.py  per-suite optimisation and scoring, result files
  plots.py       Figs. 4–6 and convergence
  cli.py         command line
config/default.json   all parameters
data/                 TestCase.csv (original) and example_history.csv (synthetic)
tests/                pytest suite
run.py                run without installing
```

## Notes on reproducing the paper

The paper's Cisco dataset is not public ("Data availability: not applicable"), so the
synthetic generator reproduces only the *setup* (5 suites, 100 tests, 5 historical runs),
not the published numbers. Table 2's 6.8 s is not directly comparable because the paper
does not specify what was timed. Where the printed equations are ambiguous, the choice
made is listed in **CHANGES.md**.
