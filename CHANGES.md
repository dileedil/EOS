# Change log: original code → this project

## 1. Problems in the original code (`Testcase.zip`)

| File | Problem | Effect |
|---|---|---|
| `AOA.py`, `test.py` | Contain `OriginalAOA`, the **Arithmetic Optimization Algorithm** copied from `mealpy`, not EOSA. The class is never called. | The paper's algorithm was never run. |
| `AOA.py` → `AOA()` | Prints `ran.randint(15000,24000)` as execution time, `ran.randint(2,5)` as fault detection and `ran.randint(2,5)` as risk coverage. | **The printed "results" were random numbers.** |
| `AOA.py` → `AOA()` | Calls `ran.nextint`, which does not exist in Python's `random`, and loops over `len()` of an int. | Crashes (`AttributeError`) before printing anything. |
| `Preprocess.py` | Only label-encodes the CSV text columns. | No HTM, CFR, runtime or risk is computed. |
| `Run.py` | Opens `Testcase.csv`, but the file is `TestCase.csv`. | Fails on Linux/macOS (case-sensitive file systems). |
| `Run.py` | `import nltk`, never used. | Extra dependency for no reason. |
| all | Requires `mealpy`, no `requirements.txt`, Spyder project files and `__pycache__` committed, no tests. | Not portable. |

## 2. Paper → code

| Paper | Code |
|---|---|
| Sect. 3.1 inputs S, F_s, D, R | `data.TestSuite` (`history`, `runtime`, `risk`) |
| Eq. (1) HTM | `metrics.historical_test_matrix` |
| Eq. (2) CFR | `metrics.cfr_literal` (as printed), `metrics.failure_rate` (used) |
| Eqs. (3)–(5) movement | `EOSA._move`, `EOSA._displacement` |
| Eq. (6) initialisation | `EOSA._init_individual` |
| Eq. (7) best update | `EOSA.minimize` (after each epoch) |
| Eqs. (8)–(14) compartments | `EOSA._ode` (fractions) and `EOSA._update_compartments` (individuals) |
| Algorithm 1 | `EOSA.minimize` |
| Eq. (15) fitness, weighted sum | `metrics.SelectionObjective` |
| Sect. 4.1 retest-all / random baseline | `baselines.retest_all`, `baselines.random_selection` |
| Figs. 4–6 | `plots.py` → `fig4_*.png`, `fig5_*.png`, `fig6_*.png` |

## 3. Interpretations of ambiguous equations

These are choices made where the printed text is unclear or contradictory. Each one
is marked in the source code, and you should check that it matches your intent.

1. **Eq. (1) "Not Executed" / "Suspended"**: Eq. (1) only defines ±1. These are encoded as 0 (no evidence).
2. **Eq. (2) sign**: as printed, CFR = Σ HTM·ν is *larger for passing tests*, so maximising it
   would favour tests that never fail. The code maximises the weighted failure rate
   Σ ν_i [failed] / Σ ν_i = (1 − Eq. 2)/2. ν_i is not defined in the paper, so the
   default is linear recency weights (`cfr_weighting`: `linear` | `uniform` | `exponential`).
3. **Eqs. (4)/(5) L(BestInd)**: implemented as a random pull towards the best individual,
   r·(best − x), plus a random step of size W (exploitation) or V (exploration).
   Exploration is chosen when the neighbourhood draw is > 0.5, as in the text.
4. **Eq. (6)** is printed as `M + rand·(UP + LO)`. The standard `LO + rand·(UP − LO)` is used.
5. **Eq. (7)** as printed returns the *worse* of the two bests. The better one is kept.
6. **Eqs. (8)–(14)** are integrated as printed (Euler step on population fractions; Eq. 12 is
   identical in form to Eq. 10, as in the paper). Individuals leave the infected group at the
   rates of the I-inflow terms (α1 → H and V, β → R, Γ → D, π → Q) and return to S at the
   outflow rates. Dead individuals are buried at rate ρ and replaced by new random individuals.
7. **Algorithm 1 stopping rule** ("while infected ≠ 0"): to use the full epoch budget, a new
   index case is seeded next to the best solution if the infected group empties.
8. **Eq. (15) weighted sum**: f = w_t·T − w_c·C − w_r·R + penalty·max(0, T − budget), each term
   normalised by the retest-all total. Equal weights by default. The budget (default 50% of
   retest-all time) implements "maximised CFR for the available run time".
9. **Binary encoding**: positions lie in [0, 1]^m, and test j is selected when x_j > 0.5.

## 4. Observed behaviour (synthetic data, seed 42)

EOSA cuts execution time to about 40–48% of retest-all, covers 66–73% of the risk, and catches
75–90% of the failures in the held-out run. Random selection under the same budget catches 45–75%.
On fitness (Eq. 15), EOSA reaches about 92% of the greedy heuristic. Eq. (15) with a time budget is close
to a knapsack problem, where ratio-greedy is already near-optimal. EOSA+LS matches greedy.
These are synthetic numbers and do not reproduce the paper's figures.
