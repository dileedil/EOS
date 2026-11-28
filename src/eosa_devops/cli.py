"""Command-line entry point.

Examples
--------
    python run.py                                   # synthetic 5 x 100 experiment (Sect. 4)
    python run.py --tfs-export data/TestCase.csv    # your TFS / Azure DevOps export
    python run.py --history data/example_history.csv
    python run.py --config config/default.json --out results/
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from . import __version__
from .data import generate_synthetic_suites, load_history_csv, load_tfs_export, save_history_csv
from .experiment import format_table, merge_config, run_experiment


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eosa-devops", description="EOSA-based CI test-case selection (DileepKumar & Mathew, 2023)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true", help="use seeded synthetic data (default if no input given)")
    src.add_argument("--history", type=Path, help="tidy CSV: test_id, runtime, risk, run_1..run_n [, suite]")
    src.add_argument("--tfs-export", type=Path, nargs="+", help="one or more TFS test-case exports (e.g. TestCase.csv)")
    p.add_argument("--config", type=Path, help="JSON config (see config/default.json)")
    p.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results/)")
    p.add_argument("--seed", type=int, help="override random seed")
    p.add_argument("--epochs", type=int, help="override EOSA epochs")
    p.add_argument("--budget", type=float, help="time budget as fraction of retest-all (0-1]; 1 = no limit")
    p.add_argument("--suites", type=int, default=5, help="synthetic: number of suites")
    p.add_argument("--tests", type=int, default=100, help="synthetic: tests per suite")
    p.add_argument("--runs", type=int, default=6, help="synthetic: runs per test (last one is held out)")
    p.add_argument("--save-data", type=Path, help="write the loaded/generated data as a history CSV")
    p.add_argument("--no-plots", action="store_true", help="skip figure generation")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = merge_config(json.loads(args.config.read_text()) if args.config else None)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["eosa"]["epochs"] = args.epochs
    if args.budget is not None:
        cfg["objective"]["time_budget"] = None if args.budget >= 1 else args.budget

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if args.history:
            suites = load_history_csv(args.history)
        elif args.tfs_export:
            suites = [load_tfs_export(args.tfs_export, seed=cfg["seed"])]
        else:
            suites = generate_synthetic_suites(args.suites, args.tests, args.runs, seed=cfg["seed"])
    for w in caught:
        print(f"NOTE: {w.message}", file=sys.stderr)

    if args.save_data:
        save_history_csv(suites, args.save_data)
        print(f"data written to {args.save_data}")

    print(f"{len(suites)} suite(s): " + ", ".join(f"{s.name} ({s.n_tests} tests, {s.n_runs} runs)" for s in suites))
    reports = run_experiment(suites, cfg, args.out, plots=not args.no_plots)
    print()
    print(format_table(reports))
    print(f"\nresults written to {args.out.resolve()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
