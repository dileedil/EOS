"""Figures in the style of Figs. 4-6 of the paper, plus EOSA convergence."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")  # works on servers / machines without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import SelectionReport  # noqa: E402

# fixed categorical order (colour follows the method, never its rank)
METHOD_COLORS = {"EOSA": "#2a78d6", "EOSA+LS": "#eb6834", "Greedy": "#1baf7a", "Random": "#eda100", "Retest-all": "#e87ba4"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

FIGURES = [
    ("risk_coverage_pct", "Risk coverage (%)", "fig4_risk_coverage.png"),
    ("fault_detection_pct", "Fault detection on held-out run (%)", "fig5_fault_detection.png"),
    ("exec_time_pct", "Execution time vs. retest-all (%)", "fig6_execution_time.png"),
]


def _style(ax, ylabel: str) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK, fontsize=10)


def grouped_bar(reports: Sequence[SelectionReport], metric: str, ylabel: str, path: Path) -> None:
    suites = list(dict.fromkeys(r.suite for r in reports))
    methods = list(dict.fromkeys(r.method for r in reports))
    val = {(r.suite, r.method): getattr(r, metric) for r in reports}
    x = np.arange(len(suites))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(suites) + 2), 4.2), dpi=150)
    for k, m in enumerate(methods):
        ys = [val.get((s, m), np.nan) for s in suites]
        bars = ax.bar(x + (k - (len(methods) - 1) / 2) * width, ys, width * 0.92,
                      color=METHOD_COLORS.get(m, "#888888"), label=m, edgecolor="white", linewidth=1)
        ax.bar_label(bars, fmt="%.0f", fontsize=7, color=MUTED, padding=2)
    ax.set_xticks(x, suites)
    ax.set_ylim(0, 112)
    _style(ax, ylabel)
    ax.legend(frameon=False, fontsize=9, ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def convergence_plot(conv: Dict[str, List[float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
    blues = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
    for i, (name, curve) in enumerate(conv.items()):
        ax.plot(np.arange(1, len(curve) + 1), curve, linewidth=2, color=blues[i % len(blues)], label=name)
    _style(ax, "Best fitness (lower is better)")
    ax.set_xlabel("Epoch", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_all_plots(reports: Sequence[SelectionReport], conv: Dict[str, List[float]], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    for metric, label, fname in FIGURES:
        grouped_bar(reports, metric, label, out_dir / fname)
    if conv:
        convergence_plot(conv, out_dir / "eosa_convergence.png")
