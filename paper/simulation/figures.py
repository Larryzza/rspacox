#!/usr/bin/env python3
"""Simulation figures of the paper (Figs 1-3 and Supplementary Figs S1 and S2).

    python simulation/figures.py [--results DIR]

Reads the replicate estimates and ``summary/metrics.csv`` (run ``summarize.py`` first) and
writes PDF files to ``results/simulation/figures/``. Each figure has one panel per setting,
titled with the setting and a short description; the captions of the paper give the inputs
of the prediction rules.

- ``figure1_distributions.pdf``: estimates of the X1 coefficient, n = 500, m = 3000 and 25%
  censoring;
- ``figure2_coverage.pdf``: coverage of beta_tau^* for the X1 coefficient, n = 200 and 500,
  m = 3000 and 25% censoring;
- ``figure3_mse_ratios.pdf``: mean squared error ratios of the labelled-only estimator to
  RSPA-Cox for the X1 coefficient against m, for n = 200 and 500 and 25% censoring;
- ``figureS1_coverage_25.pdf``, ``figureS2_coverage_50.pdf``: coverage for both
  coefficients, n = 200 and 500, m = 3000, at 25% and 50% censoring.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import TITLES  # noqa: E402
from summarize import RESULTS, load  # noqa: E402

INK, MUTED, GRID, GRAY = "#0b0b0b", "#52514e", "#e6e5e1", "#6b6a65"
RULE_STYLE = {"labelled": (GRAY, "o"), "rule1": ("#2a78d6", "s"), "rule2": ("#1baf7a", "D"),
              "joint": ("#eb6834", "P")}
MARKER_SIZE = {"o": 6, "s": 6, "D": 5.5, "P": 7.5}
SERIES = [("labelled", "Labelled only", False), ("rspa_rule1", "Rule 1", True),
          ("rspa_rule2", "Rule 2", True), ("rspa_joint", "Joint", True)]
DESCRIPTIONS = {"s1": "correctly specified", "s2": "non-proportional hazards",
                "s3": "omitted covariates", "s4": "nonlinear effects"}
SETTINGS = ("s1", "s2", "s3", "s4")
MSE_TICK_STEP = {"s1": 0.3}  # grid of the mean squared error axis from 1.0; others choose a step
COVERAGE_LIMITS, COVERAGE_TICKS = (0.90, 1.00), (0.90, 0.92, 0.94, 0.96, 0.98, 1.00)
DASH = (0, (5, 3))


def _style_of(method: str) -> tuple[str, str]:
    return RULE_STYLE[method.split("_")[-1]]


def _style(axis) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelcolor=INK)


def _setup() -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans"})


def _panel_title(axis, k: int, setting: str, offset: float = 5) -> None:
    axis.annotate(f"({'abcd'[k]}) {TITLES[setting]}: {DESCRIPTIONS[setting]}", xy=(0, 1),
                  xycoords="axes fraction", xytext=(0, offset), textcoords="offset points",
                  fontsize=9, fontweight="bold", color=INK, ha="left", va="bottom")


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _marker_handle(method: str, label: str, filled: bool, line: bool = False) -> Line2D:
    color, marker = _style_of(method)
    return Line2D([], [], color=color, marker=marker, linewidth=1.8 if line else 0,
                  markersize=MARKER_SIZE[marker], markerfacecolor=color if filled else "white",
                  markeredgecolor="white" if filled else color,
                  markeredgewidth=0.6 if filled else 1.1, label=label)


def _legend(figure, handles) -> None:
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                  bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=2.0)


def _violins(axis, data: pd.DataFrame, setting: str, n: int, m: int, censoring: float,
             coefficient: str) -> None:
    offsets = np.linspace(-0.34, 0.34, len(SERIES))
    width = 0.8 * (offsets[1] - offsets[0])
    cell = data[(data.setting == setting) & (data.n == n) & (data.m == m)
                & np.isclose(data.censoring, censoring) & (data.coefficient == coefficient)
                & (data.message == "")]
    star = cell.star.iloc[0]
    axis.axhline(star, color=INK, linestyle=DASH, linewidth=1.0, zorder=1)
    axis.annotate(f"{star:.2f}", xy=(1.02, star), xycoords=("axes fraction", "data"),
                  va="center", fontsize=7.5, color=INK)
    extent = []
    for x, (method, _, filled) in zip(offsets, SERIES):
        color = _style_of(method)[0]
        values = cell[cell.method == method].estimate.to_numpy()
        extent += [values.min(), values.max()]
        body = axis.violinplot([values], positions=[x], widths=width, showextrema=False)["bodies"][0]
        body.set_facecolor(color if filled else "white")
        body.set_edgecolor(color)
        body.set_linewidth(1.0)
        body.set_alpha(0.9 if filled else 1.0)
        body.set_zorder(3)
        axis.plot(x, values.mean(), marker="o", markersize=2.8, color="white" if filled else color,
                  markeredgecolor=color, markeredgewidth=0.6, zorder=4)
    axis.set_xlim(-0.55, 0.55)
    axis.set_xticks([])
    _style(axis)
    axis.spines["bottom"].set_visible(False)
    low, high = min(extent), max(extent)
    pad = 0.06 * (high - low)
    ticks = MaxNLocator(nbins=6).tick_values(low - pad, high + pad)
    step = ticks[1] - ticks[0]
    axis.set_ylim(ticks[ticks <= low - pad].max() if (ticks <= low - pad).any() else ticks[0] - step,
                  ticks[ticks >= high + pad].min() if (ticks >= high + pad).any() else ticks[-1] + step)


def distributions(data: pd.DataFrame, path: Path, n=500, m=3000, censoring=0.25,
                  coefficient="X1") -> Path:
    """Estimates of one coefficient in Settings 1-4, one panel per setting."""

    _setup()
    figure, axes = plt.subplots(2, 2, figsize=(6.6, 5.4),
                                gridspec_kw={"wspace": 0.3, "hspace": 0.32})
    for k, (axis, setting) in enumerate(zip(axes.flat, SETTINGS)):
        _violins(axis, data, setting, n, m, censoring, coefficient)
        _panel_title(axis, k, setting)
    figure.supylabel(rf"Estimate of $X_{coefficient[1]}$ coefficient", x=0.02, fontsize=9,
                     color=INK)
    figure.subplots_adjust(left=0.1, right=0.95, top=0.94, bottom=0.11)
    handles = [Patch(facecolor="white", edgecolor=GRAY, linewidth=1.1, label="Labelled only")]
    handles += [Patch(facecolor=_style_of(method)[0], edgecolor=_style_of(method)[0], label=label)
                for method, label, filled in SERIES if filled]
    handles.append(Line2D([], [], color=INK, linestyle=DASH, linewidth=1.0, label="Target"))
    _legend(figure, handles)
    return _save(figure, path)


def _mse_lines(axes, metrics: pd.DataFrame, setting: str, censoring: float,
               coefficient: str, sizes=(200, 500), ms=(1000, 3000)) -> None:
    rows = metrics[(metrics.group == "rspa") & np.isclose(metrics.censoring, censoring)
                   & (metrics.coefficient == coefficient) & (metrics.setting == setting)]
    for k, (axis, n) in enumerate(zip(axes, sizes)):
        axis.axhline(1.0, color=MUTED, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
        for method, _, filled in SERIES:
            if not filled:
                continue
            color, marker = _style_of(method)
            values = [rows[(rows.n == n) & (rows.m == u) & (rows.method == method)].mse_ratio.iloc[0]
                      for u in ms]
            axis.plot(range(len(ms)), values, color=color, marker=marker, markersize=5.5,
                      linewidth=1.8, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        axis.set_title(f"$n = {n}$", fontsize=8.5, color=INK, pad=3)
        axis.set_xticks(range(len(ms)), [f"{u:,}" for u in ms])
        axis.set_xlim(-0.4, len(ms) - 0.6)
        _style(axis)
        if k:
            axis.tick_params(labelleft=False)
    values = rows[rows.method != "labelled"].mse_ratio
    low = min(0.9, values.min() - 0.05)
    high = values.max() + 0.04 * (values.max() - low)
    if setting in MSE_TICK_STEP:
        step = MSE_TICK_STEP[setting]
        ticks = 1.0 + step * np.arange(np.ceil((high - 1.0) / step - 1e-9) + 1)
    else:
        for step in (1.0, 0.5, 0.2, 0.1):  # the widest step with at least five grid lines
            ticks = np.arange(np.ceil(low / step), np.ceil(high / step) + 0.5) * step
            if len(ticks) >= 5:
                break
    axes[0].set_yticks(np.round(ticks, 1))
    axes[0].set_ylim(low, ticks[-1])


def mse_ratios(metrics: pd.DataFrame, path: Path, censoring=0.25, coefficient="X1") -> Path:
    """Mean squared error ratios against m for n = 200 and 500, one panel per setting."""

    _setup()
    figure = plt.figure(figsize=(6.6, 5.6))
    outer = figure.add_gridspec(2, 2, wspace=0.22, hspace=0.62)
    for k, setting in enumerate(SETTINGS):
        inner = outer[k // 2, k % 2].subgridspec(1, 2, wspace=0.1)
        first = figure.add_subplot(inner[0, 0])
        axes = [first, figure.add_subplot(inner[0, 1], sharey=first)]
        _mse_lines(axes, metrics, setting, censoring, coefficient)
        _panel_title(first, k, setting, offset=17)
    figure.supylabel("Mean squared error ratio", x=0.02, fontsize=9, color=INK)
    figure.supxlabel("Unlabelled size $m$", y=0.075, fontsize=9, color=INK)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.91, bottom=0.15)
    _legend(figure, [_marker_handle(method, label, True, line=True)
                     for method, label, filled in SERIES if filled])
    return _save(figure, path)


def coverage(metrics: pd.DataFrame, path: Path, m=3000, censoring=0.25,
             coefficients=("X1",), sizes=(200, 500)) -> Path:
    """Coverage of 95% Wald intervals by labelled size, one panel per setting."""

    _setup()
    rows = metrics[(metrics.group == "rspa") & (metrics.m == m)
                   & np.isclose(metrics.censoring, censoring)]
    single = len(coefficients) == 1
    figure, axes = plt.subplots(2, 2, figsize=(6.6, 4.8 if single else 5.4), sharey=True,
                                gridspec_kw={"wspace": 0.1, "hspace": 0.4 if single else 0.55})
    groups = [(c, n) for c in coefficients for n in sizes]
    offsets = np.linspace(-0.27, 0.27, len(SERIES))
    for k, (axis, setting) in enumerate(zip(axes.flat, SETTINGS)):
        axis.axhline(0.95, color=INK, linestyle=DASH, linewidth=1.0, zorder=1)
        for g, (coefficient, n) in enumerate(groups):
            for x, (method, _, filled) in zip(offsets, SERIES):
                color, marker = _style_of(method)
                p = rows[(rows.setting == setting) & (rows.method == method) & (rows.n == n)
                         & (rows.coefficient == coefficient)].coverage.iloc[0]
                axis.plot(g + x, p, marker=marker, markersize=MARKER_SIZE[marker], linestyle="none",
                          markerfacecolor=color if filled else "white",
                          markeredgecolor="white" if filled else color,
                          markeredgewidth=0.6 if filled else 1.1, zorder=3)
        for g in range(1, len(groups)):
            if groups[g][0] != groups[g - 1][0]:
                axis.axvline(g - 0.5, color=GRID, linewidth=1.0, zorder=0)
        axis.set_xticks(range(len(groups)), [f"{n}" for _, n in groups])
        axis.set_xlim(-0.5, len(groups) - 0.5)
        axis.set_ylim(*COVERAGE_LIMITS)
        axis.set_yticks(COVERAGE_TICKS)
        _style(axis)
        if not single:
            for c, coefficient in enumerate(coefficients):
                centre = (c * len(sizes) + (len(sizes) - 1) / 2 + 0.5) / len(groups)
                axis.annotate(f"$X_{coefficient[1]}$ coefficient", xy=(centre, 0),
                              xycoords="axes fraction", xytext=(0, -21),
                              textcoords="offset points", ha="center", va="top", fontsize=8.5,
                              color=INK)
        _panel_title(axis, k, setting)
    figure.supylabel("Coverage of 95% Wald interval", x=0.02, fontsize=9, color=INK)
    figure.supxlabel("Labelled size $n$", y=0.06 if single else 0.065, fontsize=9, color=INK)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.93 if single else 0.94,
                           bottom=0.15 if single else 0.17)
    handles = [_marker_handle(method, label, filled) for method, label, filled in SERIES]
    handles.append(Line2D([], [], color=INK, linestyle=DASH, linewidth=1.0, label="Nominal 0.95"))
    _legend(figure, handles)
    return _save(figure, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    data, _ = load(args.results)
    metrics = pd.read_csv(args.results / "summary" / "metrics.csv")
    out = args.results / "figures"
    written = [
        distributions(data, out / "figure1_distributions.pdf"),
        coverage(metrics, out / "figure2_coverage.pdf"),
        mse_ratios(metrics, out / "figure3_mse_ratios.pdf"),
        coverage(metrics, out / "figureS1_coverage_25.pdf", coefficients=("X1", "X2")),
        coverage(metrics, out / "figureS2_coverage_50.pdf", censoring=0.5,
                 coefficients=("X1", "X2")),
    ]
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
