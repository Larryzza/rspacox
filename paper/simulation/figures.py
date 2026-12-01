#!/usr/bin/env python3
"""Simulation figures of the paper (Figs 1-3 and Supplementary Figs S1-S5).

    python simulation/figures.py [--results DIR]

Reads the replicate estimates and ``summary/metrics.csv`` (run ``summarize.py`` first) and
writes PDF files to ``results/simulation/figures/``:

- ``figure1_estimates.pdf``: estimates of the X1 coefficient, Settings 1-3, n = 500,
  m = 3000, 25% censoring;
- ``figure2_coverage.pdf``: coverage of beta_tau^* for the X1 coefficient, same cells;
- ``figure3_mse.pdf``: mean squared error ratios for the X1 coefficient against m,
  n = 200 and 500, 25% censoring;
- ``figureS1_coverage_25.pdf``, ``figureS2_coverage_50.pdf``: coverage for both
  coefficients at 25% and 50% censoring;
- ``figureS3_setting4_estimates.pdf``, ``figureS4_setting4_mse.pdf``,
  ``figureS5_setting4_coverage.pdf``: Figures 1-3 for Setting 4.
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
RULE_STYLE = {"rule1": ("#2a78d6", "s"), "rule2": ("#1baf7a", "D"), "joint": ("#eb6834", "P")}
RULE_INPUTS = {"s4": (r"$(X, X_2^2)$", r"$(X, X_1X_2)$")}
DEFAULT_INPUTS = (r"$(X, Z_1)$", r"$(X, Z_2)$")


def _series(setting: str) -> list[tuple[str, str, str, bool]]:
    inputs = RULE_INPUTS.get(setting, DEFAULT_INPUTS)
    return [("labelled", "Labelled only", GRAY, False),
            ("srpp_rule1", f"SRPP-Cox, rule 1 {inputs[0]}", RULE_STYLE["rule1"][0], True),
            ("srpp_rule2", f"SRPP-Cox, rule 2 {inputs[1]}", RULE_STYLE["rule2"][0], True),
            ("srpp_joint", "SRPP-Cox, joint", RULE_STYLE["joint"][0], True)]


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
                         "ytick.labelsize": 8.5, "legend.fontsize": 8.3, "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans"})


def _title(axis, text: str) -> None:
    axis.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5),
                  textcoords="offset points", fontsize=9.5, fontweight="bold", color=INK,
                  ha="left", va="bottom")


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def estimates(data: pd.DataFrame, settings, path: Path, n=500, m=3000, censoring=0.25,
              coefficient="X1") -> Path:
    _setup()
    base = 6.4 if len(settings) < 3 else 7.6
    figure, axes = plt.subplots(1, len(settings), figsize=(base * max(1.0, len(settings) / 2 * 0.93), 3.7),
                                sharey=True, squeeze=False,
                                gridspec_kw={"wspace": 0.62 if len(settings) > 2 else 0.42})
    extent = []
    for axis, setting in zip(axes[0], settings):
        series = _series(setting)
        offsets = np.linspace(-0.34, 0.34, len(series))
        width = 0.8 * (offsets[1] - offsets[0])
        cell = data[(data.setting == setting) & (data.n == n) & (data.m == m)
                    & np.isclose(data.censoring, censoring) & (data.coefficient == coefficient)
                    & (data.message == "")]
        star = cell.star.iloc[0]
        axis.axhline(star, color=INK, linestyle=(0, (5, 3)), linewidth=1.0, zorder=1)
        axis.annotate(f"{star:.2f}", xy=(1.02, star), xycoords=("axes fraction", "data"),
                      va="center", fontsize=7.5, color=INK)
        for x, (method, _, color, filled) in zip(offsets, series):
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
        axis.tick_params(labelleft=True)
        _title(axis, TITLES[setting])
    low, high = min(extent), max(extent)
    pad = 0.06 * (high - low)
    ticks = MaxNLocator(nbins=6).tick_values(low - pad, high + pad)
    step = ticks[1] - ticks[0]
    axes[0, 0].set_ylim(ticks[ticks <= low - pad].max() if (ticks <= low - pad).any() else ticks[0] - step,
                        ticks[ticks >= high + pad].min() if (ticks >= high + pad).any() else ticks[-1] + step)
    axes[0, 0].set_ylabel(rf"Estimate of $X_{coefficient[1]}$ coefficient", color=INK)
    handles = [Line2D([], [], color=color, marker="s", linestyle="none", markersize=8,
                      markerfacecolor=color if filled else "white", markeredgecolor=color,
                      markeredgewidth=1.1, label=label) for _, label, color, filled in _series(settings[0])]
    handles.append(Line2D([], [], color=INK, linestyle=(0, (5, 3)), linewidth=1.0, label="Target"))
    figure.subplots_adjust(left=0.13, right=0.86, top=0.8, bottom=0.24)
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.48, 0.0), columnspacing=1.6, handlelength=1.6)
    return _save(figure, path)


def coverage(metrics: pd.DataFrame, settings, path: Path, n=500, m=3000, censoring=0.25,
             coefficients=("X1",)) -> Path:
    _setup()
    rows = metrics[(metrics.group == "srpp") & (metrics.n == n) & (metrics.m == m)
                   & np.isclose(metrics.censoring, censoring)]
    figure, axes = plt.subplots(1, len(settings),
                                figsize=(5.4 if len(settings) == 1 else 7.6 * max(1.0, len(settings) / 2 * 0.93), 3.4),
                                sharey=True, squeeze=False, gridspec_kw={"wspace": 0.18})
    for axis, setting in zip(axes[0], settings):
        series = _series(setting)
        width = 0.8 / len(series)
        for g, coefficient in enumerate(coefficients):
            for k, (method, _, color, filled) in enumerate(series):
                p = rows[(rows.setting == setting) & (rows.method == method)
                         & (rows.coefficient == coefficient)].coverage.iloc[0]
                axis.bar(g + (k - (len(series) - 1) / 2) * width, p, width=width * 0.9,
                         color=color if filled else "white", edgecolor=color, linewidth=1.2, zorder=2)
        axis.axhline(0.95, color=INK, linestyle=(0, (5, 3)), linewidth=1.0, zorder=4)
        axis.set_xticks(range(len(coefficients)), [f"$X_{c[1]}$ coefficient" for c in coefficients])
        axis.set_xlim(-0.55, len(coefficients) - 0.45)
        if len(coefficients) == 1:
            axis.set_xticks([])
        axis.set_ylim(0, 1)
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        _style(axis)
        _title(axis, TITLES[setting])
    axes[0, 0].set_ylabel("Coverage of 95% Wald interval", color=INK)
    handles = [Patch(facecolor=color if filled else "white", edgecolor=color, linewidth=1.2, label=label)
               for _, label, color, filled in _series(settings[0])]
    handles.append(Line2D([], [], color=INK, linestyle=(0, (5, 3)), linewidth=1.0, label="Nominal 0.95"))
    figure.subplots_adjust(left=0.13 if len(settings) == 1 else 0.08, right=0.98, top=0.8,
                           bottom=0.3 if len(settings) == 1 else 0.27)
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=1.6)
    return _save(figure, path)


def mse(metrics: pd.DataFrame, refs: dict, settings, path: Path, censoring=0.25,
        coefficient="X1") -> Path:
    _setup()
    rows = metrics[(metrics.group == "srpp") & np.isclose(metrics.censoring, censoring)
                   & (metrics.coefficient == coefficient) & metrics.setting.isin(settings)]
    sizes, ms = (200, 500), (1000, 3000)
    figure = plt.figure(figsize=(3.7 * len(settings) + 0.6 * (len(settings) - 1), 3.3))
    grid = figure.add_gridspec(1, 3 * len(settings) - 1,
                               width_ratios=sum(([1, 1, 0.35] for _ in settings), [])[:-1], wspace=0.12)
    axes = []
    for d, setting in enumerate(settings):
        series = [s for s in _series(setting) if s[0] != "labelled"]
        for k, n in enumerate(sizes):
            axis = figure.add_subplot(grid[0, 3 * d + k], sharey=axes[0] if axes else None)
            axes.append(axis)
            axis.axhline(1.0, color=MUTED, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
            for method, _, color, _ in series:
                values = [rows[(rows.setting == setting) & (rows.n == n) & (rows.m == u)
                               & (rows.method == method)].mse_ratio.iloc[0] for u in ms]
                marker = RULE_STYLE[method.split("_")[-1]][1]
                axis.plot(range(len(ms)), values, color=color, marker=marker, markersize=5.5,
                          linewidth=1.8, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            axis.set_title(f"$n = {n}$", fontsize=9, color=INK)
            axis.set_xticks(range(len(ms)), [f"{u:,}" for u in ms])
            axis.set_xlim(-0.4, len(ms) - 0.6)
            axis.set_xlabel("Unlabelled size $m$", color=INK)
            _style(axis)
            if k or d:
                axis.tick_params(labelleft=False)
    values = rows[rows.method != "labelled"].mse_ratio
    axes[0].set_ylim(min(0.9, values.min() - 0.05), values.max() + 0.1)
    axes[0].set_ylabel("Mean squared error ratio", color=INK)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.68, bottom=0.27)
    for d, setting in enumerate(settings):
        left, right = axes[2 * d].get_position(), axes[2 * d + 1].get_position()
        x = (left.x0 + right.x1) / 2
        figure.text(x, left.y1 + 0.09, rf"$\tau$ = {refs[setting]['tau']:.2f}", ha="center",
                    va="bottom", fontsize=8.5, color=INK)
        figure.text(x, left.y1 + 0.2, TITLES[setting], ha="center", va="bottom", fontsize=9,
                    fontweight="bold", color=INK)
    handles = [Line2D([], [], color=color, marker=RULE_STYLE[method.split("_")[-1]][1], linewidth=1.8,
                      markersize=5.5, markeredgecolor="white", markeredgewidth=0.6, label=label)
               for method, label, color, _ in _series(settings[0]) if method != "labelled"]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.53, 0.0), columnspacing=1.2, handlelength=2.2)
    return _save(figure, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    data, refs = load(args.results)
    metrics = pd.read_csv(args.results / "summary" / "metrics.csv")
    out = args.results / "figures"
    main_settings, s4 = ("s1", "s2", "s3"), ("s4",)
    written = [
        estimates(data, main_settings, out / "figure1_estimates.pdf"),
        coverage(metrics, main_settings, out / "figure2_coverage.pdf"),
        mse(metrics, refs, main_settings, out / "figure3_mse.pdf"),
        coverage(metrics, main_settings, out / "figureS1_coverage_25.pdf", coefficients=("X1", "X2")),
        coverage(metrics, main_settings, out / "figureS2_coverage_50.pdf", censoring=0.5,
                 coefficients=("X1", "X2")),
        estimates(data, s4, out / "figureS3_setting4_estimates.pdf"),
        mse(metrics, refs, s4, out / "figureS4_setting4_mse.pdf"),
        coverage(metrics, s4, out / "figureS5_setting4_coverage.pdf"),
    ]
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
