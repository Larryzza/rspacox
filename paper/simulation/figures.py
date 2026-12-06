#!/usr/bin/env python3
"""Simulation figures of the paper (Figs 1-4 and Supplementary Figs S1 and S2).

    python simulation/figures.py [--results DIR]

Reads the replicate estimates and ``summary/metrics.csv`` (run ``summarize.py`` first) and
writes PDF files to ``results/simulation/figures/``:

- ``figure<k>_setting<k>.pdf``, k = 1-4: one figure per setting. (a) Estimates of the X1
  coefficient for n = 500, m = 3000 and 25% censoring; (b) mean squared error ratios for the
  X1 coefficient against m, for n = 200 and 500 and 25% censoring. The legend gives the
  inputs of the prediction rules; the captions of the paper define Z and tau;
- ``figure5_coverage.pdf``: coverage of beta_tau^* for the X1 coefficient, Settings 1-4,
  n = 500, m = 3000, 25% censoring;
- ``figureS1_coverage_25.pdf``, ``figureS2_coverage_50.pdf``: coverage for both
  coefficients, Settings 1-4, n = 500, m = 3000, at 25% and 50% censoring.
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
MSE_TICK_STEP = {"s1": 0.3}  # grid of the mean squared error axis from 1.0; others choose a step


def _series(setting: str | None) -> list[tuple[str, str, str, bool]]:
    """Methods with legend labels; ``setting=None`` leaves out the inputs of the rules."""

    inputs = ("", "") if setting is None else tuple(
        " " + x for x in RULE_INPUTS.get(setting, DEFAULT_INPUTS))
    return [("labelled", "Labelled only", GRAY, False),
            ("srpp_rule1", f"SRPP-Cox, rule 1{inputs[0]}", RULE_STYLE["rule1"][0], True),
            ("srpp_rule2", f"SRPP-Cox, rule 2{inputs[1]}", RULE_STYLE["rule2"][0], True),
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


def _violins(axis, data: pd.DataFrame, setting: str, n: int, m: int, censoring: float,
             coefficient: str) -> None:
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
    extent = []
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
    low, high = min(extent), max(extent)
    pad = 0.06 * (high - low)
    ticks = MaxNLocator(nbins=6).tick_values(low - pad, high + pad)
    step = ticks[1] - ticks[0]
    axis.set_ylim(ticks[ticks <= low - pad].max() if (ticks <= low - pad).any() else ticks[0] - step,
                  ticks[ticks >= high + pad].min() if (ticks >= high + pad).any() else ticks[-1] + step)
    axis.set_ylabel(rf"Estimate of $X_{coefficient[1]}$ coefficient", color=INK)


def _mse_lines(axes, metrics: pd.DataFrame, setting: str, censoring: float,
               coefficient: str, sizes=(200, 500), ms=(1000, 3000)) -> None:
    rows = metrics[(metrics.group == "srpp") & np.isclose(metrics.censoring, censoring)
                   & (metrics.coefficient == coefficient) & (metrics.setting == setting)]
    series = [s for s in _series(setting) if s[0] != "labelled"]
    for k, (axis, n) in enumerate(zip(axes, sizes)):
        axis.axhline(1.0, color=MUTED, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
        for method, _, color, _ in series:
            values = [rows[(rows.n == n) & (rows.m == u) & (rows.method == method)].mse_ratio.iloc[0]
                      for u in ms]
            axis.plot(range(len(ms)), values, color=color, marker=RULE_STYLE[method.split("_")[-1]][1],
                      markersize=5.5, linewidth=1.8, markeredgecolor="white", markeredgewidth=0.6,
                      zorder=3)
        axis.set_title(f"$n = {n}$", fontsize=9, color=INK)
        axis.set_xticks(range(len(ms)), [f"{u:,}" for u in ms])
        axis.set_xlim(-0.4, len(ms) - 0.6)
        axis.set_xlabel("Unlabelled size $m$", color=INK)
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
    axes[0].set_ylabel("Mean squared error ratio", color=INK)


def setting_figure(data: pd.DataFrame, metrics: pd.DataFrame, setting: str,
                   path: Path, n=500, m=3000, censoring=0.25, coefficient="X1") -> Path:
    """Estimates (left) and mean squared error ratios (right) for one setting."""

    _setup()
    figure = plt.figure(figsize=(7.6, 2.95))
    grid = figure.add_gridspec(1, 4, width_ratios=[1.25, 0.42, 1, 1], wspace=0.12)
    violin = figure.add_subplot(grid[0, 0])
    mse_axes = [figure.add_subplot(grid[0, 2])]
    mse_axes.append(figure.add_subplot(grid[0, 3], sharey=mse_axes[0]))
    _violins(violin, data, setting, n, m, censoring, coefficient)
    _mse_lines(mse_axes, metrics, setting, censoring, coefficient)
    figure.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.3)
    for axis, label in ((violin, "(a)"), (mse_axes[0], "(b)")):
        position = axis.get_position()
        figure.text(position.x0 - (0.075 if axis is violin else 0.07), position.y1 + 0.075, label,
                    ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    handles = []
    for method, label, color, filled in _series(setting):
        if filled:
            handles.append(Line2D([], [], color=color, marker=RULE_STYLE[method.split("_")[-1]][1],
                                  linewidth=1.8, markersize=5.5, markeredgecolor="white",
                                  markeredgewidth=0.6, label=label))
        else:
            handles.append(Patch(facecolor="white", edgecolor=color, linewidth=1.1, label=label))
    handles.append(Line2D([], [], color=INK, linestyle=(0, (5, 3)), linewidth=1.0, label="Target"))
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=2.0)
    return _save(figure, path)


def coverage(metrics: pd.DataFrame, settings, path: Path, n=500, m=3000, censoring=0.25,
             coefficients=("X1",), layout=None) -> Path:
    _setup()
    rows = metrics[(metrics.group == "srpp") & (metrics.n == n) & (metrics.m == m)
                   & np.isclose(metrics.censoring, censoring)]
    rows_, cols = layout or ((2, 2) if len(settings) == 4 else (1, len(settings)))
    width = 5.4 if len(settings) == 1 else 7.6 * max(1.0, cols / 2 * 0.93 * len(coefficients) / 2
                                                     if rows_ == 1 else cols / 2 * 0.93)
    figure, axes = plt.subplots(rows_, cols, figsize=(width, 3.4 if rows_ == 1 else 5.6),
                                sharey=True, squeeze=False,
                                gridspec_kw={"wspace": 0.18, "hspace": 0.45})
    for axis, setting in zip(axes.flat, settings):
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
    for axis in axes[:, 0]:
        axis.set_ylabel("Coverage of 95% Wald interval", color=INK)
    handles = [Patch(facecolor=color if filled else "white", edgecolor=color, linewidth=1.2, label=label)
               for _, label, color, filled in _series(settings[0] if len(settings) == 1 else None)]
    handles.append(Line2D([], [], color=INK, linestyle=(0, (5, 3)), linewidth=1.0, label="Nominal 0.95"))
    figure.subplots_adjust(left=0.13 if len(settings) == 1 else 0.08, right=0.98,
                           top=0.8 if rows_ == 1 else 0.93,
                           bottom=(0.3 if len(settings) == 1 else 0.27 if len(coefficients) > 1
                                   else 0.22) if rows_ == 1 else 0.15)
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=1.6)
    return _save(figure, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    data, _ = load(args.results)
    metrics = pd.read_csv(args.results / "summary" / "metrics.csv")
    out = args.results / "figures"
    settings = ("s1", "s2", "s3", "s4")
    written = [setting_figure(data, metrics, s, out / f"figure{k}_setting{k}.pdf")
               for k, s in enumerate(settings, start=1)]
    written += [
        coverage(metrics, settings, out / "figure5_coverage.pdf", layout=(1, 4)),
        coverage(metrics, settings, out / "figureS1_coverage_25.pdf", coefficients=("X1", "X2")),
        coverage(metrics, settings, out / "figureS2_coverage_50.pdf", censoring=0.5,
                 coefficients=("X1", "X2")),
    ]
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
