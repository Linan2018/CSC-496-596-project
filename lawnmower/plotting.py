"""Learning-curve figures for training runs (needs matplotlib).

    .venv/bin/python -m lawnmower.plotting runs/*          # redraw learning_curve.png in every run folder
    .venv/bin/python -m lawnmower.plotting --out figures/encodings.png \\
        --compare "map only=runs/dqn_cnn_new_cell_step_penalty_s*" \\
                  "map + last position=runs/dqn_cnn_new_cell_step_penalty_lastpos_s*"

A run folder holds ``progress.csv`` (validation results every few thousand steps),
``train_episodes.csv`` (one row per training episode) and, for a run with a small pool of
training maps, ``progress_train.csv`` (the same scoring on its training maps). All are drawn
against the number of environment steps. The training script calls ``save_learning_curve`` by itself.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

INK, INK_SECONDARY, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # fixed order: blue, orange, aqua, yellow

# column -> (panel title, values are shares)
PANELS = {
    "coverage": ("Coverage at the end of an episode", True),
    "return": ("Return per episode", False),
    "invalid_moves": ("Blocked moves per episode", False),
}
# Runs with different reward designs are compared, so the comparison shows no returns.
COMPARISON_PANELS = {
    "coverage": ("Coverage at the end of an episode", True),
    "success": ("Maps fully mowed", True),
    "invalid_moves": ("Blocked moves per episode", False),
}


def _read(path: Path) -> dict[str, np.ndarray]:
    """A CSV file as one float array per column; empty cells become NaN."""
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {key: np.array([float(row[key]) if row[key] not in ("", None) else np.nan for row in rows]) for key in rows[0]}


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean of the last ``window`` values at every position (fewer at the start)."""
    sums = np.cumsum(np.insert(values, 0, 0.0))
    index = np.arange(1, len(values) + 1)
    start = np.maximum(index - window, 0)
    return (sums[index] - sums[start]) / (index - start)


def _steps_label(value: float, _: object = None) -> str:
    return "0" if value == 0 else f"{value / 1000:g}k"


def _style(ax, title: str, shares: bool, bottom: float = 0.0) -> None:
    """Call after plotting: fixing an axis limit switches off autoscaling for that axis."""
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.set_major_formatter(FuncFormatter(_steps_label))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_xlim(left=0)
    if shares:
        ax.set_ylim(bottom, 1.0 + 0.03 * (1.0 - bottom))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _finish(fig: Figure, handles: list, labels: list, title: str, columns: int = 3) -> None:
    """Title at the top left, x-axis caption and legend underneath the panels."""
    fig.suptitle(title, x=0.012, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    for ax in fig.axes:
        ax.set_xlabel("Training steps", fontsize=9, color=MUTED)
    fig.legend(handles, labels, loc="outside lower left", ncols=columns, frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=150, facecolor="white")
    return path


def save_learning_curve(run_dir: Union[str, Path], window: int = 50) -> Optional[Path]:
    """Draw ``learning_curve.png`` for one run and return its path (``None`` without data).

    Each panel shows the training episodes (played with exploration, averaged over the last
    ``window`` episodes) and the validation runs (no exploration). A run with a small pool of
    training maps also shows the agent on those maps without exploration. Once the run has
    finished, the random and greedy baselines on the validation maps are added as reference lines.
    """
    run_dir = Path(run_dir)
    validation = _read(run_dir / "progress.csv")
    practised = _read(run_dir / "progress_train.csv")
    training = _read(run_dir / "train_episodes.csv")
    if not validation and not training:
        return None
    results = json.loads((run_dir / "results.json").read_text())["validation"] if (run_dir / "results.json").exists() else {}

    fig = Figure(figsize=(12.5, 4.1), layout="constrained")
    axes = fig.subplots(1, len(PANELS))
    for ax, (column, (title, shares)) in zip(axes, PANELS.items()):
        if training and len(training["timesteps"]) >= 2:
            ax.plot(training["timesteps"], _rolling_mean(training[column], window), color=SERIES[0], linewidth=1.8)
        if practised:
            ax.plot(practised["timesteps"], practised[column], color=SERIES[2], linewidth=1.8, marker="s", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.2)
        if validation:
            ax.plot(validation["timesteps"], validation[column], color=SERIES[1], linewidth=1.8, marker="o", markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1.2)
        for name in ("greedy", "random"):
            if name in results:
                value = results[name][column]
                ax.axhline(value, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
                text = f"{value:.0%}" if shares else f"{value:.1f}".removesuffix(".0")
                # Named beside the panel, where no curve can run through the label.
                ax.annotate(f"{name.capitalize()}\n{text}", (1.0, value), xycoords=("axes fraction", "data"), xytext=(5, 0),
                            textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK_SECONDARY, linespacing=1.15)
        _style(ax, title, shares)

    handles, labels = [], []
    if training:
        handles.append(Line2D([], [], color=SERIES[0], linewidth=1.8))
        labels.append(f"Training episodes, with exploration (mean of the last {window})")
    if practised:
        handles.append(Line2D([], [], color=SERIES[2], linewidth=1.8, marker="s", markersize=5, markeredgecolor="white"))
        labels.append("Training maps, no exploration")
    if validation:
        handles.append(Line2D([], [], color=SERIES[1], linewidth=1.8, marker="o", markersize=5.5, markeredgecolor="white"))
        labels.append("Validation maps, no exploration")
    if results:
        handles.append(Line2D([], [], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3))))
        labels.append("Greedy and random baselines on the validation maps")
    _finish(fig, handles, labels, f"Learning curves: {run_dir.name}")
    return _save(fig, run_dir / "learning_curve.png")


def _training_mean(run_dirs: Sequence[Union[str, Path]], column: str, window: int) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Mean over runs of their training-episode curves (each averaged over its last ``window`` episodes).

    Episodes end at different steps in every run, so the curves are read off every 1,000 steps,
    from the step at which all runs have a full window to the last step that all have reached.
    """
    curves = []
    for run_dir in run_dirs:
        episodes = _read(Path(run_dir) / "train_episodes.csv") if Path(run_dir).is_dir() else {}
        if episodes and len(episodes["timesteps"]) >= 2:
            curves.append((episodes["timesteps"], _rolling_mean(episodes[column], window)))
    if not curves:
        return None
    first = max(steps[min(window, len(steps)) - 1] for steps, _ in curves)
    last = min(steps[-1] for steps, _ in curves)
    grid = np.arange(np.ceil(first / 1000) * 1000, last + 1, 1000)
    if len(grid) < 2:
        return None
    return grid, np.mean([np.interp(grid, steps, values) for steps, values in curves], axis=0)


def save_comparison(
    groups: dict[str, Sequence[Union[str, Path]]],
    path: Union[str, Path],
    title: str = "Validation results during training",
    training: bool = False,
    window: int = 50,
) -> Path:
    """One line per group of runs (the mean over its runs) with every single run drawn thinly behind it.

    A group lists run folders, whose ``progress.csv`` (the validation maps) is drawn, or CSV
    files of the same layout, such as the ``progress_train.csv`` of runs with few training maps.
    Only the steps that all runs of a group have reached are used for the mean.

    With ``training`` every group gets a second, dashed line in its colour: its training episodes
    (played with exploration, averaged over the last ``window`` episodes and over the runs).
    The single runs are left out then, to keep the two lines per group readable.
    """
    fig = Figure(figsize=(12.5, 4.1), layout="constrained")
    axes = fig.subplots(1, len(COMPARISON_PANELS))
    handles, labels, lowest = [], [], {column: 1.0 for column in COMPARISON_PANELS}
    dashes = (0, (4, 2))
    for color, (label, run_dirs) in zip(SERIES, groups.items()):
        curves = [c for c in (_read(Path(d) / "progress.csv" if Path(d).is_dir() else Path(d)) for d in run_dirs) if c]
        if not curves:
            continue
        n = min(len(c["timesteps"]) for c in curves)
        steps = curves[0]["timesteps"][:n]
        has_training = False
        for ax, column in zip(axes, COMPARISON_PANELS):
            for curve in curves:
                if not training:
                    ax.plot(curve["timesteps"], curve[column], color=color, linewidth=0.9, alpha=0.4)
                lowest[column] = min(lowest[column], float(np.nanmin(curve[column])))
            episodes = _training_mean(run_dirs, column, window) if training else None
            if episodes is not None:
                has_training = True
                ax.plot(*episodes, color=color, linewidth=1.8, linestyle=dashes)
                lowest[column] = min(lowest[column], float(episodes[1].min()))
            ax.plot(steps, np.mean([c[column][:n] for c in curves], axis=0), color=color, linewidth=2.0, marker="o", markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1.2)
        handles.append(Line2D([], [], color=color, linewidth=2.0, marker="o", markersize=5.5, markeredgecolor="white"))
        if training:
            labels.append(f"{label}: validation maps, no exploration")
            if has_training:
                handles.append(Line2D([], [], color=color, linewidth=1.8, linestyle=dashes))
                labels.append(f"{label}: training episodes, with exploration (mean of the last {window})")
        else:
            labels.append(f"{label}: mean of {len(curves)} run{'s' if len(curves) != 1 else ''} (thin lines: single runs)")
    for ax, (column, (panel_title, shares)) in zip(axes, COMPARISON_PANELS.items()):
        # Shares start at the ten-percent step below the lowest value, so close curves can be told apart.
        _style(ax, panel_title, shares, bottom=np.floor(lowest[column] * 10) / 10 if shares else 0.0)
    _finish(fig, handles, labels, title, columns=2)
    return _save(fig, Path(path))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Draw learning curves from run folders")
    parser.add_argument("runs", nargs="*", type=Path, help="run folders: learning_curve.png is redrawn in each")
    parser.add_argument("--compare", nargs="+", metavar="LABEL=PATTERN", help="groups of runs to draw together, e.g. 'map only=runs/dqn_cnn_*_s?'; a pattern for CSV files, "
                             "e.g. 'runs/*_maps1_s?/progress_train.csv', draws those instead of the validation results")
    parser.add_argument("--with-training", action="store_true",
                        help="add each group's training episodes to the --compare figure as a dashed line (single runs are then left out)")
    parser.add_argument("--out", type=Path, default=Path("figures/comparison.png"), help="file for the --compare figure")
    parser.add_argument("--title", default="Validation results during training", help="title of the --compare figure")
    args = parser.parse_args(argv)
    for run_dir in args.runs:
        saved = save_learning_curve(run_dir)
        print(saved if saved else f"{run_dir}: no progress.csv or train_episodes.csv")
    if args.compare:
        groups = {}
        for item in args.compare:
            label, _, pattern = item.partition("=")
            groups[label] = sorted(glob.glob(pattern))
            if not groups[label]:
                parser.error(f"no run folders match {pattern!r}")
        print(save_comparison(groups, args.out, args.title, training=args.with_training))


if __name__ == "__main__":
    main()
