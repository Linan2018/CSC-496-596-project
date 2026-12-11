"""Run the experiments of the final report and collect their results.

    .venv/bin/python run_experiments.py list                  # every run of the plan and how far it is
    .venv/bin/python run_experiments.py run --dry-run         # print the training commands, start nothing
    .venv/bin/python run_experiments.py run                   # train every run that is not finished
    .venv/bin/python run_experiments.py run baseline exp3     # only these experiments
    .venv/bin/python run_experiments.py summary               # table of the finished runs, also saved as CSV

The plan. Every setting is trained three times (seeds 0, 1 and 2) for 300,000 steps on 10 x 10
lawns with 15 obstacles, and differs from the baseline in one thing:

    baseline  DQN with the small CNN on 100 training maps
    exp1      a deeper CNN: 6 convolutions instead of 2
    exp2      PPO instead of DQN
    exp3      visit counts in the state
    exp4      1, 10 and 1,000 training maps, and a new map in every episode (100 is the baseline)
    exp5      adaptation: the baseline continued on the 100 validation maps, against a new agent
              trained on those maps

Each run trains on its training maps and is scored without exploration on the 100 validation
maps every 25,000 steps; the best model on the validation maps is kept and scored on the
training maps as well. In exp5 the validation maps are the training maps, so its scores show
how well those maps are learned and not how the agent does on unseen ones.

``run`` skips the runs that are finished (their folder holds ``results.json``), starts an
unfinished one again from the beginning, and writes each run's output to ``train.log`` in its
folder. Runs of exp5 that continue a baseline wait until that baseline is finished.
Ctrl+C, or ``kill`` on this script, stops the runs it has started.

``check_setup.py`` checks a machine before the runs are started.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from train_dqn import parse_args, run_name

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
HUNDRED_MAPS = ("--train-maps", "100")


@dataclass(frozen=True)
class Setting:
    experiment: str
    label: str
    args: tuple[str, ...] = HUNDRED_MAPS  # settings passed to the training script
    algo: str = "dqn"
    continues: Optional[str] = None  # label of the setting whose best model (same seed) it starts from


PLAN = (
    Setting("baseline", "DQN, small CNN, 100 training maps"),
    Setting("exp1", "Deeper CNN (6 convolutions)", (*HUNDRED_MAPS, "--conv-layers", "6")),
    Setting("exp2", "PPO", algo="ppo"),
    Setting("exp3", "Visit counts in the state", (*HUNDRED_MAPS, "--observe-visits")),
    Setting("exp4", "1 training map", ("--train-maps", "1")),
    Setting("exp4", "10 training maps", ("--train-maps", "10")),
    Setting("exp4", "1,000 training maps", ("--train-maps", "1000")),
    Setting("exp4", "A new map in every episode", ()),
    # Scored twice as often: what matters here is how fast the validation maps are learned.
    Setting("exp5", "New agent trained on the validation maps", ("--train-set", "validation", "--eval-freq", "12500")),
    Setting("exp5", "Baseline continued on the validation maps", ("--train-set", "validation", "--eval-freq", "12500"),
            continues="DQN, small CNN, 100 training maps"),
)
BY_LABEL = {setting.label: setting for setting in PLAN}
EXPERIMENTS = tuple(dict.fromkeys(setting.experiment for setting in PLAN))


def usable_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))  # Linux: the cores this process may use, which a job scheduler can limit
    except AttributeError:
        return os.cpu_count() or 1


def run_dir(setting: Setting, seed: int, runs: Path) -> Path:
    """Folder of one run: the name that the training script would choose by itself."""
    args = parse_args([*setting.args, "--seed", str(seed)], setting.algo)
    if setting.continues:
        args.init_from = run_dir(BY_LABEL[setting.continues], seed, runs)
    return runs / run_name(args, setting.algo)


def state(folder: Path) -> str:
    if (folder / "results.json").exists():
        return "finished"
    return "unfinished" if (folder / "config.json").exists() else "not started"


def command(setting: Setting, seed: int, runs: Path, timesteps: Optional[int] = None) -> list[str]:
    cmd = [sys.executable, "-u", f"train_{setting.algo}.py", *setting.args, "--seed", str(seed),
           "--run-dir", str(run_dir(setting, seed, runs)), "--overwrite"]
    if setting.continues:
        cmd += ["--init-from", str(run_dir(BY_LABEL[setting.continues], seed, runs))]
    if timesteps is not None:
        cmd += ["--timesteps", str(timesteps)]
    return cmd


def show_list(runs: Path) -> None:
    print(f"{'experiment':<11}{'setting':<44}{'seed':>5}  {'state':<12}folder")
    for setting in PLAN:
        for seed in SEEDS:
            folder = run_dir(setting, seed, runs)
            print(f"{setting.experiment:<11}{setting.label:<44}{seed:>5}  {state(folder):<12}{folder}")


def train(experiments: Sequence[str], seeds: Sequence[int], runs: Path, jobs: int, timesteps: Optional[int], dry_run: bool) -> int:
    """Train the unfinished runs of the chosen experiments, ``jobs`` at a time. Returns the number of failed runs."""
    chosen = [s for s in PLAN if s.experiment in experiments]
    # A run that continues another needs that one first, also when its experiment was not asked for.
    needed = [BY_LABEL[s.continues] for s in chosen if s.continues and BY_LABEL[s.continues] not in chosen]
    queue = [(setting, seed) for setting in (*needed, *chosen) for seed in seeds if state(run_dir(setting, seed, runs)) != "finished"]
    skipped = len(seeds) * (len(needed) + len(chosen)) - len(queue)
    print(f"{len(queue)} runs to train" + (f", {skipped} already finished" if skipped else "") + (f", {jobs} at a time" if queue and not dry_run else ""))
    if dry_run:
        for setting, seed in queue:
            print(shlex.join(command(setting, seed, runs, timesteps)))
        return 0

    # One thread per run: the networks are small, and several runs side by side would otherwise
    # compete for the same cores.
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **os.environ}
    waiting = {run_dir(setting, seed, runs) for setting, seed in queue}
    running: dict[subprocess.Popen, tuple[Path, float]] = {}
    failed: set[Path] = set()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a plain kill stops the runs the way Ctrl+C does
    try:
        while queue or running:
            for item in list(queue):
                if len(running) >= jobs:
                    break
                setting, seed = item
                folder = run_dir(setting, seed, runs)
                source = run_dir(BY_LABEL[setting.continues], seed, runs) if setting.continues else None
                # A run started here counts as finished only when its process has ended (it then
                # leaves ``waiting``): results.json is written a little earlier, while the training
                # script still draws its figure.
                if source is not None and (source in waiting or state(source) != "finished"):
                    if source not in waiting:  # it failed, so this run cannot start either
                        queue.remove(item)
                        waiting.discard(folder)
                        failed.add(folder)
                        print(f"skipped   {folder.name}: {source.name} did not finish")
                    continue
                queue.remove(item)
                folder.mkdir(parents=True, exist_ok=True)
                with open(folder / "train.log", "w") as log:
                    process = subprocess.Popen(command(setting, seed, runs, timesteps), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[process] = (folder, time.time())
                print(f"started   {folder.name}", flush=True)
            for process in [p for p in running if p.poll() is not None]:
                folder, started = running.pop(process)
                waiting.discard(folder)
                minutes = (time.time() - started) / 60
                if process.returncode == 0 and state(folder) == "finished":
                    algo = json.loads((folder / "config.json").read_text())["algo"]
                    best = json.loads((folder / "results.json").read_text())["validation"][algo]
                    print(f"finished  {folder.name} in {minutes:.0f} min: validation coverage {best['coverage']:.1%}", flush=True)
                else:
                    failed.add(folder)
                    last = (folder / "train.log").read_text().strip().splitlines()[-3:]
                    print(f"FAILED    {folder.name} after {minutes:.0f} min, see {folder / 'train.log'}\n          " + "\n          ".join(last), flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        for process in running:
            process.terminate()
        print(f"\nStopped. {len(running)} runs were interrupted and start from the beginning next time.")
        return len(failed) + len(running)
    return len(failed)


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _share(value: Optional[float], digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}%}"


def collect(runs: Path) -> list[dict]:
    """One row per finished run of the plan, read from its ``results.json`` and ``progress.csv``."""
    rows = []
    for setting in PLAN:
        for seed in SEEDS:
            folder = run_dir(setting, seed, runs)
            if state(folder) != "finished":
                continue
            results = json.loads((folder / "results.json").read_text())
            validation = results["validation"]
            best = validation[setting.algo]
            on_training = results.get("training_maps", {}).get(setting.algo)  # missing in runs trained before December
            with open(folder / "progress.csv", newline="") as f:
                curve = {int(row["timesteps"]): float(row["coverage"]) for row in csv.DictReader(f)}
            rows.append({
                "experiment": setting.experiment,
                "setting": setting.label,
                "seed": seed,
                "folder": folder.name,
                "trained_on_validation_maps": "--train-set" in setting.args,
                "best_model_steps": best["timesteps"],
                "training_coverage": on_training["coverage"] if on_training else None,
                "training_fully_mowed": on_training["success"] if on_training else None,
                "validation_coverage": best["coverage"],
                "validation_fully_mowed": best["success"],
                "validation_steps": best["steps"],
                "gap": on_training["coverage"] - best["coverage"] if on_training else None,
                "validation_coverage_5pct_random": validation[f"{setting.algo}_epsilon_0.05"]["coverage"],
                "validation_coverage_sampled": validation["ppo_sampled"]["coverage"] if "ppo_sampled" in validation else None,
                "train_minutes": results.get("train_minutes"),
                "curve": curve,
            })
    return rows


def summarize(runs: Path, out: Path) -> None:
    rows = collect(runs)
    if not rows:
        print(f"No finished run of the plan in {runs}.")
        return
    columns = [c for c in rows[0] if c != "curve"]
    numbers = [c for c in columns if c not in ("experiment", "setting", "seed", "folder", "trained_on_validation_maps")]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    means = []
    print(f"{'':<10}{'setting':<44}{'runs':>5}{'training':>10}{'validation (lowest to highest)':>33}{'gap':>8}{'fully mowed':>13}{'steps':>7}{'5% random':>11}")
    for setting in PLAN:
        group = [row for row in rows if row["setting"] == setting.label]
        if not group:
            continue
        mean = {c: _mean([row[c] for row in group if row[c] is not None]) for c in numbers}
        means.append({"experiment": setting.experiment, "setting": setting.label, "runs": len(group), **mean})
        coverage = [row["validation_coverage"] for row in group]
        spread = f"{mean['validation_coverage']:.1%} ({min(coverage):.1%} to {max(coverage):.1%})" + ("*" if group[0]["trained_on_validation_maps"] else " ")
        gap = "-" if mean["gap"] is None else f"{100 * mean['gap']:+.1f}"
        print(f"{setting.experiment:<10}{setting.label:<44}{len(group):>5}{_share(mean['training_coverage']):>10}{spread:>33}{gap:>8}"
              f"{_share(mean['validation_fully_mowed'], 0):>13}{mean['validation_steps']:>7.0f}{_share(mean['validation_coverage_5pct_random']):>11}")
    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["experiment", "setting", "runs", *numbers])
        writer.writeheader()
        writer.writerows(means)
    print("\nCoverage of the best model of each run, without exploration, as the mean of the runs. training: on its training maps"
          "\n(of more than 100, on 100 of those it has played). gap: training minus validation, in percentage points."
          "\n5% random: the validation maps again, with 5% random moves.")
    if any(row["trained_on_validation_maps"] for row in rows):
        print("* trained on the validation maps: this is how well those maps were learned, not a score on unseen maps.")
    sampled = [row["validation_coverage_sampled"] for row in rows if row["validation_coverage_sampled"] is not None]
    if sampled:
        print(f"PPO with its moves drawn from the policy instead of the most likely one: {_mean(sampled):.1%} on the validation maps.")

    adaptation = [s for s in PLAN if s.experiment == "exp5" and any(row["setting"] == s.label for row in rows)]
    if adaptation:
        marks = (0, 12_500, 25_000, 50_000, 100_000, 200_000, 300_000)
        print(f"\nexp5, coverage on the validation maps after this many training steps on them:\n{'':<44}" + "".join(f"{mark:>9,}" for mark in marks))
        for setting in adaptation:
            curves = [row["curve"] for row in rows if row["setting"] == setting.label]
            cells = [_share(_mean([curve[mark] for curve in curves]) if all(mark in curve for curve in curves) else None) for mark in marks]
            print(f"{setting.label:<44}" + "".join(f"{cell:>9}" for cell in cells))
    print(f"\nSaved {out / 'summary.csv'} (one row per setting) and {out / 'runs.csv'} (one row per run).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--runs-dir", type=Path, default=Path("runs"), help="folder that holds the run folders (default: runs)")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", parents=[shared], help="every run of the plan and how far it is")
    run = actions.add_parser("run", parents=[shared], help="train the runs that are not finished")
    run.add_argument("experiments", nargs="*", metavar="experiment", help=f"experiments to run (default: all of {', '.join(EXPERIMENTS)})")
    run.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS, help="seeds to run (default: 0 1 2)")
    run.add_argument("--jobs", type=int, default=max(1, usable_cores() - 2), help="runs trained side by side (default: usable CPU cores minus 2)")
    run.add_argument("--timesteps", type=int, help="shorter training for a rehearsal; use it with another --runs-dir")
    run.add_argument("--dry-run", action="store_true", help="print the commands without starting them")
    summary = actions.add_parser("summary", parents=[shared], help="table of the finished runs")
    summary.add_argument("--out", type=Path, default=Path("figures/final"), help="folder for summary.csv and runs.csv (default: figures/final)")
    args = parser.parse_args(argv)

    if args.action == "list":
        show_list(args.runs_dir)
    elif args.action == "run":
        unknown = [name for name in args.experiments if name not in EXPERIMENTS]
        if unknown:
            parser.error(f"unknown experiment {unknown[0]!r}; choose from {', '.join(EXPERIMENTS)}")
        if args.jobs < 1:
            parser.error("--jobs must be at least 1")
        # The runs are started from this file's folder, so their folders are given in full.
        runs = args.runs_dir if args.dry_run else args.runs_dir.resolve()
        return min(1, train(args.experiments or EXPERIMENTS, args.seeds, runs, args.jobs, args.timesteps, args.dry_run))
    else:
        summarize(args.runs_dir, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
