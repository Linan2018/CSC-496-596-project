"""Extra runs added on 2026-12-08, after the 30 runs of the final plan were finished.

    .venv/bin/python run_extra_experiments.py list             # every extra run and how far it is
    .venv/bin/python run_extra_experiments.py run --dry-run    # print the training commands, start nothing
    .venv/bin/python run_extra_experiments.py run              # train every extra run that is not finished
    .venv/bin/python run_extra_experiments.py summary          # table against the baseline, also saved as CSV

The plan of ``run_experiments.py`` and its run folders are left as they are. These runs add
two comparisons to it, with the same three seeds:

    depth   the baseline with 3, 4, 8, 10 and 12 convolutions, 300,000 steps. The plan has 2
            (the baseline) and 6 (exp1). N convolutions show the mower's cell an area of
            (2N+1) x (2N+1) cells: from 10 on that is the whole 10 x 10 lawn from any cell.
    long    1,000,000 steps instead of 300,000, for the two settings of exp5 (a new agent
            trained on the validation maps, and the baseline continued on them) and for the
            baseline itself on its 100 training maps, as the reference for that many steps.

The long runs get ``--exploration-fraction 0.09``, so that epsilon falls from 1 to 0.05 over
the first 90,000 steps exactly as it does in a 300,000-step run (0.3 of 300,000). A long run
is then the 300,000-step run of the same seed, trained further. Their folders end in ``_1M``:
the default folder names do not hold the number of steps.

All runs start side by side (``--jobs`` limits that), one thread each, and write their output
to ``train.log`` in their folder. A finished run (its folder holds ``results.json``) is skipped;
an unfinished one starts again from the beginning. No folder of the plan is ever written to.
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

import run_experiments as plan
from train_dqn import parse_args, run_name

ROOT = Path(__file__).resolve().parent
SEEDS = plan.SEEDS
BASELINE = plan.BY_LABEL["DQN, small CNN, 100 training maps"]
PLAN_RUNS = ROOT / "runs"  # the baseline that the continued runs start from is always the plan's own
LONG_STEPS = 1_000_000
LONG = ("--timesteps", str(LONG_STEPS), "--exploration-fraction", "0.09")
ON_VALIDATION = ("--train-set", "validation", "--eval-freq", "12500")


@dataclass(frozen=True)
class Extra:
    group: str
    label: str
    args: tuple[str, ...]
    continues_baseline: bool = False  # starts from the best model of the plan's baseline (same seed)
    reference: bool = False  # a setting of the plan, shown in the summary and never trained here

    @property
    def long(self) -> bool:
        return "--timesteps" in self.args


EXTRA = (
    *(Extra("depth", f"{n} convolutions", (*plan.HUNDRED_MAPS, "--conv-layers", str(n))) for n in (3, 4, 8, 10, 12)),
    Extra("long", "Baseline, 1,000,000 steps", (*plan.HUNDRED_MAPS, *LONG)),
    Extra("long", "New agent trained on the validation maps, 1,000,000 steps", (*ON_VALIDATION, *LONG)),
    Extra("long", "Baseline continued on the validation maps, 1,000,000 steps", (*ON_VALIDATION, *LONG), continues_baseline=True),
)
# The settings of the plan that the extra ones are compared with.
REFERENCES = (
    Extra("depth", "2 convolutions (baseline)", plan.HUNDRED_MAPS, reference=True),
    Extra("depth", "6 convolutions (exp1)", (*plan.HUNDRED_MAPS, "--conv-layers", "6"), reference=True),
    Extra("long", "Baseline, 300,000 steps", plan.HUNDRED_MAPS, reference=True),
    Extra("long", "New agent trained on the validation maps, 300,000 steps", ON_VALIDATION, reference=True),
    Extra("long", "Baseline continued on the validation maps, 300,000 steps", ON_VALIDATION, continues_baseline=True, reference=True),
)


def baseline_dir(seed: int) -> Path:
    return plan.run_dir(BASELINE, seed, PLAN_RUNS)


def run_dir(setting: Extra, seed: int, runs: Path) -> Path:
    """Folder of one run: the default name of its settings, with ``_1M`` before the seed for a long run."""
    args = parse_args([*setting.args, "--seed", str(seed)])
    if setting.continues_baseline:
        args.init_from = baseline_dir(seed)
    name = run_name(args)
    if setting.long:
        name = name.removesuffix(f"_s{seed}") + f"_1M_s{seed}"
    return (PLAN_RUNS if setting.reference else runs) / name


def plan_folders() -> set[str]:
    return {plan.run_dir(setting, seed, PLAN_RUNS).name for setting in plan.PLAN for seed in SEEDS}


def command(setting: Extra, seed: int, runs: Path, timesteps: Optional[int] = None) -> list[str]:
    folder = run_dir(setting, seed, runs)
    cmd = [sys.executable, "-u", "train_dqn.py", *setting.args, "--seed", str(seed), "--run-dir", str(folder)]
    if setting.continues_baseline:
        cmd += ["--init-from", str(baseline_dir(seed))]
    if timesteps is not None:
        cmd += ["--timesteps", str(timesteps)]  # the last --timesteps counts
    if plan.state(folder) == "unfinished":
        cmd.append("--overwrite")  # an extra run that was interrupted starts again
    return cmd


def show_list(runs: Path) -> None:
    print(f"{'group':<7}{'setting':<60}{'seed':>5}  {'state':<12}folder")
    for setting in (*REFERENCES, *EXTRA):
        for seed in SEEDS:
            folder = run_dir(setting, seed, runs)
            print(f"{setting.group:<7}{setting.label:<60}{seed:>5}  {plan.state(folder):<12}{folder}")


def train(groups: Sequence[str], seeds: Sequence[int], runs: Path, jobs: int, timesteps: Optional[int], dry_run: bool) -> int:
    """Train the unfinished extra runs of the chosen groups, ``jobs`` at a time. Returns the number of failed runs."""
    reserved = plan_folders()
    queue = []
    for setting in EXTRA:
        for seed in seeds:
            folder = run_dir(setting, seed, runs)
            if setting.group not in groups or plan.state(folder) == "finished":
                continue
            if folder.name in reserved:
                sys.exit(f"{folder.name} is a run folder of the plan; an extra run must not use it.")
            if setting.continues_baseline and plan.state(baseline_dir(seed)) != "finished":
                sys.exit(f"{baseline_dir(seed)} is not finished; train the plan's baseline first.")
            queue.append((setting, seed))
    total = sum(len(seeds) for setting in EXTRA if setting.group in groups)
    skipped = total - len(queue)
    print(f"{len(queue)} runs to train" + (f", {skipped} already finished" if skipped else "") + (f", {jobs} at a time" if queue and not dry_run else ""))
    if dry_run:
        for setting, seed in queue:
            print(shlex.join(command(setting, seed, runs, timesteps)))
        return 0

    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **os.environ}  # one thread per run, as in the plan
    running: dict[subprocess.Popen, tuple[Path, float]] = {}
    failed: set[Path] = set()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a plain kill stops the runs the way Ctrl+C does
    try:
        while queue or running:
            while queue and len(running) < jobs:
                setting, seed = queue.pop(0)
                folder = run_dir(setting, seed, runs)
                cmd = command(setting, seed, runs, timesteps)  # before the folder exists: it decides on --overwrite
                folder.mkdir(parents=True, exist_ok=True)
                with open(folder / "train.log", "w") as log:
                    process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[process] = (folder, time.time())
                print(f"started   {folder.name}", flush=True)
            for process in [p for p in running if p.poll() is not None]:
                folder, started = running.pop(process)
                minutes = (time.time() - started) / 60
                if process.returncode == 0 and plan.state(folder) == "finished":
                    best = json.loads((folder / "results.json").read_text())["validation"]["dqn"]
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


def read_curve(folder: Path) -> dict[int, float]:
    with open(folder / "progress.csv", newline="") as f:
        return {int(row["timesteps"]): float(row["coverage"]) for row in csv.DictReader(f)}


def collect(runs: Path) -> list[dict]:
    """One row per finished run, of the extra settings and of the plan's settings they are compared with."""
    rows = []
    for setting in (*REFERENCES, *EXTRA):
        for seed in SEEDS:
            folder = run_dir(setting, seed, runs)
            if plan.state(folder) != "finished":
                continue
            results = json.loads((folder / "results.json").read_text())
            config = json.loads((folder / "config.json").read_text())
            best = results["validation"]["dqn"]
            on_training = results.get("training_maps", {}).get("dqn")
            curve = read_curve(folder)
            steps = sorted(curve)
            rows.append({
                "group": setting.group,
                "setting": setting.label,
                "from_plan": setting.reference,
                "seed": seed,
                "folder": folder.name,
                "conv_layers": config["conv_layers"],
                "timesteps": config["timesteps"],
                "trained_on_validation_maps": config["train_set"] == "validation",
                "best_model_steps": best["timesteps"],
                "training_coverage": on_training["coverage"] if on_training else None,
                "validation_coverage": best["coverage"],
                "validation_fully_mowed": best["success"],
                "gap": on_training["coverage"] - best["coverage"] if on_training else None,
                "validation_coverage_5pct_random": results["validation"]["dqn_epsilon_0.05"]["coverage"],
                # Less flattered by the choice of the best model than validation_coverage is:
                "validation_coverage_last_100k": _mean([curve[s] for s in steps if s > steps[-1] - 100_000]),
                "train_minutes": results.get("train_minutes"),
                "curve": curve,
            })
    return rows


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _share(value: Optional[float], digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}%}"


def summarize(runs: Path, out: Path) -> None:
    rows = collect(runs)
    columns = [c for c in rows[0] if c != "curve"]
    numbers = [c for c in columns if c not in ("group", "setting", "from_plan", "seed", "folder", "trained_on_validation_maps")]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    baseline = _mean([row["validation_coverage"] for row in rows if row["setting"] == "2 convolutions (baseline)"])
    means = []
    in_order = {
        "depth": sorted((s for s in (*REFERENCES, *EXTRA) if s.group == "depth"), key=lambda s: int(s.label.split()[0])),
        "long": [s for pair in zip((r for r in REFERENCES if r.group == "long"), (e for e in EXTRA if e.group == "long")) for s in pair],
    }
    for group, settings in in_order.items():
        print(f"\n{group}\n{'setting':<60}{'runs':>5}{'training':>10}{'validation (lowest to highest)':>33}{'vs baseline':>13}{'gap':>8}{'fully mowed':>13}{'last 100k':>11}{'5% random':>11}{'minutes':>9}")
        for setting in settings:
            found = [row for row in rows if row["setting"] == setting.label and row["group"] == group]
            if not found:
                continue
            mean = {c: _mean([row[c] for row in found if row[c] is not None]) for c in numbers}
            means.append({"group": group, "setting": setting.label, "runs": len(found), **mean})
            coverage = [row["validation_coverage"] for row in found]
            spread = f"{mean['validation_coverage']:.1%} ({min(coverage):.1%} to {max(coverage):.1%})" + ("*" if found[0]["trained_on_validation_maps"] else " ")
            gap = "-" if mean["gap"] is None else f"{100 * mean['gap']:+.1f}"
            print(f"{setting.label:<60}{len(found):>5}{_share(mean['training_coverage']):>10}{spread:>33}{100 * (mean['validation_coverage'] - baseline):>+13.1f}{gap:>8}"
                  f"{_share(mean['validation_fully_mowed'], 0):>13}{_share(mean['validation_coverage_last_100k']):>11}{_share(mean['validation_coverage_5pct_random']):>11}{mean['train_minutes']:>9.0f}")
    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["group", "setting", "runs", *numbers])
        writer.writeheader()
        writer.writerows(means)
    print("\nCoverage of the best model of each run on the 100 validation maps, without exploration, as the mean of the runs."
          "\nvs baseline: against the plan's baseline (2 convolutions, 300,000 steps), in percentage points. last 100k: mean of the"
          "\nscores over the last 100,000 steps of the run, whichever model was the best. * trained on the validation maps: how"
          "\nwell those maps were learned, not a score on unseen maps.")

    marks = (0, 100_000, 200_000, 300_000, 400_000, 500_000, 600_000, 700_000, 800_000, 900_000, 1_000_000)
    long_rows = [row for row in rows if row["group"] == "long" and not row["from_plan"]]
    if long_rows:
        print(f"\nlong, coverage on the validation maps after this many training steps (mean of the runs):\n{'':<60}" + "".join(f"{mark // 1000:>7,}k" for mark in marks))
        for setting in (s for s in EXTRA if s.group == "long"):
            curves = [row["curve"] for row in long_rows if row["setting"] == setting.label]
            if curves:
                cells = [_share(_mean([curve[mark] for curve in curves]) if all(mark in curve for curve in curves) else None) for mark in marks]
                print(f"{setting.label:<60}" + "".join(f"{cell:>8}" for cell in cells))
        # A long run and the plan's run of the same seed share their first 300,000 steps if the training is repeatable.
        print("\nlong, first 300,000 steps against the plan's 300,000-step run of the same seed (largest difference of a score):")
        for long, short in zip((s for s in EXTRA if s.group == "long"), (s for s in REFERENCES if s.group == "long")):
            for seed in SEEDS:
                a, b = run_dir(long, seed, runs), run_dir(short, seed, runs)
                if plan.state(a) == "finished" and plan.state(b) == "finished":
                    first, old = read_curve(a), read_curve(b)
                    difference = max((abs(first[step] - old[step]) for step in old if step in first), default=None)
                    print(f"  {a.name:<52}" + ("no score at the same step" if difference is None else "the same" if difference == 0 else f"{100 * difference:.1f} points"))
    print(f"\nSaved {out / 'summary.csv'} (one row per setting) and {out / 'runs.csv'} (one row per run).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--runs-dir", type=Path, default=Path("runs"), help="folder for the extra run folders (default: runs)")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", parents=[shared], help="every extra run and how far it is")
    run = actions.add_parser("run", parents=[shared], help="train the extra runs that are not finished")
    run.add_argument("groups", nargs="*", metavar="group", help="groups to run: depth, long (default: both)")
    run.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS, help="seeds to run (default: 0 1 2)")
    run.add_argument("--jobs", type=int, default=max(1, plan.usable_cores() - 2), help="runs trained side by side (default: usable CPU cores minus 2)")
    run.add_argument("--timesteps", type=int, help="shorter training for a rehearsal; use it with another --runs-dir")
    run.add_argument("--dry-run", action="store_true", help="print the commands without starting them")
    summary = actions.add_parser("summary", parents=[shared], help="table of the finished runs against the baseline")
    summary.add_argument("--out", type=Path, default=Path("figures/extra"), help="folder for summary.csv and runs.csv (default: figures/extra)")
    args = parser.parse_args(argv)

    if args.action == "list":
        show_list(args.runs_dir)
    elif args.action == "run":
        unknown = [name for name in args.groups if name not in ("depth", "long")]
        if unknown:
            parser.error(f"unknown group {unknown[0]!r}; choose from depth, long")
        if args.jobs < 1:
            parser.error("--jobs must be at least 1")
        runs = args.runs_dir if args.dry_run else args.runs_dir.resolve()
        return min(1, train(args.groups or ("depth", "long"), args.seeds, runs, args.jobs, args.timesteps, args.dry_run))
    else:
        summarize(args.runs_dir, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
