"""Check that this machine is ready for the experiments. It trains nothing and takes about a minute.

    .venv/bin/python check_setup.py

Checked, in this order: the Python packages; the processor cores and the memory; that the
lawns and the two baselines come out exactly as on the machine the project was written on; that
the agents trained there can be loaded and score as recorded; and how long one network update
takes. The last lines suggest a value for ``run_experiments.py run --jobs``. The exit code is 1
if a check failed.

No GPU is needed: the training scripts always run on the CPU, because the networks are small.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTED = {"numpy": "2.4.6", "gymnasium": "1.4.0", "torch": "2.15.0", "stable_baselines3": "2.9.2", "matplotlib": "3.11.2"}
# First 16 hex digits of the SHA-256 over the first observation of every map of a set.
MAP_FINGERPRINTS = {"training maps 0 to 99": "6b6fe4adf0318b7e", "validation maps": "1bdf9df65bcf86a9"}
# The two baselines on the 100 validation maps, as recorded in every results.json.
RANDOM_COVERAGE, GREEDY_STEPS = 0.47094117647058825, 112.66
GB_PER_RUN = 1.5  # generous: a DQN run holds a replay buffer of about 0.3 GB and PyTorch itself
REFERENCE_UPDATE_MS = 6.6  # one network update on the laptop the project was written on

failures = 0


def report(status: str, text: str) -> None:
    global failures
    failures += status == "FAIL"
    print(f"[{status:<4}] {text}", flush=True)


def usable_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))  # Linux: the cores this process may use
    except AttributeError:
        return os.cpu_count() or 1


def memory_gb() -> float | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def fingerprint(map_seeds) -> str:
    import numpy as np

    from lawnmower import LawnMowerEnv

    env, digest = LawnMowerEnv(), hashlib.sha256()
    for seed in map_seeds:
        obs, _ = env.reset(seed=int(seed), options={"map_seed": int(seed)})
        digest.update(obs["map"].astype(np.uint8).tobytes())
    return digest.hexdigest()[:16]


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # as in the training runs
    print("Packages")
    report("ok" if sys.version_info >= (3, 9) else "FAIL", f"Python {sys.version.split()[0]} (written with 3.11; 3.9 or later is needed)")
    missing = False
    for name, tested in TESTED.items():
        try:
            version = importlib.import_module(name).__version__
        except ImportError as error:
            missing = True
            report("FAIL", f"{name} cannot be imported ({error}); install the packages of requirements-tested.txt")
            continue
        same = version.split("+")[0] == tested
        report("ok" if same else "note", f"{name} {version}" + ("" if same else f" (written with {tested}; if a check below fails, install that version)"))
    if missing:
        return 1

    import torch
    from torch import nn

    from lawnmower import GreedyPolicy, RandomPolicy
    from lawnmower.evaluation import TRAIN_MAPS, VAL_MAPS, evaluate

    print("\nMachine")
    cores, memory = usable_cores(), memory_gb()
    report("ok", f"{cores} processor cores usable" + (f", {memory:.0f} GB of memory" if memory else ", memory size unknown"))
    report("ok", "GPU " + ("present but not used" if torch.cuda.is_available() else "not present, and not needed") + ": training runs on the CPU")

    print("\nLawns and baselines (must match the first machine exactly)")
    for (name, expected), seeds in zip(MAP_FINGERPRINTS.items(), (TRAIN_MAPS[:100], VAL_MAPS)):
        found = fingerprint(seeds)
        report("ok" if found == expected else "FAIL", f"{name}: fingerprint {found}" + ("" if found == expected else f", expected {expected}: the maps differ, so results would not be comparable"))
    random_policy, greedy = evaluate(RandomPolicy(seed=0), VAL_MAPS), evaluate(GreedyPolicy(), VAL_MAPS)
    report("ok" if abs(random_policy["coverage"] - RANDOM_COVERAGE) < 1e-9 else "FAIL",
           f"random baseline on the validation maps: coverage {random_policy['coverage']:.4f} (expected {RANDOM_COVERAGE:.4f})")
    report("ok" if greedy["success"] == 1.0 and abs(greedy["steps"] - GREEDY_STEPS) < 1e-9 else "FAIL",
           f"greedy baseline on the validation maps: fully mowed {greedy['success']:.0%}, {greedy['steps']:.2f} steps (expected 100%, {GREEDY_STEPS})")

    print("\nAgents trained earlier (runs/)")
    from lawnmower.training import TrainedAgent
    from run_experiments import PLAN, SEEDS, run_dir, state

    earlier = [run_dir(setting, seed, ROOT / "runs") for setting in PLAN for seed in SEEDS]
    earlier = [folder for folder in earlier if state(folder) == "finished"]
    if not earlier:
        report("note", "no finished run of the plan in runs/: run_experiments.py will train all 30 runs")
    for folder in earlier:
        recorded = json.loads((folder / "results.json").read_text())["validation"]
        algo = json.loads((folder / "config.json").read_text())["algo"]
        try:
            coverage = evaluate(TrainedAgent(folder), VAL_MAPS)["coverage"]
        except Exception as error:  # a model saved with other package versions may not load
            report("FAIL", f"{folder.name}: the saved model cannot be used ({type(error).__name__}: {error})")
            continue
        close = abs(coverage - recorded[algo]["coverage"]) < 0.02
        report("ok" if close else "FAIL", f"{folder.name}: validation coverage {coverage:.1%}, recorded {recorded[algo]['coverage']:.1%}")

    print("\nSpeed")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Flatten(),
                        nn.Linear(3200, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))
    optimizer = torch.optim.Adam(net.parameters(), 1e-4)
    batch, target = torch.rand(32, 3, 10, 10), torch.rand(32, 4)
    started = time.perf_counter()
    for _ in range(300):
        loss = nn.functional.smooth_l1_loss(net(batch), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    update_ms = (time.perf_counter() - started) / 300 * 1000
    report("ok", f"one network update takes {update_ms:.1f} ms on one core ({REFERENCE_UPDATE_MS} ms on the first machine, where a run of "
                 f"300,000 steps took about 45 minutes with six runs side by side). Rough guess for one run here: {45 * update_ms / REFERENCE_UPDATE_MS:.0f} minutes")

    by_memory = int(memory // GB_PER_RUN) if memory else cores
    jobs = max(1, min(cores - 2, by_memory, 24))
    print(f"\n{'All checks passed.' if not failures else f'{failures} checks FAILED: fix them before training.'}")
    print(f"Suggested: .venv/bin/python run_experiments.py run --jobs {jobs}"
          f"   ({cores} cores, about {GB_PER_RUN:g} GB of memory per run; 24 runs side by side is the most the plan can use)")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
