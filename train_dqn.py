"""Train DQN (Stable-Baselines3) on the lawn-mowing environment.

    .venv/bin/python train_dqn.py                                  # default settings, seed 0
    .venv/bin/python train_dqn.py --seed 1 --reward new_cell --gamma 0.95
    .venv/bin/python train_dqn.py --observe-visits --set-reward completion=100
    .venv/bin/python train_dqn.py --train-maps 100 --conv-layers 6  # 100 training maps, deeper CNN
    .venv/bin/python train_dqn.py --help                           # every setting

Training uses the training maps only. Every ``--eval-freq`` steps the agent is scored
without exploration on the validation maps and the best model is kept. The run folder
receives ``best_model.zip``, ``final_model.zip``, the learning curves (``learning_curve.png``,
drawn from ``train_episodes.csv`` and ``progress.csv``), ``config.json`` and ``results.json``.
The test maps are never touched here.

The finished agent is also scored on its training maps (``training_maps`` in ``results.json``;
of a pool of more than 100 maps, on 100 of those it has played). With at most 100 training
maps (``--train-maps 1`` trains on a single map) that score is recorded during training too,
in ``progress_train.csv``.

Two settings serve the adaptation experiment. ``--train-set validation`` trains on the
validation maps themselves, so the scores then show how well the agent learns those maps, not
how it does on unseen ones. ``--init-from RUN`` starts from the best model of an earlier run
instead of a new network.

``train_ppo.py`` runs this file's ``main`` with PPO in place of DQN.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from torch import nn

from lawnmower import REWARD_PRESETS, GreedyPolicy, LawnMowerEnv, RandomPolicy
from lawnmower.env import REWARD_TERMS
from lawnmower.evaluation import TRAIN_MAPS, VAL_MAPS, evaluate
from lawnmower.training import ALGOS, LawnCNN, SampledActions, ValidationCallback, save_curve

NOISE = 0.05  # share of random actions in the second evaluation of the finished agent


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Shows defaults, except for options whose default is worked out at run time."""

    def _get_help_string(self, action: argparse.Action) -> Optional[str]:
        return action.help if action.default is None else super()._get_help_string(action)


def parse_args(argv: Optional[Sequence[str]] = None, algo: str = "dqn") -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"Train {algo.upper()} (Stable-Baselines3) on the lawn-mowing environment.", formatter_class=_HelpFormatter)
    run = p.add_argument_group("run")
    run.add_argument("--timesteps", type=int, default=300_000, help="environment steps to train for")
    run.add_argument("--seed", type=int, default=0, help="random seed")
    run.add_argument("--run-dir", type=Path,
                     help=f"output folder (default: runs/{algo}_<arch>_<reward>[_<term><value>][_lastpos][_visits][_budget][_onval][_maps<n>][_ft]_s<seed>)")
    run.add_argument("--overwrite", action="store_true", help="replace an existing run folder")
    run.add_argument("--eval-freq", type=int, default=25_000, help="steps between validation runs")
    run.add_argument("--init-from", type=Path, metavar="RUN",
                     help="start from a trained model: a run folder (its best model) or a model file. "
                          "The network and the observation must match" + (", and epsilon stays at --final-eps" if algo == "dqn" else ""))

    env = p.add_argument_group("environment")
    env.add_argument("--reward", choices=list(REWARD_PRESETS), default="new_cell_step_penalty", help="reward design")
    env.add_argument("--set-reward", nargs="+", metavar="TERM=VALUE",
                     help=f"change single values of the reward design, e.g. completion=100 (terms: {', '.join(REWARD_TERMS)})")
    env.add_argument("--size", type=int, default=10, help="side length of the grid")
    env.add_argument("--density", type=float, nargs="+", default=[0.15], help="obstacle density; two values give a range sampled per map")
    env.add_argument("--walls", type=int, nargs="+", default=[0], help="dividing walls; two values give a range sampled per map")
    env.add_argument("--max-steps", type=int, help="step budget (default: 2 * size * size)")
    env.add_argument("--regrow", type=float, default=0.0, help="per-step regrowth chance of a mowed cell")
    env.add_argument("--train-maps", type=int, default=len(TRAIN_MAPS), help="number of different training maps; 1 trains on a single map")
    env.add_argument("--train-set", choices=["training", "validation"], default="training",
                     help="validation: train on the validation maps themselves (adaptation experiment)")
    env.add_argument("--observe-last-position", action="store_true", help="add the mower's last position to the observation as a map channel")
    env.add_argument("--observe-visits", action="store_true", help="add a visit count per cell to the observation as a map channel")
    env.add_argument("--observe-budget", action="store_true", help="add the remaining step budget to the observation")

    net = p.add_argument_group("network")
    net.add_argument("--arch", choices=["cnn", "mlp"], default="cnn", help="cnn: map through a small CNN; mlp: flat observation")
    net.add_argument("--conv-layers", type=int, default=2, help="3x3 convolutions of the CNN; more layers show the mower a wider area around itself")

    # 0.9 instead of the usual 0.99: wasting a step costs little, so the Q-values of a blocked
    # move and a useful one differ by a small share of their size, and that share grows as the
    # discount factor falls. The sparse completion_only reward needs a value near 1 instead.
    if algo == "dqn":
        dqn = p.add_argument_group("DQN")
        dqn.add_argument("--lr", type=float, default=1e-4, help="learning rate")
        dqn.add_argument("--gamma", type=float, default=0.9, help="discount factor")
        dqn.add_argument("--buffer-size", type=int, default=100_000, help="replay buffer size in transitions")
        dqn.add_argument("--batch-size", type=int, default=32, help="transitions per gradient step")
        dqn.add_argument("--learning-starts", type=int, default=10_000, help="random steps collected before the first update")
        dqn.add_argument("--train-freq", type=int, default=4, help="environment steps per gradient step")
        dqn.add_argument("--target-update", type=int, default=2_000, help="steps between target-network updates")
        dqn.add_argument("--exploration-fraction", type=float, default=0.3, help="share of training over which epsilon falls from 1")
        dqn.add_argument("--final-eps", type=float, default=0.05, help="epsilon after the decay")
    else:
        ppo = p.add_argument_group("PPO")
        ppo.add_argument("--lr", type=float, default=3e-4, help="learning rate")
        ppo.add_argument("--gamma", type=float, default=0.9, help="discount factor (the same as for DQN)")
        ppo.add_argument("--n-envs", type=int, default=8, help="environments that collect experience side by side")
        ppo.add_argument("--n-steps", type=int, default=128, help="steps per environment between two updates")
        ppo.add_argument("--batch-size", type=int, default=128, help="transitions per gradient step")
        ppo.add_argument("--epochs", type=int, default=4, help="passes over the collected steps per update")
        ppo.add_argument("--gae-lambda", type=float, default=0.95, help="lambda of the generalized advantage estimate")
        ppo.add_argument("--clip-range", type=float, default=0.2, help="clipping of the policy ratio")
        ppo.add_argument("--ent-coef", type=float, default=0.01, help="weight of the entropy bonus")
    args = p.parse_args(argv)
    for name in ("density", "walls"):
        if len(getattr(args, name)) > 2:
            p.error(f"--{name} takes one value or a low/high pair")
    if args.conv_layers < 2:
        p.error("--conv-layers must be at least 2")
    if args.init_from is not None and not (args.init_from / "best_model.zip" if args.init_from.is_dir() else args.init_from).exists():
        p.error(f"--init-from: no model at {args.init_from}")
    if not 1 <= args.train_maps <= len(TRAIN_MAPS):
        p.error(f"--train-maps must be between 1 and {len(TRAIN_MAPS):,}")
    changes = {}
    for item in args.set_reward or []:
        term, _, value = item.partition("=")
        try:
            changes[term] = float(value)
        except ValueError:
            p.error(f"--set-reward takes TERM=VALUE with a number as the value, not {item!r}")
        if term not in REWARD_TERMS:
            p.error(f"--set-reward: unknown reward term {term!r}; choose from {', '.join(REWARD_TERMS)}")
    # Kept in the order of REWARD_TERMS and without values the design already has, so that the
    # same setting always gets the same run folder.
    preset = REWARD_PRESETS[args.reward]
    args.set_reward = {term: changes[term] for term in REWARD_TERMS if term in changes and changes[term] != preset.get(term, 0.0)}
    return args


def training_maps(args: argparse.Namespace) -> range:
    """The map seeds that a run with these settings trains on."""
    return (VAL_MAPS if args.train_set == "validation" else TRAIN_MAPS)[: args.train_maps]


def run_name(args: argparse.Namespace, algo: str = "dqn") -> str:
    """Name of the default run folder: the settings that differ from the defaults, then the seed."""
    on_validation = args.train_set == "validation"
    arch = args.arch + (str(args.conv_layers) if args.arch == "cnn" and args.conv_layers != 2 else "")
    reward = args.reward + "".join(f"_{term}{value:g}" for term, value in args.set_reward.items())
    extras = "".join(
        suffix
        for flag, suffix in ((args.observe_last_position, "_lastpos"), (args.observe_visits, "_visits"), (args.observe_budget, "_budget"),
                             (on_validation, "_onval"))
        if flag
    )
    if len(training_maps(args)) < len(VAL_MAPS if on_validation else TRAIN_MAPS):
        extras += f"_maps{len(training_maps(args))}"
    if args.init_from is not None:
        extras += "_ft"
    return f"{algo}_{arch}_{reward}{extras}_s{args.seed}"


def main(argv: Optional[Sequence[str]] = None, algo: str = "dqn") -> None:
    args = parse_args(argv, algo)
    name = algo.upper()
    on_validation = args.train_set == "validation"
    train_maps = training_maps(args)
    # A pool this small is practised over and over, so the agent is scored on it during training
    # as well. On the validation maps the usual validation already does that.
    practised_maps = train_maps if len(train_maps) <= len(VAL_MAPS) and not on_validation else None
    arch_name = args.arch + (str(args.conv_layers) if args.arch == "cnn" and args.conv_layers != 2 else "")
    run_dir = args.run_dir or Path("runs") / run_name(args, algo)
    if (run_dir / "config.json").exists() and not args.overwrite:
        sys.exit(f"{run_dir} already holds a run. Choose another --run-dir or pass --overwrite.")
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("best_model.zip", "final_model.zip", "progress.csv", "progress_train.csv", "train_episodes.csv", "learning_curve.png", "results.json"):
        (run_dir / stale).unlink(missing_ok=True)  # only present when --overwrite replaces a run

    env_kwargs = {
        "size": args.size,
        "obstacle_density": args.density[0] if len(args.density) == 1 else tuple(args.density),
        "n_walls": args.walls[0] if len(args.walls) == 1 else tuple(args.walls),
        "max_steps": args.max_steps,
        "regrow_prob": args.regrow,
        "reward": {**REWARD_PRESETS[args.reward], **args.set_reward} if args.set_reward else args.reward,
        "obs_mode": "dict" if args.arch == "cnn" else "flat",
        "observe_last_position": args.observe_last_position,
        "observe_visits": args.observe_visits,
        "observe_budget": args.observe_budget,
    }
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("run_dir", "overwrite")}
    config = {"algo": algo, **settings, "env_kwargs": env_kwargs}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    train_env = make_vec_env(
        LawnMowerEnv,
        n_envs=args.n_envs if algo == "ppo" else 1,
        seed=args.seed,
        env_kwargs={**env_kwargs, "map_seeds": train_maps},
    )

    if args.arch == "cnn":
        policy = "MultiInputPolicy"
        policy_kwargs = {
            "features_extractor_class": LawnCNN,
            "features_extractor_kwargs": {"channels": 16, "hidden": 256, "layers": args.conv_layers},
            "net_arch": [256],
        }
    else:
        policy, policy_kwargs = "MlpPolicy", {"net_arch": [256, 256]}

    if algo == "dqn":
        model = DQN(
            policy,
            train_env,
            learning_rate=args.lr,
            gamma=args.gamma,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            learning_starts=args.learning_starts,
            train_freq=args.train_freq,
            gradient_steps=1,
            target_update_interval=args.target_update,
            # A trained model would be thrown off by a start with random moves only.
            exploration_initial_eps=1.0 if args.init_from is None else args.final_eps,
            exploration_fraction=args.exploration_fraction,
            exploration_final_eps=args.final_eps,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
            device="cpu",  # the networks are small; a GPU would not help
        )
    else:
        model = PPO(
            policy,
            train_env,
            learning_rate=args.lr,
            gamma=args.gamma,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.epochs,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            # ReLU as in the DQN network; the policy and the value function share the CNN.
            policy_kwargs={**policy_kwargs, "activation_fn": nn.ReLU},
            seed=args.seed,
            device="cpu",
        )
    if args.init_from is not None:
        source = args.init_from / "best_model.zip" if args.init_from.is_dir() else args.init_from
        model.policy.load_state_dict(ALGOS[algo].load(source, device="cpu").policy.state_dict())

    changed = " with " + ", ".join(f"{term}={value:g}" for term, value in args.set_reward.items()) if args.set_reward else ""
    start = f", starting from {args.init_from}" if args.init_from is not None else ""
    print(f"Training {name} ({arch_name}, reward {args.reward}{changed}, seed {args.seed}{start}) for {args.timesteps:,} steps -> {run_dir}")
    callback = ValidationCallback(VAL_MAPS, env_kwargs, run_dir, eval_freq=args.eval_freq, train_seeds=practised_maps,
                                  initial_eval=args.init_from is not None)
    started = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callback)
    minutes = (time.time() - started) / 60
    model.save(run_dir / "final_model")

    # The best model again with 5% random actions, the usual DQN test setting. Without them a
    # policy that picks a blocked move keeps picking it until the budget runs out. PPO learns a
    # distribution over the moves, so it is also scored with its actions drawn from that.
    best_model = ALGOS[algo].load(run_dir / "best_model", device="cpu")
    rows = {
        f"{name} ({callback.best['timesteps']:,} steps)": callback.best,
        f"{name} + 5% random actions": evaluate(best_model, VAL_MAPS, env_kwargs, epsilon=NOISE),
    }
    keys = [algo, f"{algo}_epsilon_{NOISE}"]
    if algo == "ppo":
        rows["PPO, sampled actions"] = evaluate(SampledActions(best_model), VAL_MAPS, env_kwargs)
        keys.append("ppo_sampled")
    rows["Greedy baseline"] = evaluate(GreedyPolicy(), VAL_MAPS, env_kwargs)
    rows["Random baseline"] = evaluate(RandomPolicy(seed=0), VAL_MAPS, env_kwargs)
    results = {
        "validation": dict(zip([*keys, "greedy", "random"], rows.values())),
        "train_minutes": round(minutes, 1),
        "train_episodes": callback.episodes,
        "train_maps": len(callback.maps_seen),
        "train_set": args.train_set,
    }
    # The finished agent on its training maps. Of a larger pool it is scored on the 100 lowest
    # map seeds among those it has played, since it may never have drawn some of the others.
    practised_rows = {}
    if not on_validation:
        practised_maps = practised_maps if practised_maps is not None else sorted(callback.maps_seen)[: len(VAL_MAPS)]
        practised_rows = {
            f"{name} best ({callback.best['timesteps']:,} steps)": evaluate(best_model, practised_maps, env_kwargs),
            f"{name} final ({args.timesteps:,} steps)": evaluate(model, practised_maps, env_kwargs),
            "Greedy baseline": evaluate(GreedyPolicy(), practised_maps, env_kwargs),
            "Random baseline": evaluate(RandomPolicy(seed=0), practised_maps, env_kwargs),
        }
        results["training_maps"] = dict(zip((algo, f"{algo}_final", "greedy", "random"), practised_rows.values()))
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))

    # With regrowth the lawn rarely stays fully mowed, so the time-averaged coverage is shown too.
    columns = {"coverage": "coverage", "mean_coverage": "average"} if args.regrow > 0.0 else {"coverage": "coverage"}
    def table(policies: dict[str, dict[str, float]]) -> None:
        print(f"{'policy':<26}" + "".join(f"{title:>10}" for title in columns.values()) + f"{'fully mowed':>13}{'steps':>8}{'blocked moves':>15}")
        for name, r in policies.items():
            shares = "".join(f"{r[key]:>10.1%}" for key in columns)
            print(f"{name:<26}{shares}{r['success']:>13.0%}{r['steps']:>8.1f}{r['invalid_moves']:>15.1f}")

    seen = len(callback.maps_seen)
    print(f"\nFinished in {minutes:.1f} min: {callback.episodes:,} training episodes on {'one map' if seen == 1 else f'{seen:,} different maps'}.")
    print(f"Results on the {len(VAL_MAPS)} validation maps, which {'this run trained on' if on_validation else 'were not used for training'}:")
    table(rows)
    if practised_rows:
        count = len(practised_maps)
        which = "the training map" if count == 1 else f"the {count} training maps" if count == len(train_maps) else f"{count} of the training maps it has played"
        print(f"\nResults on {which}, no exploration:")
        table(practised_rows)
    print(f"\nSaved {run_dir / 'best_model.zip'}")
    curve = save_curve(run_dir)  # drawn again now that the baselines are known
    print(f"Saved {curve}" if curve else "Install matplotlib to get learning_curve.png as well.")


if __name__ == "__main__":
    main()
