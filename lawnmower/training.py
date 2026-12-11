"""Pieces shared by the training scripts. Unlike the rest of the package this needs
Stable-Baselines3 and PyTorch, so it is imported only by those scripts."""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from .env import OBS_CHANNELS, map_channels
from .evaluation import METRICS, evaluate

ALGOS = {"dqn": DQN, "ppo": PPO}
MOWER_CHANNEL = OBS_CHANNELS.index("agent")
EPISODE_COLUMNS = ("timesteps", *METRICS, "map_seed")  # one row of train_episodes.csv


def save_curve(run_dir: Union[str, Path]) -> Optional[Path]:
    """Redraw ``learning_curve.png`` of a run; returns ``None`` if matplotlib is not installed."""
    try:
        from .plotting import save_learning_curve
    except ImportError:
        return None
    return save_learning_curve(run_dir)


class LawnCNN(BaseFeaturesExtractor):
    """Small CNN for the dict observation.

    Two 3x3 convolutions read the (3, size, size) map without shrinking it. Their output is
    used twice: as the feature vector at the mower's own cell, which describes the 5x5 area
    around the mower, and through a dense layer over the whole grid. If the observation
    includes the remaining budget, that number is appended at the end.

    ``layers`` sets the number of convolutions. Every further one widens the area that the
    features at the mower's cell describe by one cell in each direction: 13x13 with six.

    The first of the two is what makes learning fast. Whether a move is blocked or reaches
    unmowed grass depends on the cells next to the mower, and reading the features at the
    mower's cell lets the network learn that once instead of once per grid position.
    """

    def __init__(self, observation_space: spaces.Dict, channels: int = 16, hidden: int = 256, layers: int = 2) -> None:
        if layers < 2:
            raise ValueError("layers must be >= 2")
        n_input, size, _ = observation_space["map"].shape
        has_budget = "budget" in observation_space.spaces
        super().__init__(observation_space, features_dim=2 * channels + hidden + int(has_budget))
        widths = [n_input, channels] + [2 * channels] * (layers - 1)
        convs: list[nn.Module] = []
        for n_in, n_out in zip(widths, widths[1:]):
            convs += [nn.Conv2d(n_in, n_out, kernel_size=3, padding=1), nn.ReLU()]
        self.convs = nn.Sequential(*convs)
        self.dense = nn.Sequential(nn.Flatten(), nn.Linear(2 * channels * size * size, hidden), nn.ReLU())

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        grid = observations["map"]
        features = self.convs(grid)
        mower = grid[:, MOWER_CHANNEL : MOWER_CHANNEL + 1]  # 1 at the mower's cell, 0 elsewhere
        at_mower = (features * mower).sum(dim=(2, 3))
        parts = [at_mower, self.dense(features)]
        if "budget" in observations:
            parts.append(observations["budget"])
        return torch.cat(parts, dim=1)


class ValidationCallback(BaseCallback):
    """Records the learning curves of a run and keeps its best model.

    Every finished training episode adds a row to ``train_episodes.csv``. Every ``eval_freq``
    environment steps the model is run without exploration on the validation maps; the result
    is added to ``progress.csv``, the model is saved if it is the best so far and
    ``learning_curve.png`` is redrawn from both files.

    Models are ranked by coverage (time-averaged coverage when grass regrows), then by fewer steps.
    The callback also counts the training episodes and the different maps they were played on.

    With ``train_seeds`` the model is scored on those training maps as well, also without
    exploration, and the result goes to ``progress_train.csv``. That is meant for a small pool
    of training maps, where it shows how far the agent is ahead on the maps it has practised.
    The best model is still chosen on the validation maps.

    ``initial_eval`` scores the model once before the first training step. That is the starting
    point of a run that continues from a trained model.
    """

    def __init__(
        self,
        map_seeds: Sequence[int],
        env_kwargs: dict[str, Any],
        run_dir: Path,
        eval_freq: int = 25_000,
        verbose: int = 1,
        train_seeds: Optional[Sequence[int]] = None,
        initial_eval: bool = False,
    ) -> None:
        super().__init__(verbose)
        self.map_seeds = map_seeds
        self.train_seeds = train_seeds
        self.initial_eval = initial_eval
        self.env_kwargs = env_kwargs
        self.run_dir = Path(run_dir)
        self.eval_freq = eval_freq
        self.rank_by = "mean_coverage" if env_kwargs.get("regrow_prob", 0.0) > 0.0 else "coverage"
        self.best_score = (-1.0, 0.0)
        self.best: dict[str, float] = {}
        self.last_eval = 0
        self.started = 0.0
        self.episodes = 0
        self.maps_seen: set[int] = set()

    def _on_training_start(self) -> None:
        self.started = time.time()
        for name in ("progress.csv", "progress_train.csv") if self.train_seeds is not None else ("progress.csv",):
            with open(self.run_dir / name, "w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "minutes", *METRICS])
        with open(self.run_dir / "train_episodes.csv", "w", newline="") as f:
            csv.writer(f).writerow(EPISODE_COLUMNS)
        if self.initial_eval:
            self._validate()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.episodes += 1
                self.maps_seen.add(info["map_seed"])
                row = {
                    **info,
                    "timesteps": self.num_timesteps,
                    "success": int(info["is_success"]),
                    "return": round(info["episode"]["r"], 4) if "episode" in info else "",  # added by SB3's Monitor
                }
                with open(self.run_dir / "train_episodes.csv", "a", newline="") as f:
                    csv.writer(f).writerow([round(row[c], 4) if isinstance(row[c], float) else row[c] for c in EPISODE_COLUMNS])
        if self.num_timesteps - self.last_eval >= self.eval_freq:
            self._validate()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self.last_eval:
            self._validate()

    def _validate(self) -> None:
        self.last_eval = self.num_timesteps
        result = evaluate(self.model, self.map_seeds, self.env_kwargs)
        minutes = (time.time() - self.started) / 60
        with open(self.run_dir / "progress.csv", "a", newline="") as f:
            csv.writer(f).writerow([self.num_timesteps, round(minutes, 2), *(round(result[m], 4) for m in METRICS)])
        for name in METRICS:
            self.logger.record(f"validation/{name}", result[name])
        practised = ""
        if self.train_seeds is not None:
            seen = evaluate(self.model, self.train_seeds, self.env_kwargs)
            with open(self.run_dir / "progress_train.csv", "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, round(minutes, 2), *(round(seen[m], 4) for m in METRICS)])
            practised = f" | on its training maps: coverage {seen['coverage']:6.1%}, fully mowed {seen['success']:4.0%}"

        score = (result[self.rank_by], -result["steps"])
        is_best = score > self.best_score
        if is_best:
            self.best_score, self.best = score, {"timesteps": self.num_timesteps, **result}
            # Saved under another name first, so that nothing ever reads a half-written file.
            self.model.save(self.run_dir / "best_model_new")
            os.replace(self.run_dir / "best_model_new.zip", self.run_dir / "best_model.zip")
        if self.verbose:
            regrowth = f" (average {result['mean_coverage']:.1%})" if self.rank_by == "mean_coverage" else ""
            print(
                f"{self.num_timesteps:>9,} steps | {minutes:5.1f} min | coverage {result['coverage']:6.1%}{regrowth} | "
                f"fully mowed {result['success']:4.0%} | steps {result['steps']:5.1f} | "
                f"blocked moves {result['invalid_moves']:5.1f}{practised}{' | best so far' if is_best else ''}",
                flush=True,
            )
        save_curve(self.run_dir)


class SampledActions:
    """A trained PPO model that draws each action from its policy instead of taking the most
    likely one. ``evaluate`` asks every policy for its deterministic action, so this wrapper is
    how the sampling policy gets scored."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(self, obs: Any, state: Any = None, episode_start: Any = None, deterministic: bool = True):
        return self.model.predict(obs, deterministic=False)


class TrainedAgent:
    """A model saved by a training script, with the ``predict(obs)`` interface of the baselines.

    It accepts the dict observation (single or batched) and converts it to what the model was
    trained on, so ``evaluate`` can drive every agent the same way. The
    observation must have either the agent's own layout or every optional part switched on
    (the parts the agent was trained without are then dropped). ``observation_kwargs`` holds the
    environment settings of the agent's own layout, and ``evaluate`` applies those by itself.
    """

    def __init__(self, run_dir: Union[str, Path], which: str = "best_model") -> None:
        self.run_dir = Path(run_dir)
        self.config = json.loads((self.run_dir / "config.json").read_text())
        self.model = ALGOS[self.config["algo"]].load(self.run_dir / which, device="cpu")
        self.size = int(self.config["env_kwargs"]["size"])
        self.flat = self.config["env_kwargs"]["obs_mode"] == "flat"
        self.observation_kwargs = {
            key: bool(self.config["env_kwargs"].get(key, False))
            for key in ("observe_last_position", "observe_visits", "observe_budget")
        }
        self.channels = map_channels(self.observation_kwargs["observe_last_position"], self.observation_kwargs["observe_visits"])

    def predict(self, obs: Any, state: Any = None, episode_start: Any = None, deterministic: bool = True):
        if isinstance(obs, dict):
            grid = obs["map"]
            if grid.shape[-1] != self.size:
                raise ValueError(f"this agent was trained on a {self.size} x {self.size} lawn, not {grid.shape[-1]} x {grid.shape[-1]}")
            everything = map_channels(True, True)
            with_budget = self.observation_kwargs["observe_budget"]
            if grid.shape[-3] == len(everything):
                grid = grid[..., [everything.index(c) for c in self.channels], :, :]
            elif self.channels == OBS_CHANNELS and grid.shape[-3] > len(OBS_CHANNELS):
                grid = grid[..., : len(OBS_CHANNELS), :, :]
            elif grid.shape[-3] != len(self.channels):
                names = ", ".join(c.replace("_", " ") for c in self.channels)
                raise ValueError(f"this agent was trained with the map channels {names}; give it those, or every optional channel")
            if with_budget and "budget" not in obs:
                raise ValueError("this agent was trained with the remaining budget in its observation; use observe_budget=True")
            if self.flat:
                cells = grid.reshape(len(grid), -1) if grid.ndim == 4 else grid.ravel()
                obs = np.concatenate([cells, obs["budget"]], axis=-1) if with_budget else cells
            else:
                obs = {"map": grid, "budget": obs["budget"]} if with_budget else {"map": grid}
        return self.model.predict(obs, deterministic=deterministic)
