"""Lawn-mowing coverage environment (Gymnasium).

The mower moves on a grid with static obstacles and non-regrowing grass. Every newly
visited grass cell is mowed automatically. An episode ends when all grass is mowed or
when the step budget runs out. The agent observes the map (obstacles, unmowed grass and
its own position). The mower's last position, a visit count per cell and the remaining
budget can be added to the observation on request.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .maps import generate_map

# Action order follows the proposal: up, down, left, right (row, col deltas).
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES = ("up", "down", "left", "right")

# A reward is the sum of these terms: for mowing an unmowed cell, for moving onto a mowed
# cell, for a blocked move, for finishing the lawn, and for every step. Terms left out are 0.
REWARD_TERMS = ("new_cell", "revisit", "blocked", "completion", "step")

# The first three are the reward designs of the proposal; each adds one term to the previous.
# "revisit_penalty" charges every move that mows nothing (a revisit or a blocked move) instead.
REWARD_PRESETS: dict[str, dict[str, float]] = {
    "completion_only": {"new_cell": 0.0, "completion": 10.0, "step": 0.0},
    "new_cell": {"new_cell": 1.0, "completion": 10.0, "step": 0.0},
    "new_cell_step_penalty": {"new_cell": 1.0, "completion": 10.0, "step": -0.1},
    "revisit_penalty": {"new_cell": 1.0, "revisit": -1.0, "blocked": -1.0, "completion": 10.0, "step": 0.0},
}

OBS_CHANNELS = ("obstacles", "unmowed", "agent")
LAST_POSITION_CHANNEL = "last_position"  # optional channels, in this order after the three above
VISITS_CHANNEL = "visits"
VISIT_CAP = 10  # the visits channel holds min(count, VISIT_CAP) / VISIT_CAP

Range = Union[float, Sequence[float]]


def map_channels(observe_last_position: bool = False, observe_visits: bool = False) -> tuple[str, ...]:
    """Names of the map channels, in order, for the given observation settings."""
    optional = ((LAST_POSITION_CHANNEL,) if observe_last_position else ()) + ((VISITS_CHANNEL,) if observe_visits else ())
    return OBS_CHANNELS + optional


def _sample(value: Range, rng: np.random.Generator, integer: bool = False) -> float:
    """A scalar is used as is; a (low, high) pair is sampled uniformly (inclusive for ints)."""
    if np.isscalar(value):
        return int(value) if integer else float(value)
    low, high = value
    return int(rng.integers(int(low), int(high) + 1)) if integer else float(rng.uniform(low, high))


class LawnMowerEnv(gym.Env):
    """Grid coverage task.

    Args:
        size: side length of the square grid.
        obstacle_density: fraction of cells that become scattered obstacles. A ``(low, high)``
            pair is sampled per episode (mixed-difficulty training).
        n_walls: number of dividing walls with a one-cell door (narrow passages). A
            ``(low, high)`` pair is sampled per episode.
        max_steps: step budget. Defaults to ``2 * size * size``.
        regrow_prob: chance, after every step, that each mowed cell grows back (the cell under
            the mower never does). ``0`` (the default) gives the non-regrowing lawn of the
            proposal. Regrowth is memoryless, so the observation still describes the full state.
            The episode still ends early if all grass is mowed at the same moment.
        reward: a key of ``REWARD_PRESETS`` or a dict with any of the ``REWARD_TERMS``.
        obs_mode: ``"dict"`` -> ``{"map": (3, size, size)}``; ``"flat"`` -> the same values as
            one vector.
        observe_last_position: add a map channel that marks the cell the mower stood on
            before its latest action. It is empty at the start of an episode and equals the
            mower's current cell right after a blocked move.
        observe_visits: add a map channel that counts, for every cell, the steps the mower has
            ended on it (the start counts once, and a blocked move counts again for the cell the
            mower stays on). The count is divided by ``VISIT_CAP`` and capped at 1, so the
            observation changes whenever the mower goes round in a loop.
        observe_budget: add the remaining budget (remaining steps / ``max_steps``) to the
            observation, as ``"budget": (1,)`` in dict mode or one more value in flat mode.
        map_seeds: if given, every episode uses a map drawn from this pool of seeds (finite
            training set, or a fixed validation / test set). Otherwise maps are unlimited.
        random_start: start on a random grass cell instead of the top-left-most one.
        truncate_on_budget: report budget exhaustion as ``truncated`` instead of ``terminated``.
            By default this follows ``observe_budget``. An agent that cannot see the budget
            cannot tell the last step from any other, so running out of steps is a time limit
            (``truncated``) and learning algorithms still bootstrap from the final state. An agent
            that sees the budget reaches a real terminal state (``terminated``).

    ``reset(options={"map_seed": k})`` forces a specific map; ``options={"obstacles": array,
    "start": (row, col)}`` loads a hand-made one. The map seed of each episode is in ``info``.
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 8}

    def __init__(
        self,
        size: int = 10,
        obstacle_density: Range = 0.15,
        n_walls: Range = 0,
        max_steps: Optional[int] = None,
        regrow_prob: float = 0.0,
        reward: Union[str, dict[str, float]] = "new_cell_step_penalty",
        obs_mode: str = "dict",
        observe_last_position: bool = False,
        observe_visits: bool = False,
        observe_budget: bool = False,
        map_seeds: Optional[Sequence[int]] = None,
        random_start: bool = True,
        truncate_on_budget: Optional[bool] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        if obs_mode not in ("dict", "flat"):
            raise ValueError("obs_mode must be 'dict' or 'flat'")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode: {render_mode}")
        if isinstance(reward, str):
            if reward not in REWARD_PRESETS:
                raise ValueError(f"unknown reward preset {reward!r}; choose from {list(REWARD_PRESETS)}")
            reward = REWARD_PRESETS[reward]

        self.size = int(size)
        self.obstacle_density = obstacle_density
        self.n_walls = n_walls
        self.max_steps = int(max_steps) if max_steps is not None else 2 * self.size * self.size
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if not 0.0 <= regrow_prob <= 1.0:
            raise ValueError("regrow_prob must be in [0, 1]")
        self.regrow_prob = float(regrow_prob)
        unknown = set(reward) - set(REWARD_TERMS)
        if unknown:
            raise ValueError(f"unknown reward terms {sorted(unknown)}; choose from {list(REWARD_TERMS)}")
        self.reward_weights = {k: float(reward.get(k, 0.0)) for k in REWARD_TERMS}
        self.obs_mode = obs_mode
        self.observe_last_position = bool(observe_last_position)
        self.observe_visits = bool(observe_visits)
        self.channels = map_channels(self.observe_last_position, self.observe_visits)
        self.observe_budget = bool(observe_budget)
        self.map_seeds = None if map_seeds is None else np.asarray(map_seeds, dtype=np.int64)
        self.random_start = random_start
        self.truncate_on_budget = (not self.observe_budget) if truncate_on_budget is None else bool(truncate_on_budget)
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)
        map_space = spaces.Box(0.0, 1.0, (len(self.channels), self.size, self.size), np.float32)
        if obs_mode == "dict":
            parts = {"map": map_space}
            if self.observe_budget:
                parts["budget"] = spaces.Box(0.0, 1.0, (1,), np.float32)
            self.observation_space = spaces.Dict(parts)
        else:
            n = len(self.channels) * self.size * self.size + int(self.observe_budget)
            self.observation_space = spaces.Box(0.0, 1.0, (n,), np.float32)

        self.obstacles = np.zeros((self.size, self.size), dtype=bool)
        self.mowed = np.zeros((self.size, self.size), dtype=bool)
        self.visits = np.zeros((self.size, self.size), dtype=np.int64)
        self.agent_pos = (0, 0)
        self.last_pos: Optional[tuple[int, int]] = None
        self.start_pos = (0, 0)
        self.map_seed: Optional[int] = None
        self.n_grass = 0
        self.n_mowed = 0
        self.steps = 0
        self.revisits = 0
        self.invalid_moves = 0
        self.regrown = 0
        self._coverage_sum = 0.0

    # ------------------------------------------------------------------ core API

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        super().reset(seed=seed)
        options = options or {}

        if "obstacles" in options:
            obstacles = np.array(options["obstacles"], dtype=bool)
            if obstacles.shape != (self.size, self.size):
                raise ValueError(f"obstacles must have shape {(self.size, self.size)}")
            free = np.argwhere(~obstacles)
            start = tuple(int(v) for v in options.get("start", free[0]))
            if obstacles[start]:
                raise ValueError("start must be a grass cell")
            self.map_seed = None
            density, n_walls = float(obstacles.mean()), None
        else:
            if "map_seed" in options:
                self.map_seed = int(options["map_seed"])
            elif self.map_seeds is not None:
                self.map_seed = int(self.np_random.choice(self.map_seeds))
            else:
                self.map_seed = int(self.np_random.integers(2**31 - 1))
            rng = np.random.default_rng(self.map_seed)
            density = _sample(self.obstacle_density, rng)
            n_walls = _sample(self.n_walls, rng, integer=True)
            lawn = generate_map(self.size, density, n_walls, self.random_start, rng)
            obstacles, start = lawn.obstacles, lawn.start

        self.obstacles = obstacles
        self.start_pos = self.agent_pos = start
        self.last_pos = None
        self.mowed = np.zeros_like(obstacles)
        self.mowed[start] = True  # the mower starts on a cell, so that cell is mowed
        self.visits = np.zeros(obstacles.shape, dtype=np.int64)
        self.visits[start] = 1
        self.n_grass = int((~obstacles).sum())
        self.n_mowed = 1
        self.steps = self.revisits = self.invalid_moves = self.regrown = 0
        self._coverage_sum = 0.0

        info = self._info()
        info.update(obstacle_density=density, n_walls=n_walls)
        return self._obs(), info

    def step(self, action: int):
        dr, dc = MOVES[int(action)]
        r, c = self.agent_pos[0] + dr, self.agent_pos[1] + dc
        inside = 0 <= r < self.size and 0 <= c < self.size
        valid = inside and not self.obstacles[r, c]

        self.last_pos = self.agent_pos
        new_cell = False
        if valid:
            self.agent_pos = (r, c)
            new_cell = not self.mowed[r, c]
            if new_cell:
                self.mowed[r, c] = True
                self.n_mowed += 1
            else:
                self.revisits += 1
        else:
            self.invalid_moves += 1  # blocked moves still use up a step
        self.visits[self.agent_pos] += 1
        self.steps += 1

        completed = self.n_mowed == self.n_grass
        if self.regrow_prob > 0.0 and not completed:
            regrow = self.mowed & (self.np_random.random(self.mowed.shape) < self.regrow_prob)
            regrow[self.agent_pos] = False
            self.mowed[regrow] = False
            n_regrown = int(regrow.sum())
            self.n_mowed -= n_regrown
            self.regrown += n_regrown
        self._coverage_sum += self.coverage
        out_of_budget = self.steps >= self.max_steps and not completed
        w = self.reward_weights
        terms = {
            "new_cell": w["new_cell"] if new_cell else 0.0,
            "revisit": w["revisit"] if valid and not new_cell else 0.0,
            "blocked": w["blocked"] if not valid else 0.0,
            "completion": w["completion"] if completed else 0.0,
            "step": w["step"],
        }
        reward = float(sum(terms.values()))
        terminated = completed or (out_of_budget and not self.truncate_on_budget)
        truncated = out_of_budget and self.truncate_on_budget

        info = self._info()
        info["reward_terms"] = terms
        info["event"] = "new_cell" if new_cell else ("revisit" if valid else "invalid")
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ helpers

    @property
    def coverage(self) -> float:
        return self.n_mowed / self.n_grass if self.n_grass else 0.0

    @property
    def mean_coverage(self) -> float:
        """Coverage averaged over the steps taken so far; the main metric when grass regrows."""
        return self._coverage_sum / self.steps if self.steps else self.coverage

    def _obs(self):
        grid = np.zeros((len(self.channels), self.size, self.size), dtype=np.float32)
        grid[0] = self.obstacles
        grid[1] = ~self.obstacles & ~self.mowed
        grid[2][self.agent_pos] = 1.0
        if self.observe_last_position and self.last_pos is not None:
            grid[self.channels.index(LAST_POSITION_CHANNEL)][self.last_pos] = 1.0
        if self.observe_visits:
            grid[self.channels.index(VISITS_CHANNEL)] = np.minimum(self.visits, VISIT_CAP) / VISIT_CAP
        if not self.observe_budget:
            return {"map": grid} if self.obs_mode == "dict" else grid.ravel()
        budget = np.array([(self.max_steps - self.steps) / self.max_steps], dtype=np.float32)
        return {"map": grid, "budget": budget} if self.obs_mode == "dict" else np.concatenate([grid.ravel(), budget])

    def _info(self) -> dict[str, Any]:
        """Task metrics that do not depend on the reward design."""
        return {
            "coverage": self.coverage,
            "mean_coverage": self.mean_coverage,
            "regrown": self.regrown,
            "n_mowed": self.n_mowed,
            "n_grass": self.n_grass,
            "steps": self.steps,
            "remaining_steps": self.max_steps - self.steps,
            "revisits": self.revisits,
            "invalid_moves": self.invalid_moves,
            "is_success": self.n_mowed == self.n_grass,
            "map_seed": self.map_seed,
        }

    # ------------------------------------------------------------------ rendering

    def render(self):
        if self.render_mode == "ansi":
            return self._render_ansi()
        if self.render_mode == "rgb_array":
            return self._render_rgb()
        return None

    def _render_ansi(self) -> str:
        rows = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                if (r, c) == self.agent_pos:
                    row.append("A")
                elif self.obstacles[r, c]:
                    row.append("#")
                else:
                    row.append("." if self.mowed[r, c] else '"')
            rows.append(" ".join(row))
        rows.append(f"step {self.steps}/{self.max_steps}  coverage {self.coverage:.0%}")
        return "\n".join(rows)

    def _render_rgb(self, cell: int = 32) -> np.ndarray:
        colors = np.empty((self.size, self.size, 3), dtype=np.uint8)
        colors[...] = (47, 143, 58)  # unmowed grass
        colors[self.mowed] = (168, 217, 138)
        colors[self.obstacles] = (107, 106, 102)
        img = colors.repeat(cell, axis=0).repeat(cell, axis=1)
        img[::cell, :] = img[:, ::cell] = (252, 252, 251)  # cell borders
        r, c = self.agent_pos
        pad = cell // 5
        img[r * cell + pad : (r + 1) * cell - pad + 1, c * cell + pad : (c + 1) * cell - pad + 1] = (42, 120, 214)
        return img
