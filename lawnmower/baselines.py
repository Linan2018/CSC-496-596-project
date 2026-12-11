"""Non-learning baselines. They act on observations, so they can be evaluated exactly like
a trained agent. ``predict`` mirrors the Stable-Baselines3 signature."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Optional

import numpy as np

from .env import MOVES, OBS_CHANNELS


def obs_to_map(obs: Any) -> np.ndarray:
    """Return the (channels, size, size) map from a dict or flat observation (or a batch)."""
    if isinstance(obs, dict):
        return np.asarray(obs["map"])
    flat = np.asarray(obs)
    n = flat.shape[-1]
    # A flat observation is the map (3 channels plus up to 2 optional ones) followed by the
    # budget if it is observed. Its length tells which of these layouts it has.
    layouts = [
        (n_ch, size)
        for n_ch in range(len(OBS_CHANNELS), len(OBS_CHANNELS) + 3)
        for budget in (0, 1)
        for size in [math.isqrt((n - budget) // n_ch)]
        if n_ch * size * size + budget == n
    ]
    if len(layouts) != 1:
        raise ValueError(f"cannot tell the layout of a flat observation with {n} values; use obs_mode='dict'")
    n_ch, size = layouts[0]
    return flat[..., : n_ch * size * size].reshape(*flat.shape[:-1], n_ch, size, size)


class _Policy:
    def act(self, grid: np.ndarray) -> int:
        raise NotImplementedError

    def predict(self, obs: Any, state: Any = None, episode_start: Any = None, deterministic: bool = True):
        grid = obs_to_map(obs)
        if grid.ndim == 4:  # batch from a VecEnv
            return np.array([self.act(g) for g in grid]), state
        return self.act(grid), state


class RandomPolicy(_Policy):
    """Uniformly random actions."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, grid: np.ndarray) -> int:
        return int(self.rng.integers(len(MOVES)))


class GreedyPolicy(_Policy):
    """Follow a shortest path to the nearest unmowed cell (breadth-first search).

    Ties are broken by action order (up, down, left, right), so the policy is deterministic.
    """

    def act(self, grid: np.ndarray) -> int:
        obstacles, unmowed, agent = grid[0] > 0.5, grid[1] > 0.5, grid[2]
        size = obstacles.shape[0]
        start = tuple(int(v) for v in np.unravel_index(int(agent.argmax()), agent.shape))
        seen = {start}
        queue: deque[tuple[int, int, int]] = deque()  # (row, col, first action on the path)
        for action, (dr, dc) in enumerate(MOVES):
            queue.append((start[0] + dr, start[1] + dc, action))
        while queue:
            r, c, first = queue.popleft()
            if not (0 <= r < size and 0 <= c < size) or obstacles[r, c] or (r, c) in seen:
                continue
            if unmowed[r, c]:
                return first
            seen.add((r, c))
            for dr, dc in MOVES:
                queue.append((r + dr, c + dc, first))
        return 0  # nothing left to mow
