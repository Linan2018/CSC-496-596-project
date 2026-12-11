"""Map splits and policy evaluation shared by every experiment."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from .env import LawnMowerEnv

# Disjoint map seeds. Train on TRAIN_MAPS, choose models and hyperparameters on VAL_MAPS,
# and keep TEST_MAPS for the final numbers of the report.
TRAIN_MAPS = range(100_000)
VAL_MAPS = range(1_000_000, 1_000_100)
TEST_MAPS = range(2_000_000, 2_000_100)

METRICS = ("coverage", "success", "steps", "revisits", "invalid_moves", "mean_coverage", "return")


def _stack(observations: list) -> Any:
    if isinstance(observations[0], dict):
        return {key: np.stack([obs[key] for obs in observations]) for key in observations[0]}
    return np.stack(observations)


def evaluate(
    policy: Any,
    map_seeds: Sequence[int] = VAL_MAPS,
    env_kwargs: Optional[dict[str, Any]] = None,
    epsilon: float = 0.0,
    seed: int = 0,
) -> dict[str, float]:
    """Run one episode on every map and average the results.

    ``policy`` is anything with the Stable-Baselines3 ``predict(obs, deterministic=True)`` method:
    a trained model or one of the baselines. All maps run side by side, so the policy is called
    once per step with a batch of observations.

    ``epsilon`` replaces that share of the actions with random ones. A greedy policy that keeps
    pushing against an obstacle would otherwise repeat the move until the budget runs out.

    Returns the mean of each metric in ``METRICS`` (``success`` is the share of fully mowed maps;
    ``return`` depends on the reward design, the others do not) plus ``episodes``.
    """
    env_kwargs = {k: v for k, v in (env_kwargs or {}).items() if k != "map_seeds"}
    # A loaded agent knows which optional parts of the observation it was trained with.
    env_kwargs.update(getattr(policy, "observation_kwargs", {}))
    envs = [LawnMowerEnv(**env_kwargs) for _ in map_seeds]
    observations = [env.reset(seed=int(s), options={"map_seed": int(s)})[0] for env, s in zip(envs, map_seeds)]
    returns = np.zeros(len(envs))
    final: list[Optional[dict[str, Any]]] = [None] * len(envs)
    rng = np.random.default_rng(seed)

    running = list(range(len(envs)))
    while running:
        batch = _stack([observations[i] for i in running])
        actions = np.asarray(policy.predict(batch, deterministic=True)[0]).reshape(-1)
        if epsilon > 0.0:
            explore = rng.random(len(running)) < epsilon
            actions = np.where(explore, rng.integers(4, size=len(running)), actions)
        still_running = []
        for i, action in zip(running, actions):
            observations[i], reward, terminated, truncated, info = envs[i].step(int(action))
            returns[i] += reward
            if terminated or truncated:
                final[i] = info
            else:
                still_running.append(i)
        running = still_running

    result = {
        "coverage": float(np.mean([info["coverage"] for info in final])),
        "success": float(np.mean([info["is_success"] for info in final])),
        "steps": float(np.mean([info["steps"] for info in final])),
        "revisits": float(np.mean([info["revisits"] for info in final])),
        "invalid_moves": float(np.mean([info["invalid_moves"] for info in final])),
        "mean_coverage": float(np.mean([info["mean_coverage"] for info in final])),
        "return": float(returns.mean()),
        "episodes": len(envs),
    }
    return result
