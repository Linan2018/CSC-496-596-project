from gymnasium.envs.registration import register

from .baselines import GreedyPolicy, RandomPolicy
from .env import ACTION_NAMES, MOVES, REWARD_PRESETS, LawnMowerEnv
from .maps import LawnMap, generate_map, is_connected

register(id="LawnMower-v0", entry_point="lawnmower.env:LawnMowerEnv")

__all__ = [
    "ACTION_NAMES",
    "MOVES",
    "REWARD_PRESETS",
    "GreedyPolicy",
    "LawnMap",
    "LawnMowerEnv",
    "RandomPolicy",
    "generate_map",
    "is_connected",
]
