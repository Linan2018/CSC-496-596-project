"""Train PPO (Stable-Baselines3) on the lawn-mowing environment.

    .venv/bin/python train_ppo.py --train-maps 100                 # 100 training maps, seed 0
    .venv/bin/python train_ppo.py --help                           # every setting

The environment, the network, the validation and the files of the run folder are those of
``train_dqn.py``, which holds the code; only the learning algorithm and its settings differ.
PPO learns a distribution over the moves, so ``results.json`` scores the finished agent three
ways: with its most likely move, with 5% random moves and with its moves drawn from the policy.
"""
from train_dqn import main

if __name__ == "__main__":
    main(algo="ppo")
