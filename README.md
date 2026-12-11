# Reinforcement Learning for Lawn Mowing (CSC 596)

A Gymnasium environment for grid coverage and two non-learning baselines.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python check_setup.py          # optional: packages, cores, memory, same maps and baselines as recorded
```

`requirements-tested.txt` lists the exact versions the project was written with.

## Use the environment

```python
from lawnmower import LawnMowerEnv, GreedyPolicy

env = LawnMowerEnv(size=10, obstacle_density=0.15, n_walls=0, reward="new_cell_step_penalty")
obs, info = env.reset(seed=0)
policy = GreedyPolicy()
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(policy.predict(obs)[0])
    done = terminated or truncated
print(info["coverage"], info["steps"], info["is_success"])
```

It is also registered as `gymnasium.make("LawnMower-v0")` after `import lawnmower`.

| Part | Definition |
|---|---|
| Actions | `0` up, `1` down, `2` left, `3` right. A move into an obstacle or the edge uses a step and leaves the mower in place. |
| Observation | `obs_mode="dict"`: `map` of shape `(3, size, size)` with channels obstacles, unmowed grass, mower position. `obs_mode="flat"`: the same values in one vector. |
| Optional observation parts | `observe_last_position=True` adds a map channel with the cell the mower stood on before its latest action (empty before the first move, equal to the mower's cell after a blocked move). `observe_visits=True` adds a map channel that counts the steps the mower has ended on each cell, including blocked moves, divided by 10 and capped at 1. `observe_budget=True` adds `budget` (remaining steps / step budget). |
| Episode end | All grass mowed (`terminated`), or the step budget (`max_steps`, default `2 * size * size`) is used up. Running out of steps is `truncated`, because the agent does not see the budget; with `observe_budget=True` it is `terminated`. |
| Regrowth | `regrow_prob` (default `0`, grass never regrows) is the chance, after every step, that each mowed cell grows back. The cell under the mower never does. Mowing regrown grass earns the new-cell reward again, and `info["mean_coverage"]` and `info["regrown"]` track the effect. |
| Rewards | `completion_only` (+10 at full coverage), `new_cell` (+1 per newly mowed cell, +10 at full coverage), `new_cell_step_penalty` (the same with -0.1 per step), `revisit_penalty` (+1 per newly mowed cell, -1 for a move onto a mowed cell or a blocked move, +10 at full coverage). A dict with any of `new_cell`, `revisit`, `blocked`, `completion`, `step` sets custom values. |
| Maps | `obstacle_density` scatters single-cell obstacles; `n_walls` adds dividing walls with one-cell doors. Both accept a `(low, high)` range that is sampled per episode. The grass is always one connected region. |
| Map sets | `map_seeds=[...]` restricts episodes to a fixed pool of maps (for a finite training set, or separate validation and test sets). `reset(options={"map_seed": k})` loads one specific map. |
| Metrics in `info` | `coverage`, `mean_coverage`, `is_success`, `steps`, `revisits`, `invalid_moves`, `regrown`, `map_seed`. These do not depend on the reward design. |

## Train DQN or PPO

```bash
.venv/bin/python train_dqn.py                      # default settings, seed 0
.venv/bin/python train_dqn.py --seed 1 --reward new_cell --gamma 0.95
.venv/bin/python train_dqn.py --observe-last-position   # state with the last-position channel
.venv/bin/python train_dqn.py --observe-visits          # state with the visit-count channel
.venv/bin/python train_dqn.py --reward revisit_penalty  # -1 for every move that mows nothing
.venv/bin/python train_dqn.py --observe-visits --set-reward completion=100   # default reward with +100 at full coverage
.venv/bin/python train_dqn.py --train-maps 1            # baseline: every episode on the same map
.venv/bin/python train_dqn.py --train-maps 100 --conv-layers 6   # 100 training maps, CNN with 6 convolutions instead of 2
.venv/bin/python train_ppo.py --train-maps 100          # PPO instead of DQN, same network and files
.venv/bin/python train_dqn.py --train-set validation    # adaptation: train on the validation maps themselves
.venv/bin/python train_dqn.py --train-set validation --init-from runs/dqn_cnn_new_cell_step_penalty_maps100_s0   # the same, starting from a trained model
.venv/bin/python train_dqn.py --help               # every setting
```

`train_dqn.py` trains the Stable-Baselines3 `DQN` on the training maps. Every 25,000 steps it runs the agent without exploration on the 100 validation maps, prints the result and keeps the best model. A run of 300,000 steps takes about 18 minutes on a laptop. Each episode uses a map drawn at random from the training maps, so a run sees about 1,500 different maps. A run writes its files to `runs/dqn_<arch>_<reward>_s<seed>/` (the folder name gains `_lastpos`, `_visits` or `_budget` when those observation parts are switched on, the changed values after the reward name when `--set-reward` is used, e.g. `_completion100`, `_maps<n>` when `--train-maps` limits the training maps, the number of convolutions after `cnn` when `--conv-layers` changes it, `_onval` for `--train-set validation` and `_ft` for `--init-from`):

| File | Content |
|---|---|
| `best_model.zip` | the model with the highest validation coverage (ties: fewer steps) |
| `final_model.zip` | the model after the last training step |
| `learning_curve.png` | the learning curves of the run (coverage, return and blocked moves against training steps), redrawn after every validation run |
| `train_episodes.csv` | one row per training episode: coverage, steps, blocked moves, return, map seed |
| `progress.csv` | the validation curve: one row per validation run |
| `progress_train.csv` | the same scoring on the training maps; only written with at most 100 training maps (`--train-maps`) |
| `config.json` | every setting of the run |
| `results.json` | validation results of the best model, without exploration and with 5% random actions, plus the greedy and random baselines on the same maps, and the number of training episodes and maps; `training_maps` holds the best and the final model on the training maps (of more than 100, on 100 of those the run has played) |

`train_ppo.py` trains the Stable-Baselines3 `PPO` with the same environment, network, validation and files; its folders start with `ppo_`, and `results.json` also scores the agent with its moves drawn from the policy (`ppo_sampled`). Its settings (`--n-envs`, `--n-steps`, `--epochs`, ...) are listed by `--help`.

With `--train-set validation` the agent trains on the validation maps, so its validation results show how well it learns those maps, not how it does on unseen ones. `--init-from` loads the best model of an earlier run (same network and observation) before training; DQN then keeps epsilon at `--final-eps` from the first step, and the model is scored once before training starts.

The map seeds are split in `lawnmower/evaluation.py`: `TRAIN_MAPS` (100,000 maps), `VAL_MAPS` (100) and `TEST_MAPS` (100). Training never uses the validation or test maps. Use the test maps only for the final numbers:

```python
from lawnmower.evaluation import TEST_MAPS, evaluate
from lawnmower.training import TrainedAgent

agent = TrainedAgent("runs/dqn_cnn_new_cell_step_penalty_s0")
print(evaluate(agent, TEST_MAPS))                    # coverage, success, steps, ...
print(evaluate(agent, TEST_MAPS, {"n_walls": 2}))    # the same agent on harder maps
```

`evaluate` gives each loaded agent the observation parts it was trained with, so agents with different state encodings are scored with the same call.

The figures can be redrawn from the saved data at any time, and several groups of runs can be drawn into one figure (the mean of each group, with every run as a thin line):

```bash
.venv/bin/python -m lawnmower.plotting runs/*/
.venv/bin/python -m lawnmower.plotting --out figures/state_encoding.png \
    --compare "Map only=runs/dqn_cnn_new_cell_step_penalty_s?" \
              "Map + last position=runs/dqn_cnn_new_cell_step_penalty_lastpos_s?"
```

A group can also name CSV files instead of run folders. This draws the one-map agents on their own training map next to their validation results:

```bash
.venv/bin/python -m lawnmower.plotting --out figures/one_map.png \
    --compare "Many maps, on unseen maps=runs/dqn_cnn_new_cell_step_penalty_s?" \
              "One map, on unseen maps=runs/dqn_cnn_new_cell_step_penalty_maps1_s?" \
              "One map, on its own map=runs/dqn_cnn_new_cell_step_penalty_maps1_s?/progress_train.csv"
```

## Experiments of the final report

```bash
.venv/bin/python run_experiments.py list                  # every run of the plan and how far it is
.venv/bin/python run_experiments.py run --dry-run         # print the training commands, start nothing
.venv/bin/python run_experiments.py run                   # train every run that is not finished
.venv/bin/python run_experiments.py run baseline exp3 --jobs 4
.venv/bin/python run_experiments.py summary               # table of the finished runs, saved to figures/final/
```

`run_experiments.py` holds the plan: a baseline and five experiments that each change one thing. Every setting is trained with seeds 0, 1 and 2 for 300,000 steps and scored on its training maps and on the validation maps.

| Experiment | Setting |
|---|---|
| `baseline` | DQN, small CNN, 100 training maps |
| `exp1` | deeper CNN (6 convolutions) |
| `exp2` | PPO |
| `exp3` | visit counts in the state |
| `exp4` | 1, 10 and 1,000 training maps, and a new map in every episode |
| `exp5` | adaptation: the baseline continued on the validation maps, against a new agent trained on them |

`run` trains several runs side by side (`--jobs`, by default the number of CPU cores minus 2), skips the finished ones and writes each run's output to `train.log` in its folder, so it can be stopped with Ctrl+C and started again. `--seeds 0` limits it to one seed. For a rehearsal of a minute or two, give a short training and another folder: `run --timesteps 300 --runs-dir /tmp/rehearsal`.

## Files

- `lawnmower/env.py` - the environment
- `lawnmower/maps.py` - map generation
- `lawnmower/baselines.py` - random and greedy (nearest unmowed cell) policies
- `lawnmower/evaluation.py` - train / validation / test map seeds and `evaluate()`
- `lawnmower/training.py` - CNN, validation callback and model loader shared by training scripts
- `lawnmower/plotting.py` - learning-curve figures
- `train_dqn.py` - DQN training
- `train_ppo.py` - PPO training (runs the code of `train_dqn.py`)
- `run_experiments.py` - the experiments of the final report: runs them and collects the results
- `check_setup.py` - checks a machine before training: packages, cores and memory, the maps, the baselines and the saved agents
