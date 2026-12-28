# Drone Over the Dunes

**November Camp · Day 8 · Sunday, 22 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/exam-d2-drone-over-the-dunes) · [Data files](https://www.kaggle.com/competitions/exam-d2-drone-over-the-dunes/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

A delivery drone sees only two camera frames of the desert below. Choose its best move: up, right, down, left or hover.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,action` | 1,500 | Accuracy · higher is better |

## Task

A small company delivers medicine to desert camps with drones. A drone flies low over the dunes and has to land
on the landing pad of the camp. On the way there are rocks and palm trees, patches of sandstorm that blow the
drone around, and a falcon that does not like drones.

The drone has a camera that looks straight down. It sees the map as a small picture. The drone does not know where
anything is. It only gets pixels.

Your job: for each test observation (two camera pictures), say **which action is the best one now**.

## The rules of the world

These rules are also the docstring of `drone_env.py`, and the simulator follows them exactly.

**The map.** 7 x 7 cells, seen from above. Row 0 is the top, column 0 is the left side. Every cell is one of:

| cell | what happens there |
|---|---|
| sand | nothing |
| sandstorm (striped sand) | the wind can push the drone away (see below) |
| landing pad (dark square with an H) | the goal: landing gives reward **+1** and ends the episode |
| rock (grey stone) | crash: reward **-1**, the episode ends |
| palm tree (green leaves, brown trunk) | crash: reward **-1**, the episode ends |

A map has 1 landing pad, 3 to 5 rocks, 2 to 4 palm trees and 4 to 8 sandstorm cells (in one or two patches;
when two patches overlap there can be fewer).
From every sand or sandstorm cell the drone can reach the pad. Every map is different and is made at random,
so you have to read the map from the picture.

**One step of the game.**

1. The drone moves one cell: `0` up, `1` right, `2` down, `3` left, `4` hover (stay where it is).
   A move into the border keeps the drone where it is.
2. **Sandstorm.** If the drone *started* the step on a sandstorm cell (whatever the action, hover too), then with
   probability 1/2 the wind pushes it one more cell, in one of the four directions (up, right, down, left, each
   with probability 1/8). A push into the border does nothing. Only the cell where the drone ends counts.
   Flying *into* a sandstorm is safe. Leaving it, or staying in it, is risky.
3. **The falcon** (brown wings, yellow head) flies one cell per step along its velocity `(vr, vc)`: `vr` and `vc`
   are -1, 0 or +1 and not both 0, so it flies straight or diagonally (8 directions). Before it moves, every part
   of the velocity that would take it off the map changes sign: it bounces off the border. Otherwise its velocity
   never changes. The falcon flies over everything (rocks, palm trees, the pad). It does not chase the drone.
4. **Result of the step**, checked in this order:
   - the drone ends on a rock or a palm tree: crash, reward -1, the episode ends;
   - the drone ends on the falcon's new cell, or the drone and the falcon swapped cells: crash, reward -1, the
     episode ends;
   - the drone ends on the landing pad: landed, reward +1, the episode ends;
   - otherwise reward 0 and the game goes on.

**What "best" means.** There is no cost per step. Future rewards are discounted with **gamma = 0.95**: a landing
after k more steps is worth 0.95^k now, so landing sooner is better, and a crash is the worst. The best action is the
one with the highest expected discounted return, Q*(state, action). There is no time limit.

**The pictures.** Every cell is drawn as 8 x 8 pixels, so a frame is 56 x 56 pixels, RGB (`uint8`). An
**observation** is the last two frames, the older one first: shape `(2, 56, 56, 3)`. The falcon looks the same
whatever its direction. The pictures are a little noisy: every object has a slightly different colour, the pad,
rocks and palm trees sit at a small random offset inside their cell, the drone and the falcon at a small random
offset in every frame, and every frame has a few random sand speckles. The objects are always easy to recognise.

## What you know

Given: the rules above, the simulator `drone_env.py`, a logbook of random play, and the test observations.

Hidden: the numbers behind the pixels of the test observations (the map, the drone cell, the falcon cell and its
velocity) and, of course, the best actions.

## Files

| file | content | what it is |
|---|---|---|
| `drone_env.py` | the class `DroneEnv` | the simulator of the game, with the rules in its docstring |
| `logbook.npz` | `frames` (93846, 56, 56, 3) uint8, `frame_index`, `action`, `reward`, `done`, `episode` (80032 each) | 6,907 episodes of a random player, 80,032 moves |
| `test.npz` | `id` (1500,) text, `obs` (1500, 2, 56, 56, 3) uint8 | the observations to answer |
| `sample_submission.csv` | 1,500 rows: `id, action` | the submission format (always `4` = hover) |

### The logbook

The frames are stored once. For move `t` (0 to 80,031), with `i = frame_index[t]`:

- the player saw `frames[i]` and `frames[i + 1]` (older first),
- pressed `action[t]` and got `reward[t]`,
- and then saw `frames[i + 1]` and `frames[i + 2]`.

`done[t]` is `True` when the move ended the episode (a landing or a crash). The player pressed one of the five
actions at random, each with probability 1/5. It stopped an episode after 40 moves; on such a last move `done` is
`False`, because the game itself was not over. `episode[t]` is the number of the episode. Every episode has its own
map and starts with `env.reset()`. Of the 80,032 moves, 340 landed (+1), 6,187 crashed (-1), all others gave 0.

```python
import sys, numpy as np
DATA = "/kaggle/input/exam-d2-drone-over-the-dunes"
sys.path.append(DATA)
from drone_env import DroneEnv, ACTIONS

log = np.load(f"{DATA}/logbook.npz")
frames, idx = log["frames"], log["frame_index"]
t = 100
i = idx[t]
obs, next_obs = frames[i:i + 2], frames[i + 1:i + 3]          # each has shape (2, 56, 56, 3)
print(ACTIONS[log["action"][t]], log["reward"][t], log["done"][t])

test = np.load(f"{DATA}/test.npz")
ids, test_obs = test["id"], test["obs"]                       # test_obs has shape (1500, 2, 56, 56, 3)
```

### The simulator

```python
env = DroneEnv()
obs = env.reset(seed=7)                   # a new random map; obs has shape (2, 56, 56, 3)
obs, reward, done = env.step(1)           # fly right
print(env.kinds)                          # the hidden map: 0 sand, 1 sandstorm, 2 pad, 3 rock, 4 palm tree
print(env.drone, env.falcon, env.vel)     # the hidden state: drone cell, falcon cell, falcon velocity

import matplotlib.pyplot as plt
plt.imshow(obs[1]); plt.show()            # the newest frame
```

You can play as many games as you like. The simulator draws its pictures in the same way as the test pictures,
and it shows you its hidden state. Its helper functions (`move`, `falcon_step`, `draw`, ...) can be used too.

### The test observations

Every test observation comes from a random map and a random state where the game is not over. The older frame
shows the state one step before (after a random action, so the drone may be in the same cell, one cell away, or
two cells away after a sandstorm push).
In every test observation one action is clearly better than all others: its Q* is at least 0.02 higher than the
second best. Many test observations are chosen
so that flying straight toward the pad is not the best action. The id is only a name: `D00417` is test observation
number 417.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/exam-d2-drone-over-the-dunes/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv). The competition also provides [`drone_env.py`](drone_env.py), supplied with the data.

## Submission and evaluation

Upload `submission.csv` with the columns `id, action`, one row for every test observation. `action` is a whole
number: `0` up, `1` right, `2` down, `3` left, `4` hover.

```
id,action
D00000,4
D00001,3
```

The score is **accuracy**: the share of test observations where your action is the best one. The leaderboard shows
it as a fraction (0.75 means 75%). The public leaderboard uses 30% of the test observations (450). The other 70%
(1,050) are the private leaderboard. Only the private leaderboard decides the ranking. You see it after the end.

## Exam rules

- Individual work. Do not talk to anyone about the task during the exam.
- No LLM assistants or chatbots (ChatGPT, Gemini, Copilot, Claude and the like). No code completion by AI.
- No external data. Everything you need is in the files.
- Allowed libraries: numpy, pandas, scikit-learn, PyTorch, torchvision, opencv, scikit-image, gymnasium.
  Pretrained ImageNet models (for example from torchvision) are allowed.
- Work in a Kaggle Notebook. A GPU is available.

## Baseline

The starter notebook loads the data and writes a submission file in the right format. Its answer is the baseline, `sample_submission.csv`: it always answers `4` (hover).
It scores **0.21333** on the public leaderboard and **0.19429** on the private leaderboard.

## Hints

1. Why do you get two frames? What can you not know from one frame?
2. You can play the simulator as much as you like, and it tells you its hidden state. What does that let you do
   that the logbook cannot?
3. The rules of the world are all written down. Do you have to learn everything from rewards?
4. The picture is a grid of 8 x 8 cells. How many different things can one cell show? Do you need a big network to
   tell them apart?
5. Only 340 of the 80,032 logged moves reach the pad. What can a network trained on the logbook learn from all the
   other moves?
6. The world looks the same when you turn it or mirror it. What happens to the actions when you do that?
