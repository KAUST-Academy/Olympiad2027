# Pixel Pilot

**November Camp · Day 13 · Friday, 27 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/mock-pixel-pilot) · [Data files](https://www.kaggle.com/competitions/mock-pixel-pilot/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Learn to play a small arcade game from its frames.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 10,002 | Accuracy · higher is better |

## Task

Fruit and bombs fall from the sky. You fly a small pilot along the bottom of the screen. Catch the fruit, dodge the
bombs. Easy for a human. But your agent does not get the positions of the objects. It only gets **pixels**: 4 small,
noisy grey frames with clutter in the background.

You get the game itself as a Python file. Play it as often as you like and train any agent you want.
Then, for 10,002 test situations, say which move is best: **left**, **stay** or **right**.

## Data overview

The game (`pixel_pilot_env.py`, only numpy):

- The screen is a grid of 8 columns x 8 rows. Each cell is 6 x 6 pixels, so a frame is 48 x 48 pixels.
- The pilot is a short bar in the bottom row. Each step it moves one column left (action `0`), stays (`1`) or moves
  one column right (`2`). The walls stop it.
- Objects fall from the top. Fruit looks like a plus sign. A bomb looks like a hollow square.
- In each step every object falls one row. Some objects also drift one column left or right per step. They bounce
  off the side walls.
- When an object reaches the bottom row, it leaves the screen. If it lands in the pilot's column, fruit gives
  reward **+1**, and a bomb gives reward **-1 and the game ends**.
- At most 2 objects are on the screen at the same time. When there is room, a new object appears in the top row
  with probability 0.6 (random column, fruit 60%, bomb 40%, drift -1, 0 or +1).
- The picture is noisy: random background clutter, a few fixed shapes that look like fruit or bombs but never move,
  clutter that flickers from frame to frame (sometimes on top of the objects), and pixel noise.
- An observation is the stack of the **last 4 frames**, oldest first: a `uint8` array of shape `(4, 48, 48)`.
- The discount factor is **gamma = 0.95**. The goal of the game is to maximise the discounted return.

The test set:

- 10,002 observations (4-frame stacks) from games played by a reasonable but imperfect player.
- Each one comes from a different game. In the 3 steps before each test situation the pilot moved at random.
- The pilot is never at a wall in the test situations.
- The answer is the best action: the action with the highest expected discounted return (gamma = 0.95) when you play
  perfectly afterwards. We kept only situations where one action is clearly better than the other two.
- An object in the top row has just appeared, so its drift cannot be seen yet. The answer of such a situation is
  the best action for every possible drift.

There is no labelled training set. You learn from the game.

## How to load the files

```python
import os, sys, glob
import numpy as np, pandas as pd

def find(name):
    root = "/kaggle/input/mock-pixel-pilot"
    if os.path.exists(os.path.join(root, name)):
        return os.path.join(root, name)
    return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]

sys.path.insert(0, os.path.dirname(find("pixel_pilot_env.py")))
from pixel_pilot_env import PixelPilotEnv, GAMMA

test = pd.read_csv(find("test.csv"))                 # column id
test_obs = np.load(find("test_obs.npz"))["obs"]      # shape (10002, 4, 48, 48), uint8

env = PixelPilotEnv()
obs = env.reset(seed=0)                              # (4, 48, 48) uint8
obs, reward, done, info = env.step(2)                # move right
```

`done` is True when a bomb hits the pilot or after 300 steps. In the second case `info["truncated"]` is True: this
is only a time limit, not a real end of the game.

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `pixel_pilot_env.py` | | | the game: `PixelPilotEnv` with `reset(seed)` and `step(action)` |
| `test.csv` | `id` | 10,002 | the ids of the test situations |
| `test_obs.npz` | `obs` (10,002 x 4 x 48 x 48, uint8), `id` | 10,002 | the 4-frame stacks, in the same order as `test.csv` |
| `sample_submission.csv` | `id, label` | 10,002 | the submission format (always stay) |
| `starter.ipynb` | | | loads the data, plays the game, writes a submission |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/mock-pixel-pilot/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv). The competition also provides [`pixel_pilot_env.py`](pixel_pilot_env.py), supplied with the data.

## Submission and evaluation

Submit `submission.csv` with the columns `id,label` and one row for each test id.
`label` is the action: `0` = left, `1` = stay, `2` = right.

```
id,label
pp_0a1b2c3d4e,2
pp_93f0c1d2b7,1
```

The score is **accuracy**: the share of test situations where your action is the best action.

The public leaderboard uses 30% of the test situations. The private leaderboard uses the other 70% and decides the
final ranking. Choose your final submissions before the end.

## Competition rules

- Individual work. Do not share code or answers.
- No LLM assistants, chatbots or copilots. No generative LLMs and no LLM APIs.
- No external data. Everything you need is the game file.
- You may use the game in any way: play it, read its code, change a copy of it.
- Models: anything you train yourself. Pretrained vision encoders up to the size of ResNet-18 are allowed, but not
  needed.
- Work in Kaggle Notebooks. GPU is available and Internet is on.

## Baseline

`sample_submission.csv` always answers **stay**. It scores **0.200** on the public leaderboard and **0.200** on the
private leaderboard.

## Hints

1. One frame does not show which way an object drifts. Two frames do. Your network should see the whole stack.
2. DQN from the camp works here: a small CNN, a replay buffer, a target network and an epsilon schedule. Scale the
   pixels to [0, 1]. Watch the average return of your agent while it trains.
3. Many situations do not matter: nothing is close, and every move is about as good. The test situations are the
   ones where one move clearly matters. Train long enough that your Q-values are good in those situations too.
4. You do not have labels, but you have the game. Play many games and look at what your agent does just before it
   catches a fruit or hits a bomb.
5. The game is small. How many different situations can it be in? Would a table be possible if you knew the
   situation instead of the pixels?
