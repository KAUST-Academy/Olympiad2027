# Lost in the Fog

**November Camp · Day 6 · Thursday, 19 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/lost-in-the-fog) · [Data files](https://www.kaggle.com/competitions/lost-in-the-fog/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

200 foggy corridors with mirror cells. The best policy is a biased coin: find the best probability of stepping right for each corridor.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,p_right` | 200 | Mean absolute error · lower is better |

## Task

A walker stands in a narrow corridor. The exit is at the right end. The fog is so thick that the walker cannot see
where it is: **every cell looks the same**.

Some cells are **mirror cells**. In a mirror cell the two actions are switched: "left" moves right and "right" moves
left. The walker cannot see which cells are mirrors either.

There are 200 different corridors ("worlds"). In all of them, "always right" gets stuck and "always left" gets stuck.
The only way out is to **flip a coin** in every step. But a fair coin is not the best coin.

Your job: for each world, find the best coin. That is one number, `p_right`: the probability of choosing "right".

## Game rules

- A world is a row of `n_cells` cells, numbered 0 (left end) to `n_cells - 1` (right end). There are 3 to 8 cells.
- The **goal** is the last cell. The walker starts in the cell `start`.
- Actions: `0` = left, `1` = right.
- In a **normal** cell, right moves one cell to the right and left moves one cell to the left.
- In a **mirror** cell the actions are switched.
- **Slip**: after that, with probability `slip` the move is reversed (the floor is wet). `slip` is between 0 and 0.15.
- A move to the left in cell 0 leaves the walker in cell 0. There is a wall.
- Every step gives the reward **-1**. The episode ends at the goal, or after `step_limit` steps.
- The return of an episode is the sum of its rewards, without discount: minus the number of steps.
- The walker sees nothing. Its observation is always 0. So it must do the same thing in every step:
  choose right with probability `p_right` and left with probability `1 - p_right`.
- The best `p_right` is the one with the highest **expected return** from the start.

Nothing is hidden. Every world is fully described in `worlds.csv`, and `fog.py` is the simulator the organisers use.

## A small example by hand

Four cells. Start in cell 0. Cell 1 is a mirror. No slip. Step limit 60.

```
cell     0        1        2        3
       start    mirror   normal    goal
```

- **Always right**: 0 -> 1. In cell 1 "right" moves left: back to 0. Then 1, 0, 1, 0, ... The return is -60.
- **Always left**: the walker bumps into the wall in cell 0 for ever. The return is -60.
- **A fair coin** (`p_right` = 0.5): the walker gets out sooner or later. The expected return is -12.0.
- `p_right` = 0.25 gives -18.3 and `p_right` = 0.75 gives -13.3. So the best coin is somewhere in between,
  and it is not exactly 0.5.

A table of action values would have one row, because there is only one observation. It would say "right is better"
or "left is better". Both answers give -60.

## How to use fog.py

```python
import pandas as pd
from fog import FogWorld
worlds = pd.read_csv("worlds.csv")
world = FogWorld.from_row(worlds.iloc[0], seed=0)
obs = world.reset(); obs, reward, terminated, truncated = world.step(1)       # one step, like Gymnasium
returns, n_right, n_left = world.run_episodes(p_right=0.6, n_episodes=1000)  # 1000 full episodes at once
```

`run_episodes` returns three arrays with one entry per episode: the return, the number of times the walker chose
right, and the number of times it chose left.

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `worlds.csv` | 200 | `id, n_cells, start, mirrors, slip, step_limit` | one row per world |
| `fog.py` | | | the simulator (numpy only) |
| `sample_submission.csv` | 200 | `id, p_right` | the submission format, with `p_right` = 0.5 everywhere |
| `starter.ipynb` | | | the starting notebook |

- `id` is `W001` to `W200`.
- `mirrors` lists the mirror cells, separated by `;`. For example `1;3` means cells 1 and 3 are mirrors.
  Every world has at least one mirror cell.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/lost-in-the-fog/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv). The competition also provides [`fog.py`](fog.py), supplied with the data.

## Submission and evaluation

`submission.csv` with the columns `id, p_right`, one row per world. Every `p_right` must be between 0 and 1.

The score is the **mean absolute error** between your `p_right` and the best `p_right`. **Lower is better.**
An error of 0.05 means: on average your coin is off by 5 percentage points.

The organisers computed the best `p_right` of every world exactly, without playing. In every world the best value is
well defined: the expected return drops clearly when `p_right` moves 0.1 away from it.
The public leaderboard uses half of the worlds, the private leaderboard the other half.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the files.
- Individual work.
- A CPU is enough.

## Baseline

`starter.ipynb` learns `p_right` with REINFORCE, the policy gradient method of the lecture. The policy has one
parameter `theta` per world, and `p_right = sigmoid(theta)`. The setup is naive: 40 updates, 5 episodes per update,
a fixed step size, no baseline subtraction. It runs in a few seconds.
It scores **about 0.10 on the public leaderboard and 0.12 on the private one** (0.099 and 0.118 when run on Kaggle; the exact value depends on the numpy version). The sample submission (0.5 everywhere)
scores 0.220 and 0.219. Edit the cell marked **YOUR SOLUTION**.

## Hints

1. Why can a Q-table not solve this? How many rows would it have?
2. The baseline's updates are very noisy. What did the lecture say about subtracting a baseline from the return?
3. How many episodes do you need before you trust an average return? Play the same `p_right` twice and compare.
4. Should the last update be as large as the first one? And is the very last `theta` the best answer, or could you
   use several of the last ones?
5. A policy here is one number. How else could you search for the best one?
6. You know all the rules of the corridor. Could you compute the expected return of a given `p_right` without
   playing at all?
