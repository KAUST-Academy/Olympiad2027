# Lost on the Ice

**November Camp · Day 3 · Monday, 16 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/lost-on-the-ice) · [Data files](https://www.kaggle.com/competitions/lost-on-the-ice/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

40 frozen lakes, each with a hidden wind. Use a random robot's logbook to find the best step from every cell.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,action` | 920 | Accuracy · higher is better |

## Task

There are 40 frozen lakes. On each lake an explorer must walk from anywhere to the hut without falling into a hole.

Each lake has its own **wind**. With some probability the wind pushes the explorer one cell in the wind's direction
instead of the move it chose. Nobody knows the direction of the wind or how strong it is. It is different on every lake.

All we have is a **logbook**. A clumsy robot walked around every lake at random and wrote down every step.

Your job: for each listed cell of each lake, say **which way to step first**.

## What you know

Given:

- The map of every lake: which cells are frozen (free), which are holes, where the hut (goal) is.
- The actions: `0` = up, `1` = right, `2` = down, `3` = left. Up means row - 1, right means col + 1.
- Moving into the border of the lake leaves the explorer in place.
- Rewards: falling into a hole gives -1, reaching the hut gives +1, every other step gives 0.
  A hole or the hut ends the walk.
- The best step is the one with the highest expected discounted return, with discount `gamma = 0.95`.
- The logbook of the random robot.

Hidden:

- The wind direction of each lake (one of the four directions, the same on every cell of the lake).
- The wind strength of each lake (the probability of a push).

## Worked example

```
map          one walk in the logbook
. . O G      t  row col action reward next_row next_col done
. . . .      0   1   1    1      0       1        2      0     chose right, moved right
. O . .      1   1   2    1      0       1        3      0     chose right, moved right
             2   1   3    3      1       0        3      1     chose left, landed one cell up, at the hut: a push
```

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `lakes.csv` | 1,898 | `lake, row, col, kind` | the maps: one row per cell, `kind` is `free`, `hole` or `goal` |
| `logbook.csv` | 83,416 | `lake, episode, t, row, col, action, reward, next_row, next_col, done` | the robot's random walks |
| `test.csv` | 920 | `id, lake, row, col` | the cells to answer |
| `sample_submission.csv` | 920 | `id, action` | the submission format |
| `starter.ipynb` | | | the starting notebook |

- Lakes are numbered 1 to 40. They have 6 to 8 rows and 6 to 8 columns. Row 0 is the top, col 0 is the left.
- An episode is one walk of the robot. It starts on a random free cell. In every step the robot picks one of the
  four actions at random. The walk ends in a hole or at the hut (`done` = 1), or after 30 steps (`done` stays 0).
- `row, col` is the cell before the step, `next_row, next_col` the cell after it.
- The id says where the cell is: `L07_r3_c5` is lake 7, row 3, col 5.
- The test cells are the free cells where one first step is clearly better than the other three.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/lost-on-the-ice/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, action`, one row per test cell. `action` is `0`, `1`, `2` or `3`.

The score is **accuracy**: the share of cells where your step is the best first step. The leaderboard shows it as a fraction: 0.75 means 75%. Guessing gives 25%.
The public leaderboard uses half of the test cells, the private leaderboard the other half.

The first rows of `sample_submission.csv` (it answers 0 everywhere):

```
id,action
L01_r0_c0,0
L01_r0_c1,0
L01_r0_c2,0
```

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the four files.
- Individual work.
- A CPU is enough. Good solutions run in seconds.

## Baseline

`starter.ipynb` ignores the wind and never reads the logbook. It finds the shortest path from each cell to the hut
around the holes (breadth-first search) and answers with the first move of that path.
It scores 0.754 on the public leaderboard and 0.791 on the private one.
Edit the cell marked **YOUR SOLUTION**.

## Hints

1. The shortest path is a plan, not a policy: what happens when the wind pushes you off it? Where on the lake is a
   push dangerous?
2. Every logged step has a return: what did the robot collect after it?
3. A move that was logged 3 times tells you little. Count before you trust an average.
4. The same wind blows on every cell of a lake.
5. There are no answers to test on. But you know the rules of the lake: build your own lake, choose a wind, let a
   random robot walk on it, and test your method where you know the truth.
