# Rover Without a Map

**November Camp · Day 5 · Wednesday, 18 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/rover-without-a-map) · [Data files](https://www.kaggle.com/competitions/rover-without-a-map/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

A rover on a plain with hidden craters and one base. From the logbook of its random drives, find the best move for every position.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,action` | 1,200 | Accuracy · higher is better |

## Task

A rover has to drive to its base on 4 landing sites. Each site is a square area.
Somewhere on each site there are **craters** and one **base**. Nobody gave us a map.

All we have is a **logbook**. A test rover drove around every site at random and wrote down every move:
where it was, which way it moved, where it ended up, and what happened.

Your job: for each listed position on each site, say **which way to move first**.

The position is two real numbers, `x` and `y`.
There is no list of states any more. You have to decide what a "state" is.

## What you know

Given:

- Each site is the square `0 <= x <= 10`, `0 <= y <= 10`.
- The actions: `0` = up (y + 1), `1` = right (x + 1), `2` = down (y - 1), `3` = left (x - 1).
- A move is about 1 long, but never exactly: the rover slips a little in a random direction on every move.
- The border of the area stops the rover.
- Rewards: landing in a crater gives -1, landing in the base gives +1, every other move gives 0.
  A crater or the base ends the drive. Only the point where a move ends counts, not the path of the move.
- The best move is the one with the highest expected discounted return, with discount `gamma = 0.95`.
- The logbook of the random test rover.

Hidden:

- Where the craters are, how many there are, and how big they are. They are circles.
- Where the base is. It is a circle too.
- How large the slip is.
- Each site may have a steady wind that pushes every move a little in one direction.

The craters and the base show only through the rewards in the logbook.

## Worked example

```
site episode  t      x      y  action  reward  next_x  next_y  done
   1      17  0  4.210  7.530       1       0   5.340   7.410     0     chose right, moved about 1 to the right
   1      17  1  5.340  7.410       1       0   6.180   7.600     0     chose right again
   1      17  2  6.180  7.600       0      -1   6.050   8.720     1     chose up, landed in a crater: the drive ends
```

Somewhere near (6.05, 8.72) there is a crater on site 1. The logbook never says more than that.

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `logbook.csv` | 48,020 | `site, episode, t, x, y, action, reward, next_x, next_y, done` | the random drives of the test rover |
| `test.csv` | 1,200 | `id, site, x, y` | the positions to answer |
| `sample_submission.csv` | 1,200 | `id, action` | the submission format |
| `starter.ipynb` | | | the starting notebook |

- Sites are numbered 1 to 4. Each site has about 12,000 logged moves and 300 test positions.
- An episode is one drive of the test rover. It starts at a random free position. In every move the rover picks one
  of the four actions at random. The drive ends in a crater or at the base (`done` = 1), or after 40 moves
  (`done` stays 0).
- `x, y` is the position before the move, `next_x, next_y` the position after it.
- The id says where the position belongs: `S2_P0117` is position number 117 of site 2.
- The test positions are free positions where one first move is clearly better than the other three.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/rover-without-a-map/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, action`, one row per test position. `action` is `0`, `1`, `2` or `3`.

The score is **accuracy**: the share of positions where your move is the best first move. The leaderboard shows it as a fraction (0.75 means 75%). Guessing gives 25%.
The public leaderboard uses half of the test positions, the private leaderboard the other half.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the three data files.
- Individual work.
- A CPU is enough. Good solutions run in less than a minute.

## Baseline

`starter.ipynb` is the Q-learning of the lecture. It cuts each site into 5 x 5 square cells and uses the cell
as the state. Then it goes over the logged moves 30 times and applies the Q-learning update to each move.
It never drives the rover itself. The answer for a test position is the best action in the Q-table of its cell.
It scores 0.700 on the public leaderboard and 0.665 on the private one.
Edit the cell marked **YOUR SOLUTION**. The number of cells is the first line of that cell.

## Hints

1. A Q-table needs a finite list of states. How do you turn `(x, y)` into one? Is a square grid the only way?
2. What happens with very large cells? What happens with very small cells? Count the logged moves per cell and
   action before you trust a Q-value.
3. Where are the craters? Which rows of the logbook tell you? Where is the base?
4. Some cells were never visited, or one of their actions was never tried. What does your table say there?
   What should it say?
5. Two positions 0.1 apart have almost the same Q-values. Does your method know that?
6. Could something other than a table give a Q-value for any `(x, y)`? What would you train it on?
7. Q-learning reads each logged move many times in the baseline. Is there a way to use all moves of a cell at once?
8. There are no answers to test on. But you know the rules: build your own site, put craters and a base on it, let
   a random rover drive, and test your method where you know the truth.
