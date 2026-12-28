# How Patient Is This Robot?

**November Camp · Day 4 · Tuesday, 17 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/how-patient-is-this-robot) · [Data files](https://www.kaggle.com/competitions/how-patient-is-this-robot/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Each robot plans perfectly for its own discount factor. From a short recording of its moves, tell which gamma it has.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,gamma_class` | 1,200 | Accuracy · higher is better |

## Task

There are 1,500 small treasure worlds. In each world one robot was recorded for a short time.

Every robot is a good planner. But the robots do not agree on how much the future is worth.
Each robot has **its own discount factor gamma**, one of four:

| class | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| gamma | 0.50 | 0.80 | 0.95 | 0.99 |

A robot with gamma 0.50 is impatient: a small treasure next door beats a big one far away.
A robot with gamma 0.99 is patient: it walks a long way for the big treasure and keeps away from traps.

Your job: for each test item, look at the world and at what the robot did, and say **which class the robot is**.

## The rules (everything is given, only gamma is hidden)

The world:

- A grid with 6 to 9 rows and 6 to 9 columns. Row 0 is the top, col 0 is the left.
- Cells are `free`, `wall`, `treasure` or `trap`. Every world has 4 treasures and 1 to 3 traps.
- Actions: `0` = up, `1` = right, `2` = down, `3` = left. Up means row - 1, right means col + 1.
- A move into the border or into a wall leaves the robot in place.
- The floor is slippery. With probability 0.9 the robot moves the way it chose. With probability 0.1 it moves in a
  random direction instead (each of the four directions with the same chance, the chosen one included).
- Rewards: landing on a treasure gives its reward (positive). Landing on a trap gives its reward (negative).
  Both end the episode. Every other step gives 0. There is no step cost.

The robot:

- It knows the world. Its Q-values are the optimal ones for its gamma:
  `Q(s, a) = sum over s2 of P(s2 | s, a) * (reward(s2) + gamma * V(s2))`, `V(s) = max over a of Q(s, a)`,
  and `V = 0` on treasures and traps.
- Its best actions in a cell are all actions with a Q-value within 0.003 of the best Q-value of that cell.
  Often this is one action. Sometimes it is two or more: then the robot does not care which.
- With probability 0.9 it picks one of its best actions (each with the same chance).
  With probability 0.1 it makes a mistake: it picks a random action (each of the four with the same chance).

The recording:

- An episode starts on a random free cell. It ends on a treasure or a trap (`done` = 1).
- A recording has a length limit between 12 and 25 steps, drawn at random. It stops when the limit is reached
  (the last episode is cut, `done` stays 0) or when the third episode ends.
- A recording with fewer than 12 steps was thrown away and made again. So every recording has 12 to 25 steps
  and 1 to 3 episodes.

## Example (item 2 of the data, a robot with gamma 0.80, the last two of its three episodes)

```
 -3.6     .     .     .     .     .     .        '.' free   '#' wall
    .     .   1.1     .     .     .     .        a number is the reward of a treasure or a trap
    .     .     .     .     .     .     .
    .     .     .     .     #     .     .
  1.9     .     #     .     #     .     #
    .     .     .     .     .     .   3.6
    .     .     .     .   3.5     .  -7.3

episode t row col action reward next_row next_col done
   1    0   1   4    3     0.0      1        3     0     chose left, moved left
   1    1   1   3    3     1.1      1        2     1     chose left, landed on the treasure 1.1: episode over
   2    0   3   6    3     0.0      3        5     0     a new episode on a new random cell
   2    1   3   5    2     0.0      4        5     0
   2    2   4   5    2     0.0      5        5     0
   2    3   5   5    1     3.6      5        6     1     took the treasure 3.6
```

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `worlds.csv` | 90,496 | `item, row, col, kind, reward` | the maps of all 1,500 items: one row per cell. `reward` is 0 for free cells and walls |
| `recordings.csv` | 23,255 | `item, episode, t, row, col, action, reward, next_row, next_col, done` | what the robots did, all 1,500 items |
| `train_labels.csv` | 300 | `item, gamma_class, gamma` | the answer for 300 items (75 per class) |
| `test.csv` | 1,200 | `id` | the items to answer. `id` is the item number |
| `sample_submission.csv` | 1,200 | `id, gamma_class` | the submission format (all 0) |
| `starter.ipynb` | | | the starting notebook |

- Items are numbered 1 to 1,500. Train and test items are mixed. Every item has its own world.
- `row, col` is the cell before the step, `next_row, next_col` the cell after it. `action` is what the robot chose,
  not where it went.
- Episodes are numbered 0, 1, 2 inside an item. `t` counts the steps of an episode from 0.
- The four classes are equally common in the test items (300 each).

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/how-patient-is-this-robot/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, gamma_class`, one row per test item. `gamma_class` is `0`, `1`, `2` or `3`
(the class, not the gamma).

The score is **accuracy**: the share of robots with the right class. The leaderboard shows it as a fraction: 0.47 means 47%. Guessing gives 25%.
The public leaderboard uses half of the test items, the private leaderboard the other half.

Nobody can reach 100%. Some recordings are too short to tell two neighbouring gammas apart.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the five files.
- Individual work.
- A CPU is enough. Good solutions run in under a minute.

## Baseline

`starter.ipynb` does no planning. It looks at one number: how big was the treasure the robot took, compared with
the other treasures of the world? It learns the average of this number for each class on the train items and
answers with the closest class.
It scores 0.477 on the public half and 0.472 on the private half.
Edit the cell marked **YOUR SOLUTION**.

## Hints

1. The return is `r0 + gamma * r1 + gamma^2 * r2 + ...`. What is a treasure of 10 worth when it is
   8 steps away, for gamma 0.5? For gamma 0.99?
2. You know the full model of the world. So you can compute what the best robot for gamma 0.5 would do in every
   cell. And the best robot for 0.8, 0.95 and 0.99.
3. The floor is slippery. A plan (a path) is not enough, you need a policy: the best action in every cell.
   This is what value iteration gives you.
4. Value iteration: repeat the Bellman update many times (a few hundred sweeps), not until the numbers "look
   stable". With gamma 0.5 the values far from a treasure are tiny, but they still decide the best action.
5. Then compare: which of the four robots would have done what was recorded?
6. The robot makes mistakes, and sometimes two actions are equally good for it. How likely is each recorded
   action for each of the four robots? Multiply (or add logs).
7. Use the 300 train items to test your method before you submit.
