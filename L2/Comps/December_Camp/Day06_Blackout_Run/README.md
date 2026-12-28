# Blackout Run

**December Camp · Day 6 · Saturday, 26 December 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/iaio-blackout-run) · [Data files](https://www.kaggle.com/competitions/iaio-blackout-run/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Choose the best move in every cell of a slippery grid. Maximize the expected discounted reward.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,action` | 3,000 | Accuracy · higher is better |

## Task

**Pick one move for every row of test.csv.** Choose the direction that gives the highest expected total discounted reward from that cell.

| 0 | 1 | 2 | 3 |
|---|---|---|---|
| Up | Right | Down | Left |

Each row is a possible starting cell. You submit one integer per cell. You never need to submit a path or predict a score.

**Quick start.** Run `starter.ipynb`. It creates submission.csv and draws your moves as arrows. Change the cell marked YOUR SOLUTION to beat the baseline.

## How the game works

A robot is stuck in a building during a blackout. Each board is a 6 by 6 grid. There are two exits and four hazards.

- Reach the main exit G for **+20** or the alternative E for **+12**. Either ends the game.
- Fall into a hazard X for **−12** and the game ends.
- A normal move costs a small amount of energy. Hitting a wall leaves you in place and still costs energy.

The floor is slippery. You choose a direction, but the robot may slide left or right of that direction. The exact chances and rewards are in transitions.csv for every cell and move. Use the reward shown in each row exactly once.

After a nonterminal move you get to choose again from the cell you actually reached. There is no fixed move limit. A reward earned one move later counts gamma times as much. Each board has its own gamma.

## One real example

At cell 1 on board 0 you choose RIGHT. These three rows describe what might happen.

| Chance | Outcome | Reward |
|---|---|---|
| 84% | Exit and finish | +12 |
| 10% | Stay in cell 1 | −0.534 |
| 6% | Slide to cell 7 | −0.534 |

The expected reward for just this move is 0.84 × 12 − 0.16 × 0.534 = **9.99456**. The robot still gets future moves if it lands in cell 1 or 7.

The optimal action for this training cell is RIGHT, so its label is **1**. In another cell, taking a small loss now can be worth it if the next move leads to a better exit.

## Files

- **train.csv** contains 1,200 cells on 40 practice boards. The action column gives the optimal move. Use it to check your code.
- **test.csv** contains 3,000 cells on 100 new boards. Predict action for each row.
- **transitions.csv** gives all possible outcomes for every move on both sets of boards. The probabilities are exact.
- **sample_submission.csv** has the required IDs. Replace the zeros with your chosen moves.
- **starter.ipynb** runs on CPU. Use it with the competition data on Kaggle or run it beside the four CSV files.

### Cell columns

| Column | Meaning |
|---|---|
| id | Unique cell ID across all boards. Use this to look up moves. |
| board | Which grid the cell belongs to |
| row, col | Coordinates from 0 to 5, starting in the top left |
| gamma | Discount factor for that board |
| layout | The 36 cells in row order, six characters per row. A dot is playable, G and E are exits, X is a hazard. |
| action | Correct direction, provided in train.csv only |

### Transition columns

| Column | Meaning |
|---|---|
| id | Current cell |
| action | Direction you choose |
| prob | Probability of this outcome |
| next_id | Cell reached. A value of −1 means the episode ends. |
| reward | Immediate points for this outcome, including any movement cost |

Each pair of id and action has three possible outcomes. Include all three rows even if two lead to the same cell. The probabilities for each pair sum to 1. A terminal outcome gives its listed reward and zero future value.

## Submission and evaluation

Upload **submission.csv** with exactly 3,000 rows in sample order and columns **id,action**. The following example shows the format with illustrative predictions.

```csv
id,action
4000,1
4001,0
4002,3
```

Kaggle measures **accuracy**, the fraction of test cells where your move matches the optimal move. Higher is better. Each cell has one best action. The public leaderboard uses 35 complete boards. The other 65 determine the final ranking.

## Where to start

1. Check the baseline arrows against the correct arrows on board 0. Find a cell where the robot keeps bumping into a wall.
2. Give a move credit for what happens after it. For each outcome, add gamma times the value of the next cell to the immediate reward. Average these totals using the probabilities.
3. Pick the best move at each cell. Try another sweep using the values you just found. How does your accuracy on the practice boards change?

You can solve the whole task with the value iteration from the lecture. No neural network or GPU is required.
