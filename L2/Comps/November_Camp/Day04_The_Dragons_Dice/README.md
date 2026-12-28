# The Dragon's Dice

**November Camp · Day 4 · Tuesday, 17 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/the-dragons-dice) · [Data files](https://www.kaggle.com/competitions/the-dragons-dice/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

A push-your-luck dice game with known rules. For each game state, find the action with the best chance to win.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,action` | 1,500 | Accuracy · higher is better |

## Task

A thief steals gold from a dragon's cave and carries it to a chest outside. The thief has 8 turns.
The thief wins if the chest holds **exactly 60 gold** at the end.

This is a game of dice, and you know every rule. Nothing is hidden. There is no data to learn from.

Your job: for each listed game state, say **which action gives the highest chance to win**.

## Game rules

1. The game has 8 turns. The chest starts empty. The chest can hold 60 gold and not more.
2. Every turn starts with an empty bag and alertness 0.
3. Inside a turn the thief chooses an action, again and again, until the turn ends:
   - `0` = **leave**: all gold in the bag goes into the chest. The turn ends.
   - `1` = roll the **small die**.
   - `2` = roll the **big die**.
4. Both dice have six faces. Every face has probability 1/6.

   | die | face 1 | face 2 | face 3 | face 4 | face 5 | face 6 |
   |---|---|---|---|---|---|---|
   | small | +1 | +2 | +3 | +4 | noise | noise |
   | big | +5 | +7 | +9 | +12 | noise | dragon |

5. A **number** adds that much gold to the bag. But if chest + bag would then be more than 60, the bag is too
   heavy and tears: the bag is lost and the turn ends.
6. **Noise** adds 1 to the alertness of the dragon. No gold is added. When the alertness reaches 3, the dragon
   wakes up: the bag is lost and the turn ends.
7. The **dragon** face: the dragon wakes up at once. The bag is lost and the turn ends.
8. "The bag is lost" means only the gold in the bag. Gold in the chest is never lost.
9. The thief may roll as often as it wants in a turn, and may mix the two dice. Leaving with an empty bag is
   allowed (it wastes the turn).
10. After the last turn the thief wins if the chest holds exactly 60 gold. Otherwise the thief loses.

A state is what the thief sees before it chooses: `turns_left, banked, bag, alert`.

- `turns_left`: the turns that are left, counting the turn that is being played. 8 = the first turn, 1 = the last.
- `banked`: gold in the chest. `bag`: gold in the bag. `alert`: the alertness, 0, 1 or 2.

## Example of one turn

3 turns are left and the chest holds 41.

| state before the action | action | face | what happens |
|---|---|---|---|
| `turns_left 3, banked 41, bag 0, alert 0` | 2 (big die) | +9 | bag = 9 |
| `turns_left 3, banked 41, bag 9, alert 0` | 2 (big die) | noise | alert = 1 |
| `turns_left 3, banked 41, bag 9, alert 1` | 1 (small die) | +4 | bag = 13 |
| `turns_left 3, banked 41, bag 13, alert 1` | 1 (small die) | noise | alert = 2 |
| `turns_left 3, banked 41, bag 13, alert 2` | 0 (leave) | | chest = 54, the turn ends |
| `turns_left 2, banked 54, bag 0, alert 0` | ... | | the next turn |

What else could have happened in this turn:

- In the third row, chest + bag is 50. A +12 of the big die would give 62. That is more than 60: the bag (9 gold)
  would be lost and the next turn would start with `turns_left 2, banked 41`.
- In the fifth row, one more noise would bring the alertness to 3: the bag (13 gold) would be lost.
- In the last row the thief needs 6 more. The big die can only help with +5. A +7, +9 or +12 tears the bag.

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `test.csv` | 1,500 | `id, turns_left, banked, bag, alert` | the states to answer |
| `sample_submission.csv` | 1,500 | `id, action` | the submission format (all 0) |
| `examples.csv` | 30 | `id, turns_left, banked, bag, alert, action, p_leave, p_small, p_big` | states with the answer |
| `starter.ipynb` | | | the starting notebook |

- The id says what the state is: `T5_B32_G14_A1` is 5 turns left, 32 banked, 14 in the bag, alertness 1.
- All test states can happen in a real game. In all of them chest + bag is below 60.
- In all test states one action is clearly the best: its chance to win is at least 0.01 higher than the
  second best action. You do not have to break ties.
- `examples.csv` is for checking your code. `action` is the best action. `p_leave`, `p_small` and `p_big` are
  the chances to win after action 0, 1 and 2 if the thief plays perfectly from then on (rounded to 4 digits).
  None of these states is in the test set.
- One more number to check: with perfect play from the first state (`turns_left 8, banked 0, bag 0, alert 0`)
  the thief wins with probability 0.8228.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/the-dragons-dice/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, action`, one row per test state. `action` is `0`, `1` or `2`.

The score is **accuracy**: the share of states where your action is the best action. The leaderboard shows it as a fraction: 0.52 means 52%.
The public leaderboard uses half of the test states, the private leaderboard the other half.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the rules above.
- Individual work.
- A CPU is enough. A good solution runs in a few seconds.

## Baseline

`starter.ipynb` uses a hand rule: leave when the bag has 15 or more gold. Otherwise roll the big die if even a
+12 cannot tear the bag. Otherwise roll the small die.
It scores 0.540 on the public leaderboard and 0.505 on the private one.
It is right on 16 of the 30 examples. Edit the cell marked **YOUR SOLUTION**.

## Hints

1. The baseline never looks at `turns_left`. Should the thief play the same way in the first and in the last turn?
2. In the last turn there is nothing to save for later. What is the chance to win after each action there?
   You can compute it by hand for a state like `turns_left 1, banked 58, bag 0, alert 2`.
3. If you know the chance to win at the start of every state with `turns_left = 1`, what do you need to compute
   the chances for `turns_left = 2`?
4. Inside one turn the bag never gets smaller and the alertness never gets smaller. In which order can you fill
   a table of values?
5. The goal is the chance to reach exactly 60. It is not the most gold on average. Are these two the same?
6. Check your numbers on `examples.csv` before you submit.
