# The Machine With Four Buttons

**November Camp · Day 5 · Wednesday, 18 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/the-machine-with-four-buttons) · [Data files](https://www.kaggle.com/competitions/the-machine-with-four-buttons/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Strange machines, numbered lamps, four buttons and no wiring plan. From a tester's logbook, find the best button for every lamp.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,button` | 1,034 | Accuracy · higher is better |

## Task

In the basement there are 30 strange machines. Each machine has about 40 numbered lamps and 4 buttons.
One lamp is lit. You press a button and another lamp lights up. Sometimes coins fall out.

One lamp of each machine is the **jackpot**: it pays 20 coins and the session ends.
Two lamps are **short circuits**: you lose 20 coins and the session ends.

Nobody has the wiring plan. The lamp numbers are random and mean nothing.
The same button on the same lamp does not always lead to the same lamp.

All we have is a **logbook**. A tired tester pressed buttons almost at random and wrote down every press.

Your job: for each listed lamp of each machine, say **which button is the best one to press**.

## What you know

Given:

- The buttons: `0`, `1`, `2`, `3`. They exist on every lamp.
- The logbook of the tester: lamp, button, reward, next lamp, and whether the session ended.
- The best button is the one with the highest expected discounted return, with discount `gamma = 0.9`,
  if you press the best buttons afterwards too.
- A session that ended (`done` = 1) pays nothing more.

Hidden:

- Where each button leads, and with which probability. A (lamp, button) pair has 1 to 3 possible next lamps.
- Which presses pay coins.
- Which lamps are the jackpot and the short circuits. You only see them in the logbook, as `next_lamp` with `done` = 1.
- There is no map and no pattern in the numbers. Machine 7 tells you nothing about machine 8.

## Worked example

```
machine session t lamp button reward next_lamp done
      7      12 0   23      2      0        5    0    nothing happened, lamp 5 is lit now
      7      12 1    5      0      1       31    0    this press paid 1 coin
      7      12 2   31      0      0       23    0    back at lamp 23
      7      12 3   23      2      0       14    0    same lamp and button as at t=0, but another next lamp
      7      12 4   14      3     20        9    1    lamp 9 is the jackpot: +20, the session ends
```

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `logbook.csv` | 95,599 | `machine, session, t, lamp, button, reward, next_lamp, done` | every press of the tester |
| `test.csv` | 1,034 | `id, machine, lamp` | the lamps to answer |
| `sample_submission.csv` | 1,034 | `id, button` | the submission format (all 0) |
| `starter.ipynb` | | | the starting notebook |

- Machines are numbered 1 to 30. A machine has 38 to 46 lamps, numbered from 0.
- A session is one sitting of the tester. It starts on a random lamp. It ends on the jackpot or on a short circuit
  (`done` = 1), or after 20 presses (`done` stays 0: the tester just walked away).
- The tester has a favourite button on each machine. He presses it more often than the other three.
  So some (lamp, button) pairs were logged very often, some a few times, and some never.
- `lamp` is the lamp before the press, `next_lamp` the lamp after it. `reward` is what this one press paid.
- The id says where the lamp is: `M07_L23` is machine 7, lamp 23.
- The test lamps are the lamps where one button is clearly better than the other three.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/the-machine-with-four-buttons/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, button`, one row per test lamp. `button` is `0`, `1`, `2` or `3`.

The score is **accuracy**: the share of lamps where your button is the best button. The leaderboard shows it as a fraction (0.46 means 46%). Guessing gives 25%.
The public leaderboard uses half of the test lamps, the private leaderboard the other half.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the three csv files.
- Individual work.
- A CPU is enough. Good solutions run in seconds.

## Baseline

`starter.ipynb` looks only one press ahead. For every (lamp, button) pair it takes the average reward of the
logged presses. In every lamp it answers with the button that paid the most on average.
It scores 0.460 on the public leaderboard and 0.453 on the private one.
Edit the cell marked **YOUR SOLUTION**.

## Hints

1. The best button now is not always the button that pays now. On most presses nothing is paid at all. What does
   the baseline answer then?
2. One logged press tells you: I was here, I pressed this, I got this, I landed there. Which update from the Q-learning
   lecture needs exactly these four things?
3. The jackpot is several presses away from most lamps. If you go through the logbook once, how far back from the
   jackpot can the good news travel? What happens if you go through it again?
4. The tester pressed almost at random. Does that stop you from learning what the best player would do?
5. What should Q be for a (lamp, button) pair that was never logged? What if all the other buttons of that lamp
   look bad?
6. A pair that was logged 3 times and a pair that was logged 300 times: do you trust them the same? What does the
   learning rate do about it?
7. There are no answers to test on. But you can build your own small machine, press buttons at random, and test
   your method where you know the truth.
