# Will It Stand?

**November Camp · Day 3 · Monday, 16 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/will-it-stand) · [Data files](https://www.kaggle.com/competitions/will-it-stand/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

A wobbly robot balances a pole on another planet. From its logbook, predict the value of 2,000 states.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,value` | 2,000 | Mean absolute error · lower is better |

## Task

A robot on another planet balances a pole on a cart. In every step it pushes the cart to the left or to the right.
Its controller is not very good, and sometimes it twitches and pushes at random. Gusts of wind shake the pole.
Nobody on Earth knows the gravity of the planet, the length of the pole or the rule the controller follows.

All we have is a **logbook**: 2,500 recorded attempts of the robot.

Your job: for each of 2,000 situations, predict **how well things will go from there**. In the words of the lecture:
predict the **value** of the state.

## What you know

Given:

- The state is four numbers: `x` (position of the cart), `speed` (of the cart), `angle` (of the pole, in radians,
  0 is upright) and `angular_speed` (of the pole).
- The actions: `0` = push left, `1` = push right. The robot's own controller chooses them. You do not.
- The pole **falls** when the angle leaves the range -0.2095 to 0.2095 (12 degrees) or the cart leaves the track
  (`x` below -2.4 or above 2.4). Then the attempt is over.
- The reward is **+1 for every push after which the pole is still up**, and 0 for the push that makes it fall.
- The value of a state is the **average discounted return** from that state when the robot's controller keeps
  acting, with discount `gamma = 0.97`. The average is over the twitches and the gusts.
- The logbook. Every attempt starts from a random state. **The logger stops after 40 steps**, also when the pole is
  still up.

Hidden:

- The physics of the planet, the strength of the gusts and the rule of the controller.

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `logbook.csv` | 60,072 | `episode, t, x, speed, angle, angular_speed, action, reward, next_x, next_speed, next_angle, next_angular_speed, done` | the recorded attempts, one row per step |
| `test.csv` | 2,000 | `id, x, speed, angle, angular_speed` | the states to value |
| `sample_submission.csv` | 2,000 | `id, value` | the submission format |
| `starter.ipynb` | | | the starting notebook |

- `x, speed, angle, angular_speed` is the state before the push, `next_...` the state after it.
- `done` is 1 when the pole fell in this step. An attempt that reached step 39 with `done` = 0 was stopped by the logger.
- The test states are states the robot visited in other attempts of the same kind.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/will-it-stand/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, value`, one row per test state.

The score is the **mean absolute error** between your values and the true values. **Lower is better.**
The true values were computed by the organisers with 4,000 simulated attempts from each test state, without the
40-step limit. The public leaderboard uses half of the test states, the private leaderboard the other half.

A feeling for the numbers: if the pole never fell, the return would be 1 + 0.97 + 0.97^2 + ... = 33.3.
The true values of the test states lie between 0 and 29.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the files.
- Individual work.
- A CPU is enough.

## Baseline

`starter.ipynb` computes the return of every logged step and predicts their average, 11.6, for every test state.
It scores 7.98 on the public leaderboard. Edit the cell marked **YOUR SOLUTION**.

## Hints

1. Every logged step is a state together with a return. You have seen tables of inputs and targets before.
2. One return is one noisy sample. The value is the average over many attempts from the same place.
3. Does the pole care whether it leans to the left or to the right?
4. The logger stops after 40 steps. If the pole was still up, what is missing from the return of step 35?
   Compare the largest return in the logbook with 33.3.
5. `G_t = r_t + gamma * G_(t+1)` has a sister equation for values.
