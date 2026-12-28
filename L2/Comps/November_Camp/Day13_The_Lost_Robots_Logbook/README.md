# The Lost Robot's Logbook

**November Camp · Day 13 · Friday, 27 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/mock-lost-robot-logbook) · [Data files](https://www.kaggle.com/competitions/mock-lost-robot-logbook/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Find the best action in hidden worlds from a robot's logbook.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 1,997 | Accuracy · higher is better |

## Task

A delivery robot worked in 120 different places, called **worlds**. In each world it tried to reach a charging
station. Some places have traps. Some floors are slippery. The robot was a poor driver, and now it is gone.
All that is left is its **logbook**: every step it took, and what happened.

You cannot try anything yourself. You only have the logbook. This is **offline reinforcement learning**.

Your job: for many states of every world, say which action a perfect robot would take there.

## Data overview

- Every world is a finite Markov decision process (MDP) with **4 actions**, numbered `0, 1, 2, 3`.
- The states of a world have integer ids. The ids are just names. They say nothing about where a state is.
  An action number does not mean the same thing in two different worlds.
- In each step the robot is in a state, chooses an action, gets a reward and lands in the next state.
  The result can be random: the same action in the same state can lead to different next states and rewards.
- Some states end the walk (`done = 1`): the goal, or a trap. Most other steps cost something (a negative reward).
- The **discount** is `gamma = 0.95`. The best action of a state is the one with the highest expected discounted
  return (the highest optimal Q value) in the **true** world, which you do not see.
- The robot had bad habits. It liked some actions more than others, and it tried some actions in some states
  rarely or never. Its walks started in some states much more often than in others.
- The test states are the states that appear in the `state` column of the logbook where one action is clearly the
  best: its Q value is at least 1 higher than the Q value of the second best action.

Hidden: the true worlds (maps, slip chances, reward rules) and the best actions.

Example (made up):

```
world episode step state action reward next_state done
  7      3     0    412    2     -1      388       0    in state 412 the robot chose action 2 and landed in 388
  7      3     1    388    2     -1      388       0    same action, but it stayed where it was
  7      3     2    388    1    -20      903       1    action 1 led into a trap: the walk ends
```

## How to load the files

On Kaggle the files are in `/kaggle/input/mock-lost-robot-logbook`. If that folder does not exist, search for them:

```python
import glob, os
import pandas as pd

DATA = "/kaggle/input/mock-lost-robot-logbook"
if not os.path.exists(os.path.join(DATA, "train.csv")):
    DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
log = pd.read_csv(os.path.join(DATA, "train.csv"))
test = pd.read_csv(os.path.join(DATA, "test.csv"))
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `world, episode, step, state, action, reward, next_state, done` | 441,029 | the logbook: one row per step of the robot |
| `test.csv` | `id, world, state` | 1,997 | the states you must answer |
| `sample_submission.csv` | `id, label` | 1,997 | a valid submission (the baseline) |
| `starter.ipynb` | | | the starter notebook |

- `world` is 1 to 120. Each world has 24 to 69 states that appear in the logbook.
- `episode` is one walk of the robot. Episodes are numbered from 0 inside each world. `step` counts the steps of the
  walk from 0. A walk ends when `done = 1`, or when it was stopped (after at most 40 steps; then the last row has `done = 0`).
- `state` is where the robot was, `next_state` where it landed. Both are ids of the same world. The same id in two
  different worlds is two different states.
- `reward` is the reward of that step. `done = 1` means the walk ended in `next_state`.
- `id` in `test.csv` is a random name for one (world, state) pair.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/mock-lost-robot-logbook/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

Submit a file `submission.csv` with the columns `id, label` and one row for every id of `test.csv`.
`label` is the best action: `0`, `1`, `2` or `3`.

```
id,label
LB_db2ac4,1
LB_c18c87,0
...
```

The score is **accuracy**: the share of test states where your action is the best action. Guessing gives about 0.25.

The test worlds are split in two parts. The **public leaderboard** uses 37 worlds (about 30% of the test rows).
The **private leaderboard** uses the other 83 worlds (about 70%). Only the private leaderboard decides the ranking.
You choose your final submissions yourself.

## Competition rules

- Individual work. Do not share code or answers with other students.
- No LLM assistants, chatbots or copilots (ChatGPT, Claude, Gemini, Copilot and so on).
- No generative LLMs and no LLM APIs inside your solution.
- No external data. Everything you need is in the logbook.
- No pretrained models are needed, and none are allowed. Any library on Kaggle is fine (numpy, pandas,
  scikit-learn, PyTorch).
- Work in Kaggle Notebooks. A GPU is available and the Internet is on. A CPU is enough: good solutions run in
  seconds.

## Baseline

The baseline copies the robot: for each test state it answers the action the robot used most often in that state
(behaviour cloning; on a tie, the smallest action number). It does not plan at all.
It scores **0.248** on the public leaderboard and **0.274** on the private leaderboard.
This is `sample_submission.csv`.

## Hints

1. Copying the robot is weak because the robot was bad. Plan instead: estimate the world from the counts
   (where does each action lead, what reward does it give) and run value iteration on your estimate.
2. Look at what your model says about an action that was never tried in a state. What value does an empty row get?
   Is that value high or low compared to the other actions? Q-learning that starts at 0 has the same problem.
   Offline, "unknown" should not mean "great".
3. An action tried once or twice can look good by luck. Think about how much to trust a (state, action) pair with
   few samples, and what to assume when you know nothing about it.
4. Look closely at the rewards. What does the reward of a step depend on? If you can pool samples from many rows,
   your estimates become much less noisy.
5. You have no labels, but you can make your own: once you have a model of a world, pretend it is the true world,
   let a robot with the same habits write a new logbook in it, and check how often your method finds the best action.
6. The worlds are not random graphs. A state has only a few neighbours, and an action does similar things in all
   states of the same world.
