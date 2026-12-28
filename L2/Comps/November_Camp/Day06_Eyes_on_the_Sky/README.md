# Eyes on the Sky

**November Camp · Day 6 · Thursday, 19 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/eyes-on-the-sky) · [Data files](https://www.kaggle.com/competitions/eyes-on-the-sky/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

A tiny arcade game seen through pixels. Train a convolutional Q-network on logged play and choose the best move for every screen.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,action` | 1,500 | Accuracy · higher is better |

## Task

A basket stands at the bottom of a small screen. Things fall from the sky.
**Stars** are good: catch them. **Rocks** are bad: keep the basket away from them.

You never play this game. You get a **logbook**: a player pressed the buttons at random for 80,000 moves and
recorded the screen, the button and the reward of every move.

Your job: for each test observation, say **which button is the best one now**: left, stay or right.

The state is a picture. Nobody tells you where the basket is,
where the falling thing is, or what it is. You only get pixels.

## Game rules

The screen is 20 x 20 pixels, gray values 0 to 255. Row 0 is the top, row 19 is the bottom.

```
 star (good)    rock (bad)      basket (bottom row)
   . # .          # . #
   # # #          . # .          # # # # #
   . # .          # . #
```

- **Basket.** 5 pixels wide, always on row 19. Actions: `0` = one column left, `1` = stay, `2` = one column right.
  At a side wall the basket does not move further.
- **Falling object.** There is always exactly one. It is a 3 x 3 shape with 5 lit pixels:
  a star is a plus, a rock is an x.
- **How it moves.** Every step it falls one row. It also drifts sideways: -1, 0 or +1 column per step.
  The drift of an object never changes, except at a side wall: there it bounces and drifts the other way.
- **Landing.** When the centre of the object is on row 17, the next step is its last one. It makes its last
  sideways step. If its centre is then above one of the 5 basket pixels (after the basket has moved), it is caught.
  Caught or not, it disappears.
- **New object.** The next screen shows a new object with its centre on row 1: random column, star or rock with
  equal chance, random drift.
- **Rewards.** Catching a star: +1. Catching a rock: -1. Missing: 0.
  Pressing left or right costs 0.1 (so the reward of such a move is 0.1 lower). Staying is free.
- **No end.** The game goes on forever. The best action is the one with the highest expected discounted
  return, with discount `gamma = 0.9`.
- **Noise.** Every frame has 8 dim noise pixels (20 to 90) at random places. About one frame in five also has one
  bright noise pixel (180 to 255). The brightness of the object (150 to 230) and of the basket (110 to 170)
  changes from frame to frame.

An **observation** is the last two frames, the older one first: shape `(2, 20, 20)`.

## What you know

Given: the rules above, the logbook, and the test observations.

Hidden: the numbers behind the pixels (the column of the basket, the position, the drift and the kind of the
object), and of course the best actions.

## Files

| file | content | what it is |
|---|---|---|
| `logbook.npz` | `frames` (40, 2002, 20, 20) uint8, `action` (40, 2000) uint8, `reward` (40, 2000) float32 | 40 episodes of the random player, 2,000 logged moves each |
| `test.npz` | `id` (1500,) text, `obs` (1500, 2, 20, 20) uint8 | the observations to answer |
| `sample_submission.csv` | 1,500 rows: `id, action` | the submission format (all `1` = stay) |
| `starter.ipynb` | | the starting notebook |

The frames are stored once. Move `t` of episode `e`:

- the player saw `frames[e, t]` and `frames[e, t + 1]`,
- pressed `action[e, t]` and got `reward[e, t]`,
- and then saw `frames[e, t + 1]` and `frames[e, t + 2]`.

```python
import numpy as np
log = np.load("logbook.npz")
frames, action, reward = log["frames"], log["action"], log["reward"]
e, t = 3, 100                                                # episode 3, move 100
obs, next_obs = frames[e, t:t + 2], frames[e, t + 1:t + 3]   # each has shape (2, 20, 20)
test = np.load("test.npz"); ids, test_obs = test["id"], test["obs"]
```

- The random player repeats its last button half of the time. Otherwise it picks one of the three at random.
- An episode is just one long recording. Nothing special happens at its end, so there is no `done` flag.
- The rewards in the logbook are -1.1, -1, -0.1, 0, 0.9 and 1. Most moves give 0 or -0.1: an object lands only
  every 17 steps.
- In every test observation both frames show the same object (it is on its second row or lower), and one action
  is clearly better than the other two. Left, stay and right are the answer equally often.
- The id is only a name: `F00417` is test observation number 417.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/eyes-on-the-sky/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, action`, one row per test observation. `action` is `0` (left), `1` (stay)
or `2` (right).

The score is **accuracy**: the share of observations where your action is the best one. The Kaggle leaderboard
shows it as a fraction (0.75 means 75%). Guessing gives 33%.
The public leaderboard uses half of the test observations, the private leaderboard the other half.

## Competition rules

- numpy, pandas, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is included in this folder.
- Individual work.
- A GPU is available on Kaggle, but a CPU is enough.

## Baseline

`starter.ipynb` is the DQN of the lecture in its weakest form. A small CNN reads the two frames and gives
three numbers, one Q-value per action. The logbook is the replay memory: the notebook takes random batches of
logged moves and moves `Q(observation, action)` toward `reward + 0.9 * max Q(next observation)`.
It does only 3,000 steps and it has **no target network**. It runs in about one minute on a CPU.
It scores about 0.6: 0.623 on the public leaderboard and 0.615 on the private one when run on Kaggle. The exact value changes a little from run to run.
Edit the cell marked **YOUR SOLUTION**. The knobs are its first lines.

## Hints

1. Why two frames? What can you not know from one frame?
2. What should the network output? How many numbers? What is the answer for a test observation?
3. The baseline trains for very few steps. What happens with more? Look at the loss, but do not trust it alone.
4. The baseline has no target network. What does a target network change? How often should it be copied?
5. A star and a rock at the same place need opposite moves. Can your network tell them apart?
   Does anything in your network blur small shapes?
6. Pressing a button costs 0.1. When is "stay" the best action? When is it too late to stay?
7. Rewards are rare in the logbook. How many moves have a reward of +1 or -1 in them? What does the network learn
   from all the others?
8. There are no answers to test on. But you know the rules: you can write the game yourself, play it, and test
   your method where you know the truth.
9. The game looks the same in a mirror. Can a logged move tell you something about its mirror image?
10. You could also find the basket and the object with classic computer vision, turn each observation into a few
   numbers, and use a table. Would that be easier? What could go wrong?
