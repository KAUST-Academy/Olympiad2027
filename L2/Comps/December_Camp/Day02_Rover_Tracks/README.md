# Rover Tracks

**December Camp · Day 2 · Saturday, 12 December 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/ioai-rover-tracks) · [Data files](https://www.kaggle.com/competitions/ioai-rover-tracks/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Track rovers from noisy GPS, wheel speed and a gyro.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,value` | 36,000 | Mean absolute error · lower is better |

## Task

60 rovers drove across a flat desert for 300 seconds each. We want to know **where each rover really was at every
second**. Nobody measured that directly. All we have are the rover's own sensors, and every sensor lies a little.

## What you know

Given, for every second `t` of every rover:

- **GPS** `gps_x, gps_y` (metres). Usually a few metres off. Sometimes much further off (the signal bounced off a
  rock). Sometimes empty (no signal for a few seconds).
- **Wheel speed** `wheel_speed` (metres per second). Noisy. Each rover's wheels may be a little bigger or smaller than
  they should be, so its speed can be off by a few percent all the time.
- **Gyro** `gyro` (radians per second, positive = turning left). How fast the rover turns. Noisy, with a small constant
  error that is different on every rover.
- For 60 **training** rovers, also the true position `x, y`.

Hidden:

- The true position of the 60 **test** rovers.
- How strong each kind of sensor error is. You can measure that on the training rovers.

The rovers drive like real vehicles: the speed changes slowly, and they go straight for a while, then turn for a
while. One reading per second. The x axis points east, the y axis north.

## Worked example

```
track  t   gps_x    gps_y    wheel_speed  gyro      x (train only)  y (train only)
T001   0   362.04   1281.69  3.727        -0.0039   357.87          1279.83
T001   1   363.25   1281.17  3.452        -0.0041   360.50          1277.05
T001   2                     3.610        -0.0012   363.12          1274.21     GPS missing at t = 2
```

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `train.csv` | 18,000 | `track, t, gps_x, gps_y, wheel_speed, gyro, x, y` | 60 rovers x 300 seconds, with the truth |
| `test.csv` | 18,000 | `track, t, gps_x, gps_y, wheel_speed, gyro` | 60 other rovers, no truth |
| `sample_submission.csv` | 36,000 | `id, value` | the submission format |
| `starter.ipynb` | | | the starting notebook |

- `t` runs from 0 to 299. The GPS is never missing at `t = 0`.
- About 9% of the GPS readings are empty.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/ioai-rover-tracks/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, value`: one row per test rover, second and coordinate.
The id says which: `T002_t045_x` is the x position of rover T002 at second 45. `value` is in metres.

The score is the **mean absolute error** in metres over all 36,000 rows. **Lower is better.** The public leaderboard uses 30 of the test rovers, the private leaderboard the other 30.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed.
- Individual work.
- A CPU is enough. Good solutions run in under a minute.
- You may use the whole track to estimate any second, including the readings that come after it.

## Baseline

`starter.ipynb` trusts the GPS. Where the GPS is empty, it repeats the last reading.
It scores 4.58 on the public leaderboard and 4.40 on the private one. Edit the cell marked **YOUR SOLUTION**.

## Hints

1. Measure first. On `train.csv`, how far is the GPS from the truth? Is the error the same size every time?
2. A rover cannot jump 30 metres in one second. A reading that says it did is lying.
3. A Bayes filter keeps a belief about where the rover is and updates it with every reading. Which belief does the
   Kalman filter keep, and how does it decide how much to trust a new reading?
4. The filter only uses the past. You are allowed to use the future too.
5. Speed and turning come from other sensors, with their own errors. Can you use them where the GPS is empty?
6. Tune your numbers on the training rovers, where you know the truth.
