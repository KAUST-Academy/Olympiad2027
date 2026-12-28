# Last Light

**December Camp · Day 5 · Friday, 25 December 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/iaio-last-light) · [Data files](https://www.kaggle.com/competitions/iaio-last-light/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

For each row, predict how many points you gain or lose by waiting instead of stopping now.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,value` | 8,000 | Mean absolute error · lower is better |

## What do I submit?

For every row in `test.csv`, predict **one number**. How many points do you expect to gain or lose if you wait instead of stopping now?

**value = expected score if you wait first − expected score if you stop now**

If stopping is worth 6 points and waiting is worth 8, submit **2**. If stopping is worth 6 and waiting is worth 5, submit **−1**. If they tie, submit **0**. Keep the sign and the size of the difference.

Here are the first two rows of `train.csv`, rounded to six decimals.

| id | Stop now | Wait first | value |
|---|---:|---:|---:|
| 698278 | 19.221447 | 15.907013 | −3.314434 |
| 542281 | 2.984258 | 3.871322 | 0.887063 |

## How does a row work?

Each row is a separate game. There are two possible states, **clear** and **dusty**. You cannot see the state directly. You get ten imperfect readings in `history`. The last reading is for the current turn.

You have two choices.

- **Stop.** Take `clear_pay` points if the state is clear or `dust_pay` if it is dusty. The game ends.
- **Wait.** Pay `cost` now. The state may change. You get a new reading and one fewer turn. Multiply the score from that next turn onward by `gamma`.

The column `slots` counts turns left, including this one. With one turn left, you must stop.

**Wait first** means you have to wait on this turn. After that, choose whichever action gives the higher expected score given the readings you have seen. You can wait again if you have time.

## Try a row with two turns left

Suppose the readings tell you there is a 75% chance of dust now. If you wait, there will be a 50% chance of dust next turn. Stopping pays 10 in clear conditions or 2 in dust. Waiting costs 1 and `gamma` is 0.9.

1. **Stop now.** You expect 0.25 × 10 + 0.75 × 2 = **4 points**.
2. **Wait first.** Next turn you must stop. You expect 0.50 × 10 + 0.50 × 2 = 6 points then. After the discount and cost, that is 0.9 × 6 − 1 = **4.4 points** now.
3. **Submit 4.4 − 4 = 0.4.**

## Files

| File | What to do with it |
|---|---|
| `train.csv` | Use 10,000 rows with known answers to train or check your method. |
| `test.csv` | Predict `value` for these 8,000 rows. |
| `sample_submission.csv` | Keep the IDs and replace the zeros with your predictions. |
| `starter.ipynb` | Run the starter notebook to create `submission.csv`. |

Each row is independent. The numbers in that row apply for the whole game.

## How to read the columns

| Column | Meaning |
|---|---|
| `id` | Row identifier. Copy it into your submission. |
| `prior` | Probability of dust just before the first reading. |
| `history` | Ten readings from oldest to newest. H suggests dust, L suggests clear, and ? means missing. |
| `hit` | Probability of seeing H if the state is dusty. |
| `false_alarm` | Probability of seeing H if the state is clear. |
| `clear_to_dust` | Probability of going from clear to dusty in one turn. |
| `dust_to_clear` | Probability of going from dusty to clear in one turn. |
| `clear_pay`, `dust_pay` | Points for stopping in each state. |
| `cost` | Points you pay immediately each time you wait. |
| `gamma` | Factor applied to future points for each turn you wait. |
| `slots` | Number of turns left, including now. Ranges from 2 to 9. |
| `value` | Expected score for waiting first minus expected score for stopping now. Only in training data. |

## How to use the ten readings

1. Start with `prior`. Use the first character immediately. Do not advance time before it.
2. Between each pair of characters, advance the state probabilities by one turn. Then use the next reading to update them.
3. A `?` gives no new evidence. Time still passes. Stop updating after the last character. You are now at the current turn.

You pay nothing for these ten readings. They do not reduce `slots`. Future readings are always H or L. Given the true states, sensor errors are independent across turns.

## A probability example

Suppose you estimate a 75% chance of dust now, `clear_to_dust = 0.2` and `dust_to_clear = 0.4`.

- There is a 25% chance it is clear now. That contributes 0.25 × 0.2 = 0.05 to the chance of dust next turn.
- There is a 75% chance it is dusty now. Dust persists with probability 1 − 0.4 = 0.6. That contributes 0.75 × 0.6 = 0.45.

Together these give **0.50** before the next reading. This is the 50% used in the two-turn example on the Overview page.

If you later observe H, update your estimate using `hit` and `false_alarm`. For L, use their complements. The reading is evidence about the state. It can be wrong.

## Submission and evaluation

Predict **value = expected score for waiting first − expected score for stopping now**. Enter a signed number of points for each row. After the first wait, assume the best possible decisions using the readings available at each turn.

We use **mean absolute error (MAE)**. Lower is better. If the correct value is −3 and you predict −1, your error is 2 points even though both numbers favor stopping.

The public leaderboard uses 2,800 rows. The final ranking uses the other 5,200. We calculate the answers from the supplied probabilities and round to nine decimal places.

## Submission format

Copy `sample_submission.csv`. Keep its 8,000 IDs in order and replace the zeros with your predictions. Use the two columns `id,value` and save as `submission.csv`. Keep at least six decimal places.

Example format with made-up predictions for the first two test IDs

```csv
id,value
762227,0.400000
838283,-2.183510
```

## Where should I start?

Run [`starter.ipynb`](starter.ipynb) to create a valid submission. Then edit the cell marked **YOUR SOLUTION**. Check your predictions against `train.csv` before submitting.

Start with rows where `slots = 2`. Use the Data tab to work out the chance of dust from the readings. For longer games, consider what you would do after each possible next reading, H or L. You can make a different choice for each reading.

You may use a regression model or calculate the scores directly. Kaggle scores the average absolute error in your predicted numbers. Lower is better.
