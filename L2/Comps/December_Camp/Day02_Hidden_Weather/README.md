# Hidden Weather

**December Camp · Day 2 · Saturday, 12 December 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/ioai-hidden-weather) · [Data files](https://www.kaggle.com/competitions/ioai-hidden-weather/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Recover the hidden weather of each day from a shepherd's diary of symbols.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,weather` | 9,127 | Accuracy · higher is better |

## Task

High in the mountains, a shepherd kept a diary for many seasons. Every day she wrote **one symbol**, `A` to `J`,
in her own shorthand: where the flock went, what it did. Nobody knows what the symbols mean.

The village wants to know **what the weather was on every day**. The shepherd wrote the weather in the margin of
only **6 diaries**. For hundreds of other diaries we only have the symbols.

Your job: for every day of the test diaries, say what the weather was.

## What you know

Given:

- The symbols of every day of every diary.
- The weather of every day of 6 diaries: 0 = sunny, 1 = cloudy, 2 = rainy, 3 = snowy.
- Two facts about the mountain:
  - The weather of a day depends only on the weather of the day before (and not on older days).
  - The symbol of a day depends only on the weather of that day.

Hidden:

- How likely each weather is to follow each other weather.
- How likely each symbol is under each weather.
- The weather of every day without a margin note.

## Worked example

```
diary 12   day     1  2  3  4  5  6  7
           symbol  C  C  H  A  A  J  A
           weather 0  0  0  2  2  2  1      <- only in the 6 labelled diaries
```

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `train.csv` | 13,431 | `diary, day, symbol, weather` | 306 diaries. `weather` is filled for the 254 days of the 6 labelled diaries and empty for the rest |
| `test.csv` | 9,127 | `id, diary, day, symbol` | 200 other diaries, the days to answer |
| `sample_submission.csv` | 9,127 | `id, weather` | the submission format |
| `starter.ipynb` | | | the starting notebook |

- A diary covers 30 to 60 days in a row. `day` starts at 1.
- All diaries were written on the same mountain, so the same rules hold in all of them.
- The id says where the day is: `D017_d05` is diary 17, day 5.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/ioai-hidden-weather/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, weather`, one row per test day. `weather` is `0`, `1`, `2` or `3`.

The score is **accuracy**: the share of test days with the right weather. Kaggle displays accuracy as a fraction (0.70 means 70%). Always answering "sunny" gives about 37%.
The public leaderboard uses half of the test diaries, the private leaderboard the other half.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data is needed. Everything is in the three files.
- Individual work.
- A CPU is enough. Good solutions run in seconds.

## Baseline

`starter.ipynb` looks at each day alone. For every symbol it counts the weathers in the 6 labelled diaries and
answers with the most common one. It scores 0.500 on the public leaderboard and 0.494 on the private one. Edit the cell marked **YOUR SOLUTION**.

## Hints

1. Weather does not change much from one day to the next. A rainy day between two rainy days is likely rainy too,
   even if its symbol is unusual.
2. Write the two hidden tables down. Can you estimate them from the 6 labelled diaries? How many numbers do you
   need, and how many labelled days do you have?
3. 254 labelled days are few. The 13,000 days without weather still tell you which symbols come together.
4. "The best sequence of weathers" and "the best weather for each day" are not always the same answer. The score
   counts days.
5. There are no answers to test on, but you know how the data is made. Invent your own two tables, write your own
   diaries, and test your method where you know the truth.
