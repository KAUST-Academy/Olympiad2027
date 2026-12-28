# Book Club

**December Camp · Day 2 · Saturday, 12 December 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/ioai-book-club) · [Data files](https://www.kaggle.com/competitions/ioai-book-club/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Predict how readers will rate books, including brand-new books with almost no ratings.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,rating` | 13,220 | Mean absolute error · lower is better |

## Task

A book club has 800 readers and 500 books. Every reader gives a book 1 to 5 stars after reading it.

The club wants to recommend books. To do that it must guess **how many stars a reader would give a book** they have
not rated yet. You get the ratings the club already knows and a short description of every book.

Some books are **new**: they arrived recently, so almost nobody has rated them yet. The club still wants to know who
will like them.

Your job: for each (reader, book) pair in `test.csv`, predict the reader's rating.

## Data overview

- 60,630 known ratings: who rated which book and how many stars.
- For every book: its genre, number of pages, year, whether it won a prize, whether it is part of a series, and its
  author.

Nothing else is known about the readers: no age, no country, only the ratings they gave.

## Worked example

```
reader  book   rating          book   genre    pages  year  prize_winner  part_of_series  author
U0007   B0101  5               B0101  fantasy  512    2011  1             1               A0042
U0007   B0233  2               B0233  poetry   96     1978  0             0               A0007
U0150   B0101  4

test: id R00012, reader U0150, book B0233  ->  your guess, for example 2.3
```

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `ratings_train.csv` | 60,630 | `user, book, rating` | the known ratings, 1 to 5 stars |
| `items.csv` | 500 | `book, genre, pages, year, prize_winner, part_of_series, author` | one row per book |
| `test.csv` | 13,220 | `id, user, book` | the pairs to predict |
| `sample_submission.csv` | 13,220 | `id, rating` | the submission format (3 stars everywhere) |
| `starter.ipynb` | | | the starting notebook |

- Readers are `U0000` to `U0799`, books `B0000` to `B0499`, authors `A....`. 8 genres.
- Every reader in `test.csv` has at least 5 ratings in `ratings_train.csv`. Readers rated 5 to 402 books (median 54).
- Popular books have hundreds of ratings. 40 books are new: they have 0 to 3 ratings in `ratings_train.csv`.
  12 of them have no rating at all. About 2,400 test rows are about new books.
- No (reader, book) pair is in both files.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/ioai-book-club/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, rating`, one row per test pair. `rating` can be any number (3.7 is fine).
Predictions outside 1 to 5 only hurt you: clip them.

The score is the **mean absolute error (MAE)**:

**MAE** = sum of the absolute differences between predicted and actual ratings, divided by the number of predictions.

**Lower is better.**
Predicting 3 everywhere gives 1.02. Predicting the average rating everywhere gives 0.94.
The public leaderboard uses half of the test rows, the private leaderboard the other half.

## Competition rules

- numpy, pandas, scipy, scikit-learn and PyTorch are allowed.
- No external data. Everything is in the files above.
- Individual work.
- A CPU is enough. Good solutions run in under a minute.

## Baseline

`starter.ipynb` predicts `average rating + reader bias + book bias`. A reader bias says how generous the reader is,
a book bias how good the book is. Both are shrunk towards 0 when there are few ratings.
It scores **0.945** on the public leaderboard and **0.942** on the private one.
Edit the cell marked **YOUR SOLUTION**.

## Hints

1. Two readers who agreed in the past will probably agree again. Two books that the same readers liked are probably
   alike. Which one is easier to compute here: similar readers or similar books?
2. Every reader has a taste and every book has a style. Can you learn both as short vectors, so that their dot
   product explains what the biases cannot?
3. A new book with no ratings has no style vector. But it has a genre, a length, a year and an author. Books with the
   same description were rated in a certain way.
4. Do not trust a book with 2 ratings as much as a book with 200. Mix the two answers by the number of ratings.
5. Hold out some of your own training ratings, including some books you pretend are new, and measure MAE there
   before you submit.
