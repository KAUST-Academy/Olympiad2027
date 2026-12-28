# The Alien Library: Round 2

**November Camp · Day 2 · Sunday, 15 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/the-alien-library-round-2) · [Data files](https://www.kaggle.com/competitions/the-alien-library-round-2/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

This round uses the same data as [Round 1](../Day01_The_Alien_Library/) and has a separate leaderboard.

A library in an unknown language, no dictionary and no labels. Learn the language from raw text and fill the missing word in each damaged sentence.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,answer` | 6,000 | Accuracy · higher is better |

## Task

A library written in an unknown language has been found. Nobody can translate it. There is no dictionary and no teacher. All we have is the raw text: 300,000 sentences.

Some pages are damaged. In each damaged sentence **one word is missing**, and for each gap there are **five candidate words**. Choose the right one.

There are no labels to learn from. The only way to do well is to learn the patterns of the language from the raw text itself. This is **self-supervised learning**.

## Worked example

```
sentence:   miko tasu ____ bero lan .
option_a:   kelu
option_b:   moraf
option_c:   tisandu
option_d:   ravo
option_e:   supin
answer:     C
```

The full sentence was `miko tasu tisandu bero lan .`

## About the language

It is a real human language in disguise: the patterns you find are real patterns.

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `corpus.txt` | 300,000 | one sentence per line | the library: raw text, words separated by spaces |
| `dev.csv` | 1,000 | `id, sentence, option_a, ..., option_e, answer` | damaged sentences **with** the answer, to test your ideas |
| `test.csv` | 6,000 | `id, sentence, option_a, ..., option_e` | damaged sentences to solve |
| `sample_submission.csv` | 6,000 | `id, answer` | the submission format |
| `starter.ipynb` | | | the baseline notebook |

- The gap is written `____`. Each sentence has exactly one gap.
- The marks `. , ? !` are punctuation. Everything else is a word. There are 6,248 different words.
- Every word in the questions also appears in `corpus.txt`.
- No test or dev sentence is in `corpus.txt`.

In a Kaggle notebook the files are under `/kaggle/input/`. The baseline notebook finds the folder by itself.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/the-alien-library-round-2/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, answer`, one row per test question. `answer` is one capital letter: `A`, `B`, `C`, `D` or `E`.

```
id,answer
te_0000,A
te_0001,C
...
```

### Scoring

The score is **accuracy**: the fraction of gaps filled with the right word, between 0 and 1 (0.60 means 60% correct). Higher is better. Guessing gives 0.20.

The public leaderboard uses half of the test questions, the private leaderboard the other half.

## Competition rules

- **No pretrained models and no external text.** Everything must be learned from `corpus.txt` (and `dev.csv`).
- numpy, scikit-learn, gensim and PyTorch are allowed.
- A CPU is enough. You do not need a GPU.
- Individual work, one account per student, no LLMs or coding assistants other than the camp assistant.

## Baseline

`starter.ipynb` is included in this folder. It counts how often each word appears in `corpus.txt` and always answers with the most frequent option. It never reads the sentence and scores about **0.29**. Edit the cell marked **YOUR SOLUTION**.

## Hints

1. You can make your own practice questions from the corpus: hide a word, try to guess it. With 300,000 sentences you never run out of practice.
2. Which words like to stand next to each other?
3. A word is known by the company it keeps.
4. The gap has a left side and a right side. Both sides tell you something, and so does the order of the words.
5. The wrong options are not random. Some of them look fine next to the neighbour words but do not fit the whole sentence.
6. Compare your ideas on `dev.csv` before you submit. Look at the questions you get wrong.
