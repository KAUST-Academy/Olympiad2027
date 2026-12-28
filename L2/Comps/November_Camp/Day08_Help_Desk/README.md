# Help Desk

**November Camp · Day 8 · Sunday, 22 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/exam-d2-help-desk) · [Data files](https://www.kaggle.com/competitions/exam-d2-help-desk/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Route every bank customer message to one of 77 request types, or to other when it fits none of them.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 3,000 | Accuracy · higher is better |

## Task

A bank gets thousands of messages from its customers every day. A message about a card that has not arrived
should go to the card team. A message about a transfer that failed should go to the payments team. Today a person
reads every message and sends it to the right team. The bank wants a model to do this.

There are **77 request types**. But not every message is about the bank. Some customers type into the bank chat
whatever is on their mind: a recipe, the weather, how to clean a carpet. These messages belong to the class
**"other"**, and the model must say so instead of sending them to a team.

Your job: give every test message its request type (0 to 76), or 77 when it is "other".

## What a message looks like

Three rows of `train.csv`:

| id | text | label |
|---|---|---|
| H00055 | where is the nearest bank machine | 3 (atm support) |
| H00086 | what is the status of my cards delivery | 11 (card arrival) |
| H07651 | do people prefer summer over fall | 77 (other) |

All texts are written the same way: lowercase, no punctuation (an apostrophe is dropped, so "didn't" is
"didnt", every other symbol became a space), single spaces.

## The classes

`classes.csv` gives a short name for every label, for example 11 "card arrival", 12 "card delivery estimate",
41 "lost or stolen card", 63 "transaction charged twice", 77 "other". Some request types are very close to each
other. Read the list before you start.

The request types do not all have the same number of training messages (from 59 to 180).

## What "other" means

"Other" is everything that is not one of the 77 request types: questions about health, travel, cooking, cars,
films, and so on. In the test set, about **one message in ten** is "other".

Train has only **50** "other" messages among its 10,363 messages (0.5%). Most "other" messages in the test set are
about topics that never appear in train. So a model that only learns "other" as one more class will miss many
of them.

## How to load the files

```python
import pandas as pd
train = pd.read_csv("train.csv")              # id, text, label
test = pd.read_csv("test.csv")                # id, text
classes = pd.read_csv("classes.csv")          # label, name
print(train.label.value_counts().head())
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, text, label` | 10,363 | messages with their label (10,313 bank messages, 50 "other") |
| `test.csv` | `id, text` | 3,000 | the messages to label |
| `classes.csv` | `label, name` | 78 | the name of every label (0 to 76 request types, 77 other) |
| `sample_submission.csv` | `id, label` | 3,000 | the submission format |

Ids look like `H01234`. They are random: the number and the row order say nothing about the label. No message
appears twice, and no test message appears in train.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/exam-d2-help-desk/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with columns `id, label`: one row per test message, `label` is an integer from 0 to 77.

The score is **accuracy**: the share of test messages with the correct label, higher is better. A request type
counts like "other": every message is worth the same. The leaderboard shows a fraction (0.75 means 75%). The
public leaderboard uses 30% of the test messages. The private leaderboard uses the other 70% and decides the final
ranking. Both parts have the same share of "other" messages.

## Exam rules

- Individual work. Do not talk to anyone about the task during the exam.
- No LLM assistants or chatbots (ChatGPT, Gemini, Copilot, Claude and the like). No code completion by AI.
- No large language models of any kind, not even to label or rewrite messages.
- No external data. Everything you need is in the files. Do not label messages by hand.
- Allowed pretrained models: general text encoders from Hugging Face: `bert-base-uncased`,
  `distilbert-base-uncased`, `roberta-base`, `sentence-transformers/all-MiniLM-L6-v2`,
  `sentence-transformers/all-mpnet-base-v2`, `intfloat/e5-small-v2`, `intfloat/e5-base-v2`. You may fine-tune
  them. No model that was already fine-tuned for intent classification or for banking.
- Allowed libraries: numpy, pandas, scikit-learn, PyTorch, transformers, sentence-transformers.
- Work in a Kaggle Notebook. A GPU is available. Internet is on, to download the allowed models.

## Baseline

The starter notebook loads the data and writes a submission file in the right format. Its answer is the baseline, `sample_submission.csv`: every message gets the most common class
of train, 15 "card payment fee charged". It scores **0.01557 public, 0.01571 private**. Answering "other"
(77) for every message would score about 0.10.

## Hints

1. How sure is your model when a message is about something else entirely?
2. Train has only a few "other" examples. How can you still decide when to answer "other"?
3. You will choose some settings. On which messages can you test them, if not on the test set?
4. Words or meaning: which one separates "card arrival" from "card delivery estimate"?
5. A message that is very far from every training message: what does that tell you?
