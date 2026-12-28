# Ask the Right Expert

**November Camp · Day 11 · Wednesday, 25 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/nlp2-ask-the-right-expert) · [Data files](https://www.kaggle.com/competitions/nlp2-ask-the-right-expert/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Thousands of questions, ten experts. Send every question to the right one.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 6,000 | Accuracy · higher is better |

## Task

A question and answer website gets thousands of questions every day. Each question must go to the right expert.
There are 10 experts, one for each topic: health, sports, computers, and so on. A person who sends the questions
by hand is too slow.

Your job is to build a model that reads one question (its title, its text and the best answer it got) and says
which of the **10 experts** (`0` to `9`) should get it.

This is **text classification**: a few English texts in, one of ten labels out.

## Data overview

- **20,000 train questions** with the label.
- **6,000 test questions** without the label.

Every question has three text fields:

- `title`: the short question line the user typed.
- `question`: more details. This field is **empty for about 45% of the questions** (the title says it all).
- `answer`: the best answer the question got.

The 10 experts (labels):

| label | expert topic |
|---|---|
| 0 | Society & Culture |
| 1 | Science & Mathematics |
| 2 | Health |
| 3 | Education & Reference |
| 4 | Computers & Internet |
| 5 | Sports |
| 6 | Business & Finance |
| 7 | Entertainment & Music |
| 8 | Family & Relationships |
| 9 | Politics & Government |

Every topic has exactly 2,000 train questions and 600 test questions. No question appears twice, and no question
appears in both train and test. The texts are written by many users: spelling mistakes and slang are normal. The
ids are random: the number in an id and the order of the rows say nothing about the label.

## How to load the files

```python
import glob
import pandas as pd

DATA = "/kaggle/input/nlp2-ask-the-right-expert"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"), keep_default_na=False)   # id, title, question, answer, label
test = pd.read_csv(find("test.csv"), keep_default_na=False)     # id, title, question, answer

row = train.iloc[0]
print(row.title, "->", row.label)
```

`keep_default_na=False` reads an empty field as empty text `""` (not as `NaN`).

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, title, question, answer, label` | 20,000 | train questions with their label (0 to 9) |
| `test.csv` | `id, title, question, answer` | 6,000 | test questions, you predict the label |
| `sample_submission.csv` | `id, label` | 6,000 | the submission format (every question gets label 0) |
| `starter.ipynb` | | | loads the data and writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/nlp2-ask-the-right-expert/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every test question. `label` is a whole number from
`0` to `9`.

The score is **accuracy**: the share of test questions with the right label. Higher is better. The leaderboard
shows it as a fraction (0.70 means 70%).

The public leaderboard uses 30% of the test questions. The private leaderboard uses the other 70% and decides the
final ranking. Both parts have the same number of questions per topic. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other questions or text datasets of any kind, and no labelling of test questions by hand.
- No generative LLMs and no LLM APIs (no GPT, Llama, Gemini, Qwen and the like), also not to label, rewrite or
  create text.
- Allowed models:
  - anything from scikit-learn (for example TF-IDF, logistic regression, naive Bayes, SVM, trees), trained on the
    given data;
  - pretrained text encoders from Hugging Face **up to base size** (about 125 million parameters or fewer):
    BERT-family models (for example `bert-base-uncased`, `distilbert-base-uncased`, `roberta-base`,
    `distilroberta-base`, `google/electra-small-discriminator`) and sentence-transformers models (for example
    `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`). You may use them frozen
    or fine-tune them on the train questions.
  - Not allowed: models that were already fine-tuned to sort texts into topics.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: it gives every test question label `0` (all topics have the same number of
train questions, so the smallest label is used).

It scores **0.1000** on the public leaderboard and **0.1000** on the private one.

## Hints

1. Start simple. Join the three fields into one text, turn it into TF-IDF numbers and train a logistic regression.
   How good is it? Which words get the largest weights for each expert?
2. Which field helps most? Train one model on the title only, one on the question only, one on the answer only.
   Compare them on a validation set. Remember that the question field is often empty.
3. Give every field its own TF-IDF and put the blocks side by side. A word in the title can then get a different
   weight than the same word in the answer.
4. Keep a validation set (part of the train questions) and use it to choose your settings. The public leaderboard
   has only 1,800 questions, and the private leaderboard decides the ranking.
5. A pretrained sentence encoder turns a title into a vector. A logistic regression on these vectors is fast to
   try. Can you combine its probabilities with the ones of your TF-IDF model?
6. Look at the confusion matrix. Which experts get mixed up? Would a person always know the right one?
