# Human or Machine?

**November Camp · Day 12 · Thursday, 26 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/genai-human-or-machine) · [Data files](https://www.kaggle.com/competitions/genai-human-or-machine/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Tell human answers from chatbot answers.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 5,000 | Accuracy · higher is better |

## Task

People ask questions on the internet, and other people answer them. Today a chatbot can also write the answer.
The chatbot answer often looks just as good. Can a model tell who wrote it?

Your job is to build a model that reads one answer to a question and says whether a **machine** wrote it (`1`)
or a **human** wrote it (`0`).

This is **text classification**: one English text in, one of two labels out.

## Data overview

- **19,164 train answers** with the label. 9,582 are human and 9,582 are machine.
- **5,000 test answers** without the label. Half of them are human and half are machine.

Every row has the question and one answer to it. The questions come from a few kinds of websites: everyday
"explain it simply" questions, money and personal finance questions, short fact questions and computer science
topics. The human answers were written by people on question-and-answer websites (and a few come from an online
encyclopedia). The machine answers were written by a chatbot that got the same question.

The answers are cleaned in the same way for both kinds:

- Spaces, new lines and quotes are made uniform, and links, website markers and special characters are removed.
- Answers in which the chatbot says what it is ("as an AI ...") are removed.
- Every answer is cut to whole sentences and has **12 to 80 words**. Human and machine answers have the same mix
  of lengths, so the length alone tells you almost nothing.

No question appears in both train and test. In the test set every question appears only once. In the train set
some questions have two answers, one human and one machine. The ids are random: the number in an id and the order
of the rows say nothing about the label.

## How to load the files

```python
import glob
import pandas as pd

DATA = "/kaggle/input/genai-human-or-machine"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))        # id, question, answer, label
test = pd.read_csv(find("test.csv"))          # id, question, answer

row = train.iloc[0]
print(row.question)
print(row.answer, "->", "machine" if row.label == 1 else "human")
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, question, answer, label` | 19,164 | train answers with their label (1 = machine, 0 = human) |
| `test.csv` | `id, question, answer` | 5,000 | test answers, you predict the label |
| `sample_submission.csv` | `id, label` | 5,000 | the submission format (every answer gets label 0) |
| `starter.ipynb` | | | loads the data and writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/genai-human-or-machine/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every test answer. `label` is `1` (machine) or
`0` (human), a whole number.

The score is **accuracy**: the share of test answers with the right label. Higher is better. The leaderboard
shows it as a fraction (0.85 means 85%).

The public leaderboard uses 30% of the test answers. The private leaderboard uses the other 70% and decides the
final ranking. Both parts are half human and half machine. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLMs at all. No chatbots, LLM assistants or code copilots of any kind, and no LLM APIs.
- No generative language models of any size, also not small ones, and also not as a tool. For example, you may
  not use a language model to measure how "surprising" or "likely" a text is, and you may not use one to label,
  rewrite or create text.
- No external data: no other human or machine texts of any kind, and no labelling of test answers by hand.
- Allowed models:
  - anything from scikit-learn (for example TF-IDF, logistic regression, naive Bayes, SVM, trees), trained on the
    given data;
  - pretrained text encoders from Hugging Face **up to base size** (about 125 million parameters or fewer):
    BERT-family models (for example `bert-base-uncased`, `distilbert-base-uncased`, `roberta-base`,
    `distilroberta-base`, `google/electra-small-discriminator`) and sentence-transformers models (for example
    `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`). You may use them frozen
    or fine-tune them on the train answers.
  - Not allowed: models that were already fine-tuned to detect machine-written or AI-written text.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: it gives every test answer the label `0` (human). The train set has
9,582 answers of each label, so there is no most common label, and the tie goes to `0`.

It scores **0.5000** on the public leaderboard and **0.5000** on the private one.

## Hints

1. Start simple. Turn every answer into word counts or TF-IDF numbers and train a logistic regression. How good
   is it? Which words get the largest weights for "machine" and for "human"? Do they make sense?
2. Keep a validation set (part of the train answers) and use it to choose your settings. The public leaderboard
   has only 1,500 answers, and the private leaderboard decides the ranking.
3. Some questions in train have two answers. Put both answers of a question on the same side when you split off
   your validation set (look at `GroupKFold` in scikit-learn). Then your validation score is closer to the test
   score.
4. Do pairs of words help? Do pieces of words (character n-grams) help? Should you lower-case the text, or do
   capital letters and punctuation carry a signal?
5. Count simple things: question marks, semicolons, digits, brackets, sentence length. Which of them differ
   between people and the machine? Add them as extra features.
6. A pretrained sentence encoder turns every answer into a vector. A logistic regression on these vectors is fast
   to try. Is it better or worse than TF-IDF? Can you combine both?
7. Fine-tuning a small pretrained transformer on the train answers is usually the strongest. Use the GPU, start
   with a small model and 1-3 epochs, and watch the validation accuracy after every epoch.
8. Look at the answers your model gets wrong. Would you get them right? Some are hard even for people.
