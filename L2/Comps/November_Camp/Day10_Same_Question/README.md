# Same Question?

**November Camp · Day 10 · Tuesday, 24 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/nlp1-same-question) · [Data files](https://www.kaggle.com/competitions/nlp1-same-question/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Two questions, different words. Do they ask the same thing?

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 6,000 | Accuracy · higher is better |

## Task

On a question-and-answer website, people often ask a question that someone else has already asked, in other
words. "How do I learn to code fast?" and "What is the quickest way to learn programming?" ask the same thing. If
the website can find such pairs, it can show the old answers at once.

Your job is to build a model that reads **two questions** and says whether they ask **the same thing** (`1`) or
**not** (`0`).

This is **sentence-pair classification**: two short English texts in, one of two labels out.

## Data overview

- **20,000 train pairs** of questions with the label.
- **6,000 test pairs** without the label.

The labels were given by people. "The same thing" means: one good answer would answer both questions. The labels
are not perfect: people sometimes disagree. About 26% of the train pairs ask the same thing. The test pairs have
the same mix.

Every question appears in **only one pair** of the whole competition (train and test together), also after
removing upper case, punctuation and extra spaces. So you cannot link pairs through a shared question: every pair
must be judged from its own two questions. The two questions of a pair are in random order. The ids are random:
the number in an id and the order of the rows say nothing about the label.

## How to load the files

```python
import glob
import pandas as pd

DATA = "/kaggle/input/nlp1-same-question"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"), keep_default_na=False)    # id, question1, question2, label
test = pd.read_csv(find("test.csv"), keep_default_na=False)      # id, question1, question2

row = train.iloc[0]
print(row.question1, "|", row.question2, "->", "same" if row.label == 1 else "different")
```

`keep_default_na=False` keeps every question as text (pandas would otherwise turn a question like "NA" into an
empty value).

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, question1, question2, label` | 20,000 | train pairs with their label (1 = same question, 0 = different) |
| `test.csv` | `id, question1, question2` | 6,000 | test pairs, you predict the label |
| `sample_submission.csv` | `id, label` | 6,000 | the submission format (every pair gets label 0) |
| `starter.ipynb` | | | loads the data and writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/nlp1-same-question/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every test pair. `label` is `1` (same question) or
`0` (different questions), a whole number.

The score is **accuracy**: the share of test pairs with the right label. Higher is better. The leaderboard shows it
as a fraction (0.80 means 80%). Note: about 74% of the pairs have label 0, so a model must beat 0.74 to be better
than always saying "different".

The public leaderboard uses 30% of the test pairs. The private leaderboard uses the other 70% and decides the final
ranking. Both parts have the same share of same-question pairs. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other question pairs or text datasets of any kind, and no labelling of test pairs by hand.
- No generative LLMs and no LLM APIs (no GPT, Llama, Gemini, Qwen and the like), also not to label, rewrite or
  create text.
- Allowed models:
  - anything from scikit-learn (for example TF-IDF, logistic regression, naive Bayes, SVM, trees), trained on the
    given data;
  - pretrained text encoders from Hugging Face **up to base size** (about 125 million parameters or fewer):
    BERT-family models (for example `bert-base-uncased`, `distilbert-base-uncased`, `roberta-base`,
    `distilroberta-base`, `google/electra-small-discriminator`) and sentence-transformers models (for example
    `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`). You may use them frozen
    or fine-tune them on the train pairs.
  - Not allowed: cross-encoders or other models that were already fine-tuned to classify question pairs or
    paraphrases (duplicate questions, paraphrase detection, sentence-pair similarity scores). A model that
    gives one vector per sentence, like the sentence-transformers models above, is allowed.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: it gives every test pair the most common training label, `0` (different
questions, 14,778 of the 20,000 train pairs).

It scores **0.7389** on the public leaderboard and **0.7390** on the private one.

## Hints

1. Start simple. How many words do the two questions share? Turn both questions into TF-IDF vectors: how similar
   are they (cosine similarity)? Train a logistic regression on a few such numbers.
2. Keep a validation set (part of the train pairs) and use it to choose your settings and your threshold. The
   public leaderboard has only 1,800 pairs, and the private leaderboard decides the ranking.
3. With 74% label 0, accuracy can hide problems. Look at your validation confusion matrix: how many real
   "same" pairs do you find?
4. A pretrained sentence encoder turns every question into a vector u or v. Which numbers describe a pair?
   Try the cosine of u and v, |u - v| and u * v (element by element).
5. A cross-encoder reads both questions together, as one input: `[CLS] question 1 [SEP] question 2 [SEP]`.
   Fine-tune a small pretrained transformer like this on the GPU. Does it beat the sentence vectors? Why could it?
6. "How do I lose weight?" and "How do I lose weight fast?": same or different? Look at the pairs your model gets
   wrong and at the labels. Some labels are debatable.
