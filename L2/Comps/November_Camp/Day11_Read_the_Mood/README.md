# Read the Mood

**November Camp · Day 11 · Wednesday, 25 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/nlp2-read-the-mood) · [Data files](https://www.kaggle.com/competitions/nlp2-read-the-mood/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Sad, happy, angry or scared? Teach a model to read the feeling in a message.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 4,001 | Accuracy · higher is better |

## Task

People write short messages on social media every day: "i feel so alone tonight", "i am thrilled about the trip".
Most of them show a feeling. A reader can often tell the feeling from a few words.

Your job is to build a model that reads one short message and says which of **6 emotions** it shows.

This is **text classification**: one short English text in, one of six labels out.

| label | emotion |
|---|---|
| 0 | sadness |
| 1 | joy |
| 2 | love |
| 3 | anger |
| 4 | fear |
| 5 | surprise |

## Data overview

- **13,999 train messages** with the label.
- **4,001 test messages** without the label.

All messages are in English and in lower case, with letters and spaces only (no punctuation). Most have 10 to 30
words. The emotions are not equally common: joy (34%) and sadness (29%) are frequent, surprise (4%) is rare. The
test messages have the same mix. No message appears twice, and no message appears in both train and test. The ids
are random: the number in an id and the order of the rows say nothing about the label.

## How to load the files

```python
import glob
import pandas as pd

DATA = "/kaggle/input/nlp2-read-the-mood"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))        # id, text, label
test = pd.read_csv(find("test.csv"))          # id, text

NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
row = train.iloc[0]
print(row.text, "->", NAMES[row.label])
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, text, label` | 13,999 | train messages with their label (0 to 5, see the table above) |
| `test.csv` | `id, text` | 4,001 | test messages, you predict the label |
| `sample_submission.csv` | `id, label` | 4,001 | the submission format (every message gets label 1, joy) |
| `starter.ipynb` | | | loads the data and writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/nlp2-read-the-mood/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every test message. `label` is a whole number from
`0` to `5`.

The score is **accuracy**: the share of test messages with the right label. Higher is better. The leaderboard
shows it as a fraction (0.85 means 85%).

The public leaderboard uses 30% of the test messages. The private leaderboard uses the other 70% and decides the
final ranking. Both parts have the same mix of emotions. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other messages or text datasets of any kind, and no labelling of test messages by hand.
- No generative LLMs and no LLM APIs (no GPT, Llama, Gemini, Qwen and the like), also not to label, rewrite or
  create text.
- Allowed models:
  - anything from scikit-learn (for example TF-IDF, logistic regression, naive Bayes, SVM, trees), trained on the
    given data;
  - pretrained text encoders from Hugging Face **up to base size** (about 125 million parameters or fewer):
    BERT-family models (for example `bert-base-uncased`, `distilbert-base-uncased`, `roberta-base`,
    `distilroberta-base`, `google/electra-small-discriminator`) and sentence-transformers models (for example
    `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`). You may use them frozen
    or fine-tune them on the train messages.
  - Not allowed: models that were already fine-tuned to detect emotions or sentiment.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: it gives every test message the most common training label, `1` (joy,
4,734 of the 13,999 train messages).

It scores **0.3383** on the public leaderboard and **0.3381** on the private one.

## Hints

1. Start simple. Turn every message into word counts or TF-IDF numbers and train a logistic regression. How good
   is it? Which words get the largest weights for each emotion? Do they make sense?
2. Keep a validation set (part of the train messages) and use it to choose your settings. The public leaderboard
   has only 1,200 messages, and the private leaderboard decides the ranking.
3. Do pairs of words (bigrams) help? Do pieces of words (character n-grams) help?
4. Look at the confusion matrix. Which emotions does your model mix up? Love and joy? Fear and surprise? Why?
5. A pretrained sentence encoder turns every message into a vector. A logistic regression on these vectors is fast
   to try. Is it better or worse than TF-IDF? Can you average the two models?
6. Fine-tuning a small pretrained transformer on the train messages can beat both. Use the GPU, start with a small
   model and 1-3 epochs, and watch the validation accuracy after every epoch.
