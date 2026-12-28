# Spot the Sarcasm

**November Camp · Day 10 · Tuesday, 24 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/nlp1-spot-the-sarcasm) · [Data files](https://www.kaggle.com/competitions/nlp1-spot-the-sarcasm/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Is this news headline real or a joke? Teach a model to hear sarcasm.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 8,500 | Accuracy · higher is better |

## Task

Some news websites write real news. Others write fake, funny news that sounds real: "area man", "nation's
scientists", "local mom". A reader who sees only the headline must decide: is this a normal news headline, or a
sarcastic joke?

Your job is to build a model that reads one news headline and says whether it is **sarcastic** (`1`) or **not
sarcastic** (`0`).

This is **text classification**: one short English text in, one of two labels out.

## Data overview

- **20,001 train headlines** with the label.
- **8,500 test headlines** without the label.

All headlines are in English and in lower case. About 48% of the train headlines are sarcastic. The test
headlines have the same mix. No headline appears twice, and no headline appears in both train and test (also not
after removing punctuation and spaces). The ids are random: the number in an id and the order of the rows say
nothing about the label.

## How to load the files

```python
import glob
import pandas as pd

DATA = "/kaggle/input/nlp1-spot-the-sarcasm"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))        # id, headline, label
test = pd.read_csv(find("test.csv"))          # id, headline

row = train.iloc[0]
print(row.headline, "->", "sarcastic" if row.label == 1 else "not sarcastic")
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, headline, label` | 20,001 | train headlines with their label (1 = sarcastic, 0 = not sarcastic) |
| `test.csv` | `id, headline` | 8,500 | test headlines, you predict the label |
| `sample_submission.csv` | `id, label` | 8,500 | the submission format (every headline gets label 0) |
| `starter.ipynb` | | | loads the data and writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/nlp1-spot-the-sarcasm/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every test headline. `label` is `1` (sarcastic)
or `0` (not sarcastic), a whole number.

The score is **accuracy**: the share of test headlines with the right label. Higher is better. The leaderboard
shows it as a fraction (0.85 means 85%).

The public leaderboard uses 30% of the test headlines. The private leaderboard uses the other 70% and decides the
final ranking. Both parts have the same share of sarcastic headlines. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other headlines or text datasets of any kind, and no labelling of test headlines by hand.
- No generative LLMs and no LLM APIs (no GPT, Llama, Gemini, Qwen and the like), also not to label, rewrite or
  create text.
- Allowed models:
  - anything from scikit-learn (for example TF-IDF, logistic regression, naive Bayes, SVM, trees), trained on the
    given data;
  - pretrained text encoders from Hugging Face **up to base size** (about 125 million parameters or fewer):
    BERT-family models (for example `bert-base-uncased`, `distilbert-base-uncased`, `roberta-base`,
    `distilroberta-base`, `google/electra-small-discriminator`) and sentence-transformers models (for example
    `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`). You may use them frozen
    or fine-tune them on the train headlines.
  - Not allowed: models that were already fine-tuned to detect sarcasm, irony or humour.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: it gives every test headline the most common training label, `0` (not
sarcastic, 10,492 of the 20,001 train headlines).

It scores **0.5247** on the public leaderboard and **0.5245** on the private one.

## Hints

1. Start simple. Turn every headline into word counts or TF-IDF numbers and train a logistic regression. How good
   is it? Which words get the largest weights for "sarcastic"? Do they make sense?
2. Keep a validation set (part of the train headlines) and use it to choose your settings. The public leaderboard
   has only 2,550 headlines, and the private leaderboard decides the ranking.
3. Do pairs of words (bigrams) help? Do pieces of words (character n-grams) help?
4. A pretrained sentence encoder turns every headline into a vector. A logistic regression on these vectors is
   fast to try. Is it better or worse than TF-IDF? Why could that be?
5. Fine-tuning a small pretrained transformer on the train headlines usually beats both. Use the GPU, start with a
   small model and 1-3 epochs, and watch the validation accuracy after every epoch.
6. Look at the headlines your model gets wrong. Would you get them right? Some are hard even for people.
