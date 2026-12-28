# Find the Fake Word

**November Camp · Day 13 · Friday, 27 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/mock-find-the-fake-word) · [Data files](https://www.kaggle.com/competitions/mock-find-the-fake-word/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Find the one word a language model swapped into each sentence.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 8,000 | Accuracy · higher is better |

## Task

Every sentence in this competition is a real English sentence from an article, with one change: **exactly one
word was swapped for a fake word**. A computer program that knows English well hid the word and suggested other
words that could fit in its place. One of those suggestions was put into the sentence.

The fake word usually fits the grammar. But the sentence is less natural with it. Example:

> Punctelia nashii is a species of foliose lichen in the **name** Parmeliaceae.

Here the real word was "family". This one is easy for a person. Many others are harder, for example:

> In the 1930s, Lewis took part in the Federal Art **Survey** run by the Works Progress Administration.

(the real word was "Project"). You need a model that understands what the whole sentence is about.

**Your answer:** for every test sentence, the position of the fake word.

## Data overview

- **40,000 train sentences**, each with the position of its fake word.
- **8,000 test sentences**, without the answer. They come from other articles than the train sentences.

How the positions work:

1. Split the sentence on single spaces: `words = sentence.split(" ")`.
2. The answer (`label`) is the index of the fake word in `words`. The first word has index 0.
3. A sentence has 12 to 30 words, so the answer is a whole number from 1 to 29.

What we promise about the fake word:

- Every sentence has exactly one fake word. All other words are the original ones.
- The fake word is never the first word.
- The fake word is made of letters only (a-z, A-Z). If the original word had punctuation stuck to its end (like a
  comma or a full stop), the fake word has the same punctuation: `"city,"` can become `"town,"`.
- The fake word starts with a capital letter if and only if the original word did.
- The fake word is a real word (no made-up words, no spelling mistakes). It is not just another form of the
  original (not the plural, not the same word with a different ending).

## How to load the files

```python
import glob
import pandas as pd

DATA = "/kaggle/input/mock-find-the-fake-word"
def find(name):
    hits = sorted(glob.glob(f"{DATA}/**/{name}", recursive=True)) or sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    return hits[0]
train = pd.read_csv(find("train.csv"))     # id, sentence, label
test = pd.read_csv(find("test.csv"))       # id, sentence

words = train.sentence[0].split(" ")
print(words[train.label[0]])               # the fake word of the first train sentence
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, sentence, label` | 40,000 | train sentences; `label` is the index of the fake word |
| `test.csv` | `id, sentence` | 8,000 | test sentences, each with one fake word |
| `sample_submission.csv` | `id, label` | 8,000 | the submission format (the baseline answer) |
| `starter.ipynb` | | | loads the data, shows some fake words, writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/mock-find-the-fake-word/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every row of `test.csv`. `label` is a whole number:
the index of the fake word in `sentence.split(" ")`.

The score is **accuracy**: the share of test sentences where you found the fake word. Higher is better. The
leaderboard shows it as a fraction (0.60 means 60%).

The public leaderboard uses 30% of the test sentences (chosen at random). The private leaderboard uses the other
70% and decides the final ranking. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No generative LLMs and no LLM APIs (no GPT, Llama, Gemini, Qwen and the like).
- No external data: no other text datasets, and no looking up the test sentences on the internet or by hand.
- Allowed models:
  - anything from scikit-learn, trained on the given data;
  - pretrained text encoders from Hugging Face **up to base size**: BERT (for example `bert-base-cased`,
    `bert-base-uncased`), RoBERTa (`roberta-base`, `distilroberta-base`), DistilBERT, ELECTRA small or base
    (`google/electra-small-discriminator`, `google/electra-base-discriminator`) and `microsoft/deberta-v3-base`.
    You may use them frozen or fine-tune them, also with their masked-language-model heads.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: every test sentence gets the same answer, index 7, which is the most
common answer in train. It is right only when the fake word happens to be at that index.

It scores **0.058** on the public leaderboard and **0.060** on the private one.

## Hints

1. Do not guess from the position. The fake word can be almost anywhere, so you must look at the words.
2. A model that reads a sentence with one word hidden can tell you how well each word fits its place. Hide the
   words one at a time. Which word is the most surprising? Compare each word with the word the model likes best
   in that place.
3. A rare word is not the same as a fake word. Compare how well a word fits *here* with how common it is anywhere.
4. Some pretrained models were trained to spot replaced words. Read about how ELECTRA was trained.
5. Train a model that gives one score per word and compare the words *inside* one sentence: exactly one of them is
   the answer. Tokenizers cut long words into pieces; use the first piece of each word.
6. Keep some train sentences aside to measure your ideas before you submit.
