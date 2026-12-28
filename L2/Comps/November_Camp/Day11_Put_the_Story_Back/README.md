# Put the Story Back

**November Camp · Day 11 · Wednesday, 25 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/nlp2-put-the-story-back) · [Data files](https://www.kaggle.com/competitions/nlp2-put-the-story-back/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Five sentences, shuffled. Put every story back in the right order.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 15,000 | Accuracy · higher is better |

## Task

Someone took thousands of short stories, 5 sentences each, and shuffled the sentences. Your job is to put every
sentence back in its place.

To do that, a model must understand how a story flows: who is introduced first, what happens next, how it ends.
"Once upon a time" or a name with no "he" or "she" before it often starts a story. "Finally" or "from then on" often
ends it. A sentence that says "He took the job" must come after the sentence about the job offer.

This is the text version of The Shuffled Photo.

## Data overview

- **15,000 train stories**, shuffled, with the answer for every sentence.
- The same **15,000 train stories in the right order** (`train_stories.csv`), so you can make as many new shuffled
  puzzles as you like.
- **3,000 test stories**, shuffled, without the answer. They are other stories.

All stories are short, simple English, about everyday life.

## How a puzzle is made

1. A story has exactly 5 sentences, at positions 0, 1, 2, 3, 4 (0 is the first sentence).
2. The 5 sentences are shuffled and written into 5 **slots**, numbered 0 to 4.
3. Every slot is one row. The id `S01234_3` means slot 3 of story `S01234`. The 5 rows of a story are in slot order.

**Your answer:** for every slot of every test story, the original position (0 to 4) of the sentence in that slot.

The 5 answers of one story always use each position exactly once.

## How to load the files

```python
import glob
import pandas as pd

DATA = "/kaggle/input/nlp2-put-the-story-back"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))                # id, sentence, label
test = pd.read_csv(find("test.csv"))                  # id, sentence
stories = pd.read_csv(find("train_stories.csv"))      # story_id, s0, s1, s2, s3, s4 (right order)

one = train[train.id.str.startswith(train.id[0][:6])]
print(" ".join(one.sort_values("label").sentence))     # the story in the right order
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, sentence, label` | 75,000 | one row per slot of a train story; `label` is the original position |
| `test.csv` | `id, sentence` | 15,000 | one row per slot of a test story |
| `train_stories.csv` | `story_id, s0, s1, s2, s3, s4` | 15,000 | the train stories in the right order |
| `sample_submission.csv` | `id, label` | 15,000 | the submission format (every sentence stays in its slot) |
| `starter.ipynb` | | | loads the data, shows one story, writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/nlp2-put-the-story-back/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every row of `test.csv`. `label` is a whole number
from 0 to 4: the original position of the sentence in that slot.

The score is **accuracy**: the share of sentences you put back in the right position. Higher is better. The
leaderboard shows it as a fraction (0.60 means 60%).

The public leaderboard uses 30% of the test stories (all 5 sentences of a story are always in the same part). The
private leaderboard uses the other 70% and decides the final ranking. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other stories or text datasets, and no solving test stories by hand.
- No generative LLMs and no LLM APIs (no GPT, Llama, Gemini, Qwen and the like).
- You **may** make as many new puzzles as you like from `train_stories.csv`. That is part of the game.
- Allowed models:
  - anything from scikit-learn, trained on the given data;
  - pretrained text encoders from Hugging Face **up to base size** (about 125 million parameters or fewer):
    BERT-family models (for example `bert-base-uncased`, `distilbert-base-uncased`, `roberta-base`,
    `google/electra-small-discriminator`) and sentence-transformers models (for example
    `sentence-transformers/all-MiniLM-L6-v2`). You may use them frozen or fine-tune them.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: every sentence stays in its slot. A sentence is in the right place by luck
about one time in five.

It scores **0.188** on the public leaderboard and **0.199** on the private one.

## Hints

1. Some sentences tell you their position on their own: first sentences introduce a person or a place, last
   sentences wrap up. How could a classifier learn "which position is this sentence?"
2. Some sentences only make sense after another one. How can you score "does sentence B come right after
   sentence A?" Where do you get training pairs?
3. Every story uses each position exactly once. There are only 5! = 120 orders. Try them all and keep the best.
4. `train_stories.csv` can give you far more than 15,000 puzzles.
5. Check your ideas on train stories that your model did not learn from, before you submit.
