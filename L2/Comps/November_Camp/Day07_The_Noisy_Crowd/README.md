# The Noisy Crowd

**November Camp · Day 7 · Saturday, 21 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/exam-d1-the-noisy-crowd) · [Data files](https://www.kaggle.com/competitions/exam-d1-the-noisy-crowd/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Thousands of photo labels from volunteers who disagree, and only 20 trusted ones. Find the true class of every photo.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 3,000 | Accuracy · higher is better |

## Task

A museum has thousands of small photos. Each photo shows one of **10 classes**. The museum asked volunteers to
sort the photos. Labels from volunteers are cheap, so there are many of them, but the volunteers often disagree.

Some volunteers are careful. Some are in a hurry. One of them never really looked at the photos. One keeps mixing
up two pairs of classes. One answers the same class whenever he is not sure. Nobody tells you who is who.

The curator, an expert, labeled only **2 photos per class** herself. Her 20 labels are always right.

Your job: predict the class of each of the 3,000 test photos.

## The classes

| label | class | label | class |
|---|---|---|---|
| 0 | aircraft | 5 | dog |
| 1 | bird | 6 | frog |
| 2 | car | 7 | horse |
| 3 | cat | 8 | ship |
| 4 | deer | 9 | truck |

## What you get

- **Crowd labels** (`annotations.csv`): 11,000 crowd photos, 25,531 labels from 19 volunteers. Every photo has
  1 to 5 labels. Some volunteers labeled many photos, some only a few.
- **Gold labels** (`gold.csv`): the curator's 20 labels. These 20 photos are also in the crowd pool, so you can
  compare each volunteer with the curator.
- **Features** (`features.npz`): 384 numbers for every crowd photo and every test photo. They come from the
  pretrained model DINOv2-small (`facebook/dinov2-small`, CLS token, photo resized to 224x224). You do not need a
  GPU to use them.
- **Photos** (`images.npz`): the photos themselves, 32x32 pixels, RGB, if you want to compute your own features
  or fine-tune a network.

## What is hidden

- How reliable each volunteer is, and what kind of mistakes each one makes.
- The true class of the crowd photos (except the 20 gold photos).
- The true class of the test photos. The test photos have no crowd labels.

## How to load the files

```python
import numpy as np, pandas as pd
ann = pd.read_csv("annotations.csv")            # image_id, annotator_id, label
gold = pd.read_csv("gold.csv")                  # image_id, label
f = np.load("features.npz")                     # crowd_ids, crowd (11000, 384), test_ids, test (3000, 384)
im = np.load("images.npz")                      # crowd_ids, crowd (11000, 32, 32, 3), test_ids, test (3000, 32, 32, 3)
test = pd.read_csv("test.csv")                  # id, in the same order as f["test_ids"]
```

## Files

| file | columns or keys | rows | what it is |
|---|---|---|---|
| `annotations.csv` | `image_id, annotator_id, label` | 25,531 | one row per volunteer label |
| `gold.csv` | `image_id, label` | 20 | the curator's labels, 2 per class |
| `test.csv` | `id` | 3,000 | the test photos |
| `features.npz` | `crowd_ids, crowd, test_ids, test` | 11,000 + 3,000 | DINOv2-small features, 384 numbers per photo |
| `images.npz` | `crowd_ids, crowd, test_ids, test` | 11,000 + 3,000 | the photos, 32x32x3, uint8 |
| `sample_submission.csv` | `id, label` | 3,000 | the submission format |
| `starter.ipynb` | | | the baseline notebook |

Crowd photo ids look like `C05678`, test photo ids like `X01234`. The ids are random: the number, the row order
and the file order say nothing about the class. Every class has the same number of test photos.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/exam-d1-the-noisy-crowd/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with columns `id, label`: one row per test photo, `label` is an integer from 0 to 9.

The score is **accuracy**: the share of test photos with the correct label, higher is better. The leaderboard shows
it as a fraction (0.75 means 75%). The public leaderboard uses 30% of the test photos. The private leaderboard uses
the other 70% and decides the final ranking. The sample submission (every photo gets the class the crowd says most
often) scores 0.10000 public, 0.10000 private.

## Exam rules

- Individual work. No help from other people.
- No LLM assistants or chatbots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other datasets of any kind, and no labelling of photos by hand.
- Allowed pretrained models: DINOv2 from Hugging Face (`facebook/dinov2-small`, `-base`, `-large`, `-giant`) and
  ImageNet-pretrained models from torchvision or timm. No CLIP or other image-text models.
- Allowed libraries: numpy, pandas, scipy, scikit-learn, PyTorch (with torchvision, timm, transformers to load the
  allowed models), matplotlib.

## Baseline

`starter.ipynb`: every volunteer gets one vote. Each crowd photo gets the class with the most votes; on a tie,
the lowest class number wins. Then logistic regression learns from the features of all 11,000 crowd photos with
these labels and predicts the test photos. It runs on a CPU in under a minute.

It scores **0.76000 public, 0.76143 private** (76.0% and 76.1% of the test photos). Edit only the cell marked **YOUR SOLUTION**.

## Hints

1. Do all volunteers deserve the same vote?
2. The curator's 20 labels are expensive. What can they tell you about each volunteer?
3. You can also compare a volunteer with the other volunteers on the photos they share. Who agrees with whom?
4. A volunteer who is always wrong in the same way is still useful. How?
5. Some photos were only labeled by people you do not trust. What else can you use for those photos?
