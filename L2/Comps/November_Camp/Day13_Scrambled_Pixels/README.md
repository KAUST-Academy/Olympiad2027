# Scrambled Pixels

**November Camp · Day 13 · Friday, 27 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/mock-scrambled-pixels) · [Data files](https://www.kaggle.com/competitions/mock-scrambled-pixels/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Classify photos whose pixels were shuffled by a secret rule.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 10,000 | Accuracy · higher is better |

## Task

We took small colour photos of 10 everyday classes and moved their pixels around. Every photo was scrambled with
the **same secret rule**: pixel position 0 of every scrambled photo comes from the same place in the original photo,
and so on for all 1,024 positions. The colours themselves were not changed. Now the photos look like coloured noise.

Your job: tell the class of every scrambled test photo.

## Data overview

- **45,000 train photos** with their class.
- **10,000 test photos** without their class. They are different photos, scrambled with the same rule.
- Every photo is 32 x 32 pixels with 3 colour values (red, green, blue), stored as whole numbers from 0 to 255.
- The rule moves whole pixels: the 3 colour values of a pixel always move together.
- There are 10 classes. Train has 4,500 photos of each class. The test set also has the same number of photos of
  every class.

| label | class |
|---|---|
| 0 | airplane |
| 1 | automobile |
| 2 | bird |
| 3 | cat |
| 4 | deer |
| 5 | dog |
| 6 | frog |
| 7 | horse |
| 8 | ship |
| 9 | truck |

## How to load the files

Row `i` of `train_images.npy` belongs to row `i` of `train.csv`. Row `i` of `test_images.npy` belongs to row `i`
of `test.csv`.

```python
import glob
import numpy as np, pandas as pd

DATA = "/kaggle/input/mock-scrambled-pixels"
def find(name):
    hits = glob.glob(f"{DATA}/**/{name}", recursive=True) or glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return sorted(hits)[0]

train = pd.read_csv(find("train.csv"))          # id, label
test = pd.read_csv(find("test.csv"))            # id
x_train = np.load(find("train_images.npy"))     # shape (45000, 32, 32, 3), dtype uint8
x_test = np.load(find("test_images.npy"))       # shape (10000, 32, 32, 3), dtype uint8
y_train = train.label.values
```

`x_train[i, r, c]` is the colour (red, green, blue) at row `r` and column `c` of scrambled photo `i`.

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id`, `label` | 45,000 | id and class (0 to 9) of every train photo |
| `train_images.npy` | array 45,000 x 32 x 32 x 3, uint8 | 45,000 | the scrambled train photos, same order as `train.csv` |
| `test.csv` | `id` | 10,000 | id of every test photo |
| `test_images.npy` | array 10,000 x 32 x 32 x 3, uint8 | 10,000 | the scrambled test photos, same order as `test.csv` |
| `classes.csv` | `label`, `name` | 10 | class names |
| `sample_submission.csv` | `id`, `label` | 10,000 | a valid submission (every photo gets class 0) |
| `starter.ipynb` | | | loads the data, shows photos, writes `submission.csv` |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/mock-scrambled-pixels/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

Submit a CSV file with a header and one row per test photo:

```
id,label
sp_0a1b2c3d,3
...
```

- `id`: every id of `test.csv`, each exactly once.
- `label`: a whole number from 0 to 9.

The score is the **accuracy**: the fraction of test photos with the right class.

The public leaderboard uses 30% of the test photos. The other 70% (private leaderboard) decide the final ranking.
You choose your final submissions yourself, so do not only trust the public score.

## Competition rules

- Individual work. Do not share code or ideas with other students during the competition.
- No LLM assistants, chatbots or copilots (ChatGPT, Gemini, Claude, Copilot and similar).
- No generative LLMs and no LLM APIs in your solution.
- No external data. In particular, it is **forbidden to download the original photos** (or any unscrambled copy of
  these photos) from the internet. Use only the files of this competition.
- Allowed models: anything you train yourself (scikit-learn, PyTorch, TensorFlow and so on), and ImageNet-pretrained
  CNNs up to the size of ResNet-50 (about 26 million parameters) from torchvision, timm or Hugging Face, for
  example ResNet-18, ResNet-34, ResNet-50, EfficientNet-B0 to B3, MobileNet, DenseNet-121. No vision transformers,
  no CLIP, no models trained on other data than ImageNet.
- Work in Kaggle Notebooks. A GPU is available and the Internet is on (for installing packages and downloading the
  allowed pretrained weights).

## Baseline

`sample_submission.csv` gives class 0 to every photo. Its score is **0.100** on the public leaderboard and
**0.100** on the private leaderboard.

## Hints

1. Start simple. A model that sees a photo as a list of 3,072 numbers (logistic regression, an MLP) does not care
   about the order of the pixels, so the scrambling does not hurt it. That is a fair first score.
2. A CNN is built on the idea that pixels next to each other belong together. Is that still true in these photos?
3. Are all pixel positions equally related? Pick one position and look at how its value changes together with every
   other position, over many photos.
4. The rule is the same for every photo, train and test. What you learn about the rule does not need labels, and it
   works for the test photos too.
5. If you can bring the photos back into a normal order, everything from the CV week (CNNs, data augmentation,
   pretrained models) works again. Look at your result as pictures to check it.
6. The photos are tiny. Pretrained models usually work better when you make the photos bigger first (for example
   to 64 x 64 or more).
