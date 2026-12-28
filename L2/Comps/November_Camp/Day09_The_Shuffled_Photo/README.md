# The Shuffled Photo

**November Camp · Day 9 · Monday, 23 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/cv1-the-shuffled-photo) · [Data files](https://www.kaggle.com/competitions/cv1-the-shuffled-photo/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Every photo was cut into 9 tiles and shuffled. Put every tile back where it belongs.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 18,000 | Accuracy · higher is better |

## Task

Someone cut every photo into 9 square tiles, threw away thin strips between them, and shuffled the tiles. Your job
is to put every tile back where it belongs.

To do that, a model must understand photos: the sky is above the street, a head is above a body, a table edge
continues from one tile to the next. This puzzle is also a famous way to teach a network to see without any human
labels, because the right answer comes for free from the photo itself.

## Data overview

- **2,950 train puzzles** with the answer for every tile, and the **original photos** they were cut from.
- **2,000 test puzzles** without the answer. They come from other photos.

The photos are real, everyday photos: streets, rooms, people, animals, food, sport. Every photo shows the right way
up.

## How a puzzle is made

1. The photo is resized and cut to 192 x 192 pixels.
2. It is split into a 3 x 3 grid of cells, 64 x 64 pixels each. The cells are numbered 0 to 8, row by row:

   | | | |
   |---|---|---|
   | 0 | 1 | 2 |
   | 3 | 4 | 5 |
   | 6 | 7 | 8 |

3. From every cell, a tile of **56 x 56** pixels is cut at a random place inside the cell. So between two
   neighbouring tiles, a strip of 0 to 16 pixels of the photo is missing: the edges do not touch exactly.
4. The 9 tiles are shuffled and placed in a 3 x 3 grid of **slots**, with 4 pixels of grey between them. The puzzle
   image is 176 x 176 pixels. Slots are numbered 0 to 8 in the same way as the cells.

Slot k is at row `k // 3`, column `k % 3`, and its top-left pixel is at `x = (k % 3) * 60`, `y = (k // 3) * 60`.

**Your answer:** for every slot of every test puzzle, the number of the cell (0 to 8) that its tile came from.

The 9 answers of one puzzle always use each cell number exactly once.

## How to load the files

Kaggle may show the zip files as folders of photos or as zip files. This code works for both. The ids of the train
and test puzzles never repeat.

```python
import os, io, glob, zipfile
import numpy as np, pandas as pd
from PIL import Image

DATA = "/kaggle/input/cv1-the-shuffled-photo"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True) or glob.glob(f"/kaggle/input/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))        # id = puzzle_slot, label = cell 0..8
test = pd.read_csv(find("test.csv"))          # id = puzzle_slot
ROOT = os.path.dirname(find("train.csv"))

def photo_loader(folder):
    """load(id) -> PIL image, for train_photos, train_puzzles or test_puzzles."""
    jpgs = glob.glob(f"{ROOT}/**/{folder}/**/J*.jpg", recursive=True) + glob.glob(f"{ROOT}/**/{folder}/J*.jpg", recursive=True)
    if jpgs:                                   # Kaggle unpacked the zip into a folder
        paths = {os.path.basename(p)[:-4]: p for p in jpgs}
        return lambda i: Image.open(paths[i]).convert("RGB")
    z = zipfile.ZipFile(find(f"{folder}.zip")) # the zip file itself
    names = {os.path.basename(n)[:-4]: n for n in z.namelist() if n.endswith(".jpg")}
    return lambda i: Image.open(io.BytesIO(z.read(names[i]))).convert("RGB")

load_train_photo = photo_loader("train_photos")
load_train_puzzle = photo_loader("train_puzzles")
load_test_puzzle = photo_loader("test_puzzles")

TILE, GAP = 56, 4
def tiles_of_puzzle(im):
    a = np.asarray(im)
    return [a[(k // 3) * (TILE + GAP):(k // 3) * (TILE + GAP) + TILE,
              (k % 3) * (TILE + GAP):(k % 3) * (TILE + GAP) + TILE] for k in range(9)]
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, label` | 26,550 | one row per slot of a train puzzle: `J01234_5` is slot 5 of puzzle `J01234`; `label` is its cell |
| `test.csv` | `id` | 18,000 | one row per slot of a test puzzle |
| `sample_submission.csv` | `id, label` | 18,000 | the submission format (every tile stays in its slot) |
| `train_puzzles.zip` | | 2,950 images | `train_puzzles/J01234.jpg`, 176 x 176 shuffled puzzles, 51 MB |
| `train_photos.zip` | | 2,950 images | `train_photos/J01234.jpg`, the original 192 x 192 photo of every train puzzle, 58 MB |
| `test_puzzles.zip` | | 2,000 images | `test_puzzles/J01234.jpg`, 176 x 176 shuffled puzzles, 35 MB |
| `starter.ipynb` | | | loads the data, cuts a puzzle into tiles, writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/cv1-the-shuffled-photo/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every row of `test.csv`. `label` is a whole number
from 0 to 8: the cell the tile in that slot came from.

The score is **accuracy**: the share of tiles that you put back in the right cell. Higher is better. The
leaderboard shows it as a fraction (0.62 means 62% of the tiles).

The public leaderboard uses 30% of the test puzzles (all 9 slots of a puzzle are always in the same part). The
private leaderboard uses the other 70% and decides the final ranking. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other photos or datasets, and no solving test puzzles by hand.
- You **may** make as many new puzzles as you like from the train photos. That is part of the game.
- Allowed pretrained models:
  - ImageNet-pretrained models from torchvision or timm;
  - the image encoders of DINOv2 models (for example `facebook/dinov2-small`) and of CLIP models (for example
    `openai/clip-vit-base-patch32`) from Hugging Face.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: every tile stays in its slot. A tile is in the right place by luck about one
time in nine.

It scores **0.113** on the public leaderboard and **0.107** on the private one.

## Hints

1. Some tiles tell you their row on their own: sky, ceilings, floors, roads. How could a classifier learn "which
   cell is this tile from?", and where do you get the training examples?
2. Some tiles tell you nothing alone, but they fit their neighbour: a line or a colour continues across the gap.
   How can you measure how well two tiles fit side by side, or one above the other?
3. Every puzzle uses each cell exactly once. Predicting each tile alone can give two tiles the same cell. How can
   you choose the best full answer for the 9 tiles together? (There are 9! = 362,880 orders. That is not too many
   for a computer.)
4. Your 2,950 train photos can give you far more than 2,950 puzzles.
5. Check your ideas on train puzzles that your model did not learn from, before you submit.
