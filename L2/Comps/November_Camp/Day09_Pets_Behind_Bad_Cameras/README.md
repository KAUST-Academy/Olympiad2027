# Pets Behind Bad Cameras

**November Camp · Day 9 · Monday, 23 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/cv1-pets-behind-bad-cameras) · [Data files](https://www.kaggle.com/competitions/cv1-pets-behind-bad-cameras/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Name the breed of a cat or dog from a cheap camera photo. Train on clean photos, get tested on bad ones.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 2,664 | Accuracy · higher is better |

## Task

A pet shelter wants to know the breed of every new cat and dog that arrives. For the shelter's website, the staff
once took good photos of many animals with a good camera, and wrote down the breed of each one.

Now the shelter uses cheap cameras: an old webcam at the door, a phone with a scratched lens, a camera in a dark
room. Their photos are worse. Your job is to build a model that names the breed of a pet from one of these
bad-camera photos.

This is **image classification under distribution shift**: you train on good photos and you are tested on bad ones.

## Data overview

- **4,495 train photos** with the breed. They come from good cameras: they are clean.
- **2,664 test photos** without the breed. They come from the bad cameras.

Every test photo has exactly one problem, at a moderate strength. Examples: noise, blur, bad light. There are
**other kinds of problems as well, and they are not listed here**. Every kind of problem appears about equally
often in the test set. You do **not** get any labelled bad-camera photos: no photo with a breed label has a
problem. Think about how to prepare your model for photos you cannot see in training.

Every photo shows one cat or one dog. The short side of every photo is 224 pixels (JPEG). No animal photo appears
in both train and test. The ids are random: the number in an id and the order of the rows say nothing about the
breed.

## The 37 breeds

`classes.csv` gives the number (`label`, 0 to 36) and the name (`breed`) of every breed.

- 12 cat breeds: Abyssinian, Bengal, Birman, Bombay, British Shorthair, Egyptian Mau, Maine Coon, Persian,
  Ragdoll, Russian Blue, Siamese, Sphynx.
- 25 dog breeds: American Bulldog, American Pit Bull Terrier, Basset Hound, Beagle, Boxer, Chihuahua,
  English Cocker Spaniel, English Setter, German Shorthaired, Great Pyrenees, Havanese, Japanese Chin, Keeshond,
  Leonberger, Miniature Pinscher, Newfoundland, Pomeranian, Pug, Saint Bernard, Samoyed, Scottish Terrier,
  Shiba Inu, Staffordshire Bull Terrier, Wheaten Terrier, Yorkshire Terrier.

The training set has 112 to 122 photos of every breed. The test set has 72 photos of every breed.

## How to load the files

Kaggle may show `train_photos.zip` and `test_photos.zip` as folders of photos or as zip files. This code works
for both. `load_photo(id)` works for train and test photos (the ids never repeat).

```python
import os, io, glob, zipfile
import pandas as pd
from PIL import Image

DATA = "/kaggle/input/cv1-pets-behind-bad-cameras"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))        # id, label
test = pd.read_csv(find("test.csv"))          # id
classes = pd.read_csv(find("classes.csv"))    # label, breed

jpgs = glob.glob(f"{DATA}/**/P*.jpg", recursive=True)
if jpgs:                                       # Kaggle unpacked the zips into folders
    PHOTO_PATH = {os.path.basename(p)[:-4]: p for p in jpgs}
    def load_photo(pid):
        return Image.open(PHOTO_PATH[pid]).convert("RGB")
else:                                          # the zip files themselves
    PHOTO_ZIP = {}
    for z in [zipfile.ZipFile(find("train_photos.zip")), zipfile.ZipFile(find("test_photos.zip"))]:
        for name in z.namelist():
            if name.endswith(".jpg"):
                PHOTO_ZIP[os.path.basename(name)[:-4]] = (z, name)
    def load_photo(pid):
        z, name = PHOTO_ZIP[pid]
        return Image.open(io.BytesIO(z.read(name))).convert("RGB")

row = train.iloc[0]
print(row.id, "is a", classes.breed[row.label])
load_photo(row.id)                             # shows the photo in a notebook
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, label` | 4,495 | train photos with their breed number |
| `test.csv` | `id` | 2,664 | test photos, you predict the breed number |
| `classes.csv` | `label, breed` | 37 | the breed name of every number |
| `sample_submission.csv` | `id, label` | 2,664 | the submission format (every photo gets label 0) |
| `train_photos.zip` | | 4,495 photos | `train_photos/P01234.jpg`, clean photos, 99 MB |
| `test_photos.zip` | | 2,664 photos | `test_photos/P01234.jpg`, bad-camera photos, 55 MB |
| `starter.ipynb` | | | loads the data and writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/cv1-pets-behind-bad-cameras/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every test photo. `label` is a whole number from
0 to 36 (see `classes.csv`), not the breed name.

The score is **accuracy**: the share of test photos with the right breed. Higher is better. The leaderboard shows
it as a fraction (0.62 means 62%).

The public leaderboard uses 30% of the test photos. The private leaderboard uses the other 70% and decides the
final ranking. Both parts have the same mix of breeds and the same mix of camera problems. Choose your final
submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other photos or datasets of any kind, and no labelling of test photos by hand.
- Allowed pretrained models:
  - ImageNet-pretrained models from torchvision or timm;
  - the image encoders of DINOv2 models (for example `facebook/dinov2-small`, `facebook/dinov2-base`) and of CLIP
    models (for example `openai/clip-vit-base-patch32`) from Hugging Face.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: it gives every test photo the most common training class. Every breed has
about the same number of train photos; the most common is label 0 (Abyssinian, 122 photos, tied with other breeds,
the tie goes to the smallest label).

It scores **0.0275** on the public leaderboard and **0.0268** on the private one.

## Hints

1. Your validation photos are clean; the test photos are not. How can you make your validation photos look more
   like the test photos, so that your validation score tells you something about the leaderboard?
2. Which augmentations turn a good photo into a bad-camera photo? Which problems could a cheap camera have that
   you cannot see in the train photos?
3. A pretrained network already knows a lot about cats and dogs. Is it better to keep it frozen and train only a
   small classifier on its features, or to fine-tune the whole network? Which one is faster to try?
4. Two pretrained networks can score the same on clean photos and very differently on bad photos. How can you
   find out which one is more robust before you submit?
5. Does averaging the predictions over a photo and its mirror image (or other copies) help?
6. Look at the test photos your model gets wrong. Grad-CAM shows where the network looks. Does it look at the
   animal, or at the noise?
