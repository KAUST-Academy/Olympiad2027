# Real or Generated?

**November Camp · Day 12 · Thursday, 26 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/genai-real-or-generated) · [Data files](https://www.kaggle.com/competitions/genai-real-or-generated/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Tell real photos from generated images.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 5,000 | Accuracy · higher is better |

## Task

Image generators can now make pictures that look like real photos. Some of these pictures are used to trick
people. A tool that can tell a real photo from a generated picture is useful for news sites, schools and
social media.

Your job is to build a model that looks at one small colour image and says whether it was **generated** by an
image generator (`1`) or is a **real** photo (`0`).

This is **binary image classification**: one image in, one of two labels out.

## Data overview

- **15,000 train images** with the label.
- **5,000 test images** without the label.

Every image is small: **32 x 32 pixels**, in colour. Every image shows one everyday object or animal, for example a
car, a bird or a ship. The generated images were made to look like the real photos: the same kinds of subjects, the
same size.

Half of the train images are generated and half are real. The test images have the same mix. Real and generated
images show the same subjects in the same numbers. No image appears twice, and no image appears in both train and
test.

All images were saved in exactly the same way: the same size, the same file format (JPEG) and the same JPEG
quality. So the file itself (its format, size or settings) does not tell you the label. You have to look at the
pixels. The ids are random: the number in an id and the order of the rows say nothing about the label.

## How to load the files

Kaggle may show `train_images.zip` and `test_images.zip` as folders of images or as zip files. This code works for
both. `load_image(id)` works for train and test images (the ids never repeat).

```python
import os, io, glob, zipfile
import numpy as np, pandas as pd
from PIL import Image

DATA = "/kaggle/input/genai-real-or-generated"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True) or glob.glob(f"/kaggle/input/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))        # id, label (1 = generated, 0 = real)
test = pd.read_csv(find("test.csv"))          # id

ROOT = os.path.dirname(find("train.csv"))
jpgs = glob.glob(f"{ROOT}/**/R*.jpg", recursive=True)
if jpgs:                                       # Kaggle unpacked the zips into folders
    IMAGE_PATH = {os.path.basename(p)[:-4]: p for p in jpgs}
    def load_image(iid):
        return Image.open(IMAGE_PATH[iid]).convert("RGB")
else:                                          # the zip files themselves
    IMAGE_ZIP = {}
    for z in [zipfile.ZipFile(find("train_images.zip")), zipfile.ZipFile(find("test_images.zip"))]:
        for name in z.namelist():
            if name.endswith(".jpg"):
                IMAGE_ZIP[os.path.basename(name)[:-4]] = (z, name)
    def load_image(iid):
        z, name = IMAGE_ZIP[iid]
        return Image.open(io.BytesIO(z.read(name))).convert("RGB")

row = train.iloc[0]
print(row.id, "is", "generated" if row.label == 1 else "real")
load_image(row.id).resize((128, 128), Image.NEAREST)   # shows the image 4 times larger in a notebook

X_train = np.stack([np.asarray(load_image(i)) for i in train.id])   # shape (15000, 32, 32, 3), values 0-255
X_test = np.stack([np.asarray(load_image(i)) for i in test.id])     # shape (5000, 32, 32, 3)
```

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `id, label` | 15,000 | train images with their label (1 = generated, 0 = real) |
| `test.csv` | `id` | 5,000 | test images, you predict the label |
| `sample_submission.csv` | `id, label` | 5,000 | the submission format (every image gets label 0) |
| `train_images.zip` | | 15,000 images | `train_images/R01234.jpg`, 32 x 32 pixels, 17 MB |
| `test_images.zip` | | 5,000 images | `test_images/R01234.jpg`, 32 x 32 pixels, 6 MB |
| `starter.ipynb` | | | loads the data and writes a valid submission (no model) |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/genai-real-or-generated/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row for every test image. `label` is `1` (generated) or `0`
(real), a whole number. A probability like 0.7 is not accepted: turn it into 0 or 1 first.

The score is **accuracy**: the share of test images with the right label. Higher is better. The leaderboard shows
it as a fraction (0.85 means 85%).

The public leaderboard uses 30% of the test images. The private leaderboard uses the other 70% and decides the
final ranking. Both parts have the same share of generated images. Choose your final submissions yourself.

## Competition rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other images or datasets of any kind, and no labelling of test images by hand.
- Do not make new images with an image generator, and do not use any generator to help you label images.
- Allowed pretrained models:
  - ImageNet-pretrained models from torchvision or timm;
  - the image encoders of DINOv2 models (for example `facebook/dinov2-small`) and of CLIP models (for example
    `openai/clip-vit-base-patch32`) from Hugging Face.
  - Not allowed: models that were already trained to detect generated, fake or edited images.
- You may also train any model from scratch on the given train images.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The baseline is the sample submission: it gives every test image the most common training label. Both labels have
7,500 train images. On a tie we take the smaller label, `0` (real).

It scores **0.5000** on the public leaderboard and **0.5000** on the private one.

## Hints

1. Look at many real and many generated images side by side, 4 or 8 times larger. Can you see a difference?
   Compare the colour histograms of the two groups. Which group is darker? Which has more colour?
2. Start simple. Compute a few numbers for every image (mean colour, contrast, how many pixels are pure black,
   how sharp the edges are) and train a decision tree or a logistic regression on them. How far do you get?
3. A pretrained network turns every image into a vector of features. Keep it frozen and train a logistic regression
   on the features. The network expects larger images, so you have to make the 32 x 32 images bigger first. Does
   the size you choose (64, 112, 224) change the score?
4. The clues are often tiny: texture, noise, very sharp or very smooth edges. A small CNN trained from scratch on the
   32 x 32 images can see these details directly. Try 2 or 3 blocks of convolutions and watch the validation
   accuracy after every epoch.
5. Be careful with augmentation. A mirror image keeps every detail. Blur, strong zoom or heavy colour changes can
   remove exactly the clues you need. Test each augmentation on your validation set.
6. Keep a validation set (part of the train images) and use it to choose your settings. The public leaderboard has
   only 1,500 images, and the private leaderboard decides the ranking.
7. Does averaging the predictions over an image and its mirror image help? Does averaging two different models
   help? Look at the images your model gets wrong. Would you get them right?
