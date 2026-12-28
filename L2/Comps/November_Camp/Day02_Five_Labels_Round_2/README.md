# Five Labels: Round 2

**November Camp · Day 2 · Sunday, 15 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/five-labels-round-2) · [Data files](https://www.kaggle.com/competitions/five-labels-round-2/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

This round uses the same data as [Round 1](../Day01_Five_Labels/) and has a separate leaderboard.

Classify satellite images of land into 10 classes with only five labelled images per class and 22,000 unlabeled ones.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 5,000 | Accuracy · higher is better |

## Task

A satellite sends thousands of images of land. Every image shows one of **10 kinds of land**. An expert was asked to label them, but had time for only **5 images per class**. That makes 50 labels for 27,000 images.

Your job: predict the class of each of the 5,000 test images.

The classes are numbered 0 to 9. Their names are not given: look at the labeled images to see what each class shows.

## What you get

- **50 labeled images**, 5 per class.
- **21,950 unlabeled images**.
- **5,000 test images** to classify.

Every image is 64x64 pixels, RGB.

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `labeled.csv` | `id, label` | 50 | the labeled images, 5 per class |
| `unlabeled.csv` | `id` | 21,950 | images without a label |
| `test.csv` | `id` | 5,000 | images to classify |
| `sample_submission.csv` | `id, label` | 5,000 | the submission format (every label is 0) |
| `labeled/`, `unlabeled/`, `test/` | | | the images, one file `<id>.png` each |
| `starter.ipynb` | | | the baseline notebook |

Every image is 64x64 pixels, RGB. The ids are random and all files have the same size, so the file name, the row order and the file size say nothing about the class. The classes are not all the same size.

In a Kaggle notebook the files are under `/kaggle/input/`. The baseline notebook finds the folder by itself.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/five-labels-round-2/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label`: one row per test image, `label` is an integer from 0 to 9.

```
id,label
img_000005,3
img_000007,0
...
```

### Scoring

The score is **accuracy**: the fraction of test images with the correct label, between 0 and 1 (0.77 means 77% correct). Higher is better.

The public leaderboard uses half of the test images, the private leaderboard the other half. Giving every image the same label scores about 0.11.

## Allowed models

Pretrained models, frozen or fine-tuned:

- torchvision ResNet-18 and ResNet-50 with ImageNet weights
- `facebook/dinov2-small`, `facebook/dinov2-base`
- `facebook/dino-vits16`
- `facebook/vit-mae-base`
- `openai/clip-vit-base-patch32`

No other pretrained weights. scikit-learn and numpy are free.

## Competition rules

- No other data. The original dataset and its labels count as other data.
- Labelling the unlabeled or test images by hand is not allowed.
- Using the unlabeled and test images **without labels** is allowed and encouraged: clustering, pseudo-labels, self-supervised training.
- Individual work, one account per student, no LLMs or coding assistants other than the camp assistant.

## Baseline

`starter.ipynb` is included in this folder. A frozen ImageNet ResNet-18 turns each image into 512 numbers, then logistic regression is trained on the 50 labeled images. It scores about **0.69**. It does not use the unlabeled images. Edit only the cell marked **YOUR SOLUTION**.

## Hints

1. 50 labels are too few to train a network: who already knows how to see? The allowed models do not all see the same things.
2. The pretrained models learned from images much larger than 64x64.
3. The unlabeled images are not decoration. When your model is very sure about one of them, has it not just labeled that image for you?
4. A satellite looks straight down. Is a field turned by 90 degrees still the same field?
5. Check how many images each class gets in your predictions. Is one class almost empty, or far too big?
6. With 50 labels you cannot put many aside for validation, and the public leaderboard is only half of the test images. How will you know that a change really helped?

## Data source

EuroSAT, RGB version (Helber, Bischke, Dengel and Borth, 2019): Sentinel-2 satellite images, MIT licence.
