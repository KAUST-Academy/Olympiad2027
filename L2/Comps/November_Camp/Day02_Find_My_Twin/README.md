# Find My Twin

**November Camp · Day 2 · Sunday, 15 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/find-my-twin) · [Data files](https://www.kaggle.com/competitions/find-my-twin/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Every photo was turned into two different views. For each query view, find its twin among 2,500 gallery views.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,gallery_id` | 2,500 | Accuracy · higher is better |

## Task

In contrastive learning, two different **views** of the same photo should get nearly the same embedding, and views of different photos should not. Today you use that idea directly.

Every photo was turned into **two views**. Each view is a random crop of the photo, sometimes flipped, with changed colours, sometimes grey or blurred. One view went to the **query** set and the other to the **gallery** set. Then the gallery was shuffled.

Your job: for each of the 2,500 query images, find its twin among the 2,500 gallery images.

- The two views of a photo can show different parts of it.
- Every gallery image is the twin of **exactly one** query.
- 1,500 extra pairs **with** the answer are given (`dev`), to test your ideas and to train on if you like.

All images are 96x96 pixels.

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `dev_pairs.csv` | `id, gallery_id` | 1,500 | practice pairs **with** the answer |
| `dev/query/`, `dev/gallery/` | | 1,500 each | the practice images, `<id>.jpg` |
| `test_queries.csv` | `id` | 2,500 | the queries to solve |
| `test_gallery.csv` | `gallery_id` | 2,500 | the gallery images to choose from |
| `test/query/`, `test/gallery/` | | 2,500 each | the test images, `<id>.jpg` |
| `sample_submission.csv` | `id, gallery_id` | 2,500 | the submission format |
| `starter.ipynb` | | | the baseline notebook |

Every image is 96x96 pixels, RGB. The names are random: the number in a name says nothing about the twin. The dev gallery and the test gallery are separate.

In a Kaggle notebook the files are under `/kaggle/input/`. The baseline notebook finds the folder by itself.

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/find-my-twin/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, gallery_id`: one row per test query, `gallery_id` is the name of the gallery image you chose.

```
id,gallery_id
q_0000,g_1207
q_0001,g_0033
...
```

### Scoring

The score is **accuracy**: the fraction of queries matched to their true twin, between 0 and 1. Higher is better. Guessing gives about 0.0004.

The public leaderboard uses half of the queries, the private leaderboard the other half.

## Allowed models

Pretrained models, frozen or fine-tuned:

- torchvision ResNet-18 and ResNet-50 with ImageNet weights
- `facebook/dinov2-small`, `facebook/dinov2-base`
- `facebook/dino-vits16`
- `facebook/vit-mae-base`
- `openai/clip-vit-base-patch32`

No other pretrained weights. numpy, scipy and scikit-learn are free.

## Competition rules

- No other data.
- Matching images by hand is not allowed.
- Using the test images **without answers** is allowed (for example to adapt your model or your embeddings).
- Individual work, one account per student, no LLMs or coding assistants other than the camp assistant.

## Baseline

`starter.ipynb` is included in this folder. A frozen ImageNet ResNet-18 turns each image into 512 numbers, and each query takes the gallery image with the highest cosine similarity. It scores about **0.44**. Edit only the cell marked **YOUR SOLUTION**.

## Hints

1. The allowed models were trained in different ways. Which of them were trained to give two views of one photo the same embedding?
2. The models learned from images much larger than 96x96.
3. In the baseline, several queries choose the same gallery image. Can that be right?
4. The dev pairs are positive pairs with answers. Contrastive loss needs exactly that.
5. A model that was trained to tell classes apart may think two different photos of the same kind of object are twins. What makes one photo different from another photo of the same thing?
6. Check your idea on the dev pairs before you submit.
