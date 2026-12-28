# Patchwork Planet

**November Camp · Day 7 · Saturday, 21 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/exam-d1-patchwork-planet) · [Data files](https://www.kaggle.com/competitions/exam-d1-patchwork-planet/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

New satellite scenes stitched from many pieces of land. Label every block of every scene with its land-cover class.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,label` | 345,600 | Accuracy · higher is better |

## Task

A satellite flies over a strange planet. Its land is a patchwork: forests next to fields, towns next to lakes,
with wiggly borders between them. The mapping team wants a land-cover map. For **every pixel** of every image
they want to know what kind of land it shows.

This is **semantic segmentation**: not one label per image, but one label per pixel.

Every image is 96 x 96 pixels and has 3 to 8 regions. Each region shows one kind of land. The scenes were made
for this exam by stitching together pieces of real satellite photos (about 10 m per pixel), so you will not find
them anywhere else.

## The 7 classes

| id | name | what it looks like |
|---|---|---|
| 0 | `natural_vegetation` | forest (dark green, fine bumpy texture) or wild herb land (patchy green and brown, no straight lines) |
| 1 | `annual_crop` | fields that are sown every year: flat fields with straight edges, often stripes; green, yellow or brown |
| 2 | `permanent_crop` | orchards and vineyards: rows of trees or vines, fine regular stripes or dots |
| 3 | `pasture` | grass land for animals: smooth, even green, little structure |
| 4 | `built_up` | houses, streets, factories and big roofs: grey, white and red-brown, many small sharp edges |
| 5 | `highway` | a wide grey road that crosses fields or green land |
| 6 | `water` | lakes and sea (dark, smooth, blue or almost black) or a river (a dark band through green land) |

Some classes look alike. Annual crop, permanent crop and pasture are all green or brown fields.
A highway and a river are both a line through green land. Colour alone is not enough.

Not every part of a region shows its typical thing. A highway region can be so small that it holds only the
fields next to the road. Such pixels still have the label `highway`.

`classes.csv` has the ids and names. Its column `made_from` names the classes of the photo collection the pieces
were cut from. You may not use that collection (see the rules).

## Data overview

- `train.npz`: 2,400 training images with their full masks.
- `test.npz`: 600 test images without masks.

```python
import numpy as np
train = np.load("train.npz")
X_train, M_train = train["images"], train["masks"]   # (2400, 96, 96, 3) uint8, (2400, 96, 96) uint8
test = np.load("test.npz")
X_test, test_ids = test["images"], test["ids"]       # (600, 96, 96, 3) uint8, 600 names like "T0123"
print(M_train[0, :5, :5])                            # class id (0-6) of the top-left pixels of image 0
```

`M_train[i, y, x]` is the class of pixel `(y, x)` of training image `i`. `y` is the row (0 is the top),
`x` the column (0 is the left).

## Blocks and ids

You do not submit 96 x 96 labels per image. Each test image is cut into **blocks of 4 x 4 pixels**, which gives a
grid of **24 x 24 blocks**. You submit one label per block.

- The block in row `r` and column `c` (both 0 to 23, counted from the top left) covers the pixels
  `y = 4r ... 4r+3` and `x = 4c ... 4c+3`.
- Its id is the image name, the row and the column: `T0123_r05_c17` is row 5, column 17 of image `T0123`.
  Row and column always have two digits.
- **The true label of a block is the most common class among its 16 pixels in the true mask. If two classes have
  the same count (for example 8 and 8), the class with the smaller id wins.**

This turns a predicted mask into the submission rows (the same code is in the baseline notebook):

```python
def mask_to_blocks(masks):                 # (N, 96, 96) pixel classes -> (N, 24, 24) block labels
    n = len(masks)
    counts = np.stack([(masks == c).reshape(n, 24, 4, 24, 4).sum(axis=(2, 4)) for c in range(7)], -1)
    return counts.argmax(axis=-1)          # argmax takes the first largest count = the smaller class id

def blocks_to_rows(blocks, ids):           # (N, 24, 24) block labels -> submission table
    rows = [f"{t}_r{r:02d}_c{c:02d}" for t in ids for r in range(24) for c in range(24)]
    return pd.DataFrame({"id": rows, "label": np.asarray(blocks).reshape(-1).astype(int)})
```

You can also predict the block labels directly, without a full mask. Only the block labels are scored.

## Files

| file | size | what it is |
|---|---|---|
| `train.npz` | 56 MB | `images` (2400, 96, 96, 3) uint8, `masks` (2400, 96, 96) uint8 |
| `test.npz` | 14 MB | `images` (600, 96, 96, 3) uint8, `ids` (600,) the image names `T0000` ... `T0599` |
| `classes.csv` | 1 KB | `class_id, name, made_from` |
| `sample_submission.csv` | 5.5 MB | 345,600 rows `id, label`: every block gets class 3 (`pasture`), the most common block class in training |
| `starter.ipynb` | | the starting notebook |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/exam-d1-patchwork-planet/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, label` and one row per block of every test image:
600 images x 576 blocks = 345,600 rows. `label` is a whole number from 0 to 6.

The score is the **accuracy** over all blocks: the share of blocks whose label is right. 1.0 is perfect.
The 7 classes cover about the same area, so no class is much bigger than the others.
The sample submission scores 0.1418 on the public leaderboard and 0.1326 on the private one.

The public leaderboard uses 30% of the test images (all blocks of those images). The other 70% make the private
leaderboard, and the private leaderboard decides the ranking. Choose your final submissions yourself.

## Exam rules

- Individual work. No talking to other students.
- No LLM assistants, chatbots or code copilots.
- No external data: no other datasets of any kind. Use only the files of this competition.
- Allowed pretrained models: ImageNet-pretrained models from torchvision or timm, and DINOv2 from Hugging Face.
- Allowed libraries: numpy, pandas, scikit-learn, PyTorch, torchvision, timm, segmentation-models-pytorch,
  opencv, scikit-image.
- Work in Kaggle Notebooks. A GPU (T4 or P100) is available.

## Baseline

`starter.ipynb` looks at one pixel at a time. It describes a pixel by its colour (R, G, B) and the mean colour of
the 7 x 7 window around it. A random forest learns the class from 100,000 random training pixels. It predicts
every test pixel, and each block takes the majority of its 16 pixels. It runs in under a minute on a CPU.

It scores **0.5039** on the public leaderboard and **0.4914** on the private one (accuracy).

Edit the cell marked **YOUR SOLUTION**. It must produce `test_blocks`, an array of shape (600, 24, 24).

## Hints

1. Two classes have almost the same colour. What else differs between them? How big must a window be to see it?
2. The baseline decides every pixel from its colour and a tiny window around it. Neighbouring pixels almost always
   have the same class. Which kind of model looks at a large neighbourhood?
3. Your network outputs one label (or one score per class) per pixel. How do you turn that into one label per
   block? Is a majority of 16 labels the same as the best class of the 16 averaged scores?
4. Every region has one class. If most blocks of a region say `pasture` and a few say `annual_crop`, which answer is
   more likely right for those few? Can you clean up a predicted map after the model has made it?
5. The training images are few. What augmentations keep a satellite image a valid satellite image? Is "up" special
   in a photo taken from above?
6. There is no answer key for the test images. How do you measure your progress without the leaderboard?
