# Ask the Picture

**November Camp · Day 8 · Sunday, 22 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/exam-d2-ask-the-picture) · [Data files](https://www.kaggle.com/competitions/exam-d2-ask-the-picture/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Real photos and questions about them. Combine what you see with what is asked, and pick the right answer.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,answer_id` | 2,885 | Accuracy · higher is better |

## Task

A team builds a helper app for people who cannot see well. You take a photo, you ask a short question about it,
and the app answers. "Is the dog sleeping?" "What colour is the bus?" "How many people are there?"

The team collected real everyday photos. For each photo, people wrote questions and answered them. Your job is
to build the brain of the app: read a question, look at the photo, and pick the right answer.

This is **visual question answering**. The question alone is not enough, and the photo alone is not enough.
You need both.

## What an item looks like

Each row is one question about one photo. Three rows from the training set:

| question_id | photo_id | question | answer_id | answer (from `answers.csv`) |
|---|---|---|---|---|
| Q19215 | P3659 | How many vehicles are in the scene? | 2 | 2 |
| Q41665 | P7573 | What color are the girl's pants? | 6 | black |
| Q32219 | P1878 | What covers the ground? | 57 | snow |

Open `photos/P3659.jpg` to see the photo of the first question.

## How the answers were chosen

Ten people answered every question. The answer you must predict is the one that most of them gave.

Only questions with a clear answer were kept: yes/no questions, "how many" questions, colour questions, and
simple "what ..." questions about objects, animals, sports, rooms and what people do or hold. Questions about
opinions, time, places, brands, names or written text were removed.

Then only the **65 most common answers** were kept. They are in `answers.csv`. Every question has exactly one
of these answers. You answer with its `answer_id` (a whole number from 0 to 64), not with the text.

The answers are: no and yes; 10 numbers (0 to 8 and 10; 9 was too rare); 14 colours (white, black, red, blue,
brown, green, yellow, gray, orange, pink, silver, tan, purple, "black and white"); and 39 other answers such as
frisbee, pizza, tennis, bathroom, giraffe, skiing, walking, living room. See `answers.csv` for the full list.

The test set has about the same mix of question types as the training set. About one third of the questions are
yes/no questions, and half of those have the answer "yes".

## Data overview

- `train.csv`: 5,138 questions about 4,456 photos, with the answer.
- `test.csv`: 2,885 questions about 2,501 other photos, without the answer.
- `photos.zip`: all 6,957 photos (`photos/P0123.jpg`). The short side of every photo is 224 pixels.

A photo has 1 to a few questions. **No photo appears in both train and test.**
The ids are random. The number in an id, the row order and the file order say nothing about the answer.

## How to load the files

Kaggle may show `photos.zip` as a folder of photos or as a zip file. This code works for both:

```python
import glob, io, os, zipfile
import pandas as pd
from PIL import Image

DATA = "/kaggle/input/exam-d2-ask-the-picture"
find = lambda name: sorted(glob.glob(f"{DATA}/**/{name}", recursive=True))[0]
train = pd.read_csv(find("train.csv"))              # question_id, photo_id, question, answer_id
test = pd.read_csv(find("test.csv"))                # question_id, photo_id, question
answers = pd.read_csv(find("answers.csv"), keep_default_na=False)   # answer_id, answer

jpgs = glob.glob(f"{DATA}/**/P*.jpg", recursive=True)
if jpgs:                                            # Kaggle unpacked the zip into a folder
    PHOTO_PATH = {os.path.basename(p)[:-4]: p for p in jpgs}
    def load_photo(photo_id):
        return Image.open(PHOTO_PATH[photo_id]).convert("RGB")
else:                                               # the zip file itself
    ZIP = zipfile.ZipFile(find("photos.zip"))
    def load_photo(photo_id):
        return Image.open(io.BytesIO(ZIP.read(f"photos/{photo_id}.jpg"))).convert("RGB")

row = train.iloc[0]
print(row.question, "->", answers.answer[row.answer_id])
load_photo(row.photo_id)                            # shows the photo in a notebook
```

`keep_default_na=False` matters: without it, pandas would not read some answers as plain text.

## Files

| file | columns | rows | what it is |
|---|---|---|---|
| `train.csv` | `question_id, photo_id, question, answer_id` | 5,138 | training questions with the answer |
| `test.csv` | `question_id, photo_id, question` | 2,885 | test questions, you predict the answer |
| `answers.csv` | `answer_id, answer` | 65 | the fixed answer list, the most common training answers first |
| `sample_submission.csv` | `id, answer_id` | 2,885 | the submission format |
| `photos.zip` | | 6,957 photos | `photos/P0123.jpg`, JPEG, short side 224 pixels, 164 MB |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/exam-d2-ask-the-picture/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

`submission.csv` with the columns `id, answer_id` and one row per test question. `id` is the `question_id`
of `test.csv`. `answer_id` is a whole number from 0 to 64.

The score is **accuracy**: the share of test questions with the right answer. Higher is better. The leaderboard
shows it as a fraction (0.62 means 62%).

The public leaderboard uses the questions of 30% of the test photos. The private leaderboard uses the other 70%
and decides the final ranking. All questions of one photo are on the same side. Choose your final submissions
yourself.

## Exam rules

- Individual work. No help from other people.
- No LLM assistants, chatbots or code copilots (ChatGPT, Gemini, Copilot, Claude and the like).
- No external data: no other datasets of any kind, and no answering of test questions by hand.
- Allowed pretrained models:
  - ImageNet-pretrained models from torchvision or timm;
  - CLIP models from OpenAI on Hugging Face: `openai/clip-vit-base-patch32`, `openai/clip-vit-base-patch16`,
    `openai/clip-vit-large-patch14`;
  - text encoders: `bert-base-uncased`, `distilbert-base-uncased`, `sentence-transformers/all-MiniLM-L6-v2`.
- Not allowed: any model trained for visual question answering or image captioning (for example BLIP, BLIP-2,
  ViLT, GIT, LLaVA, PaliGemma, Florence, Qwen-VL), and any large language model.
- Allowed libraries: numpy, pandas, scikit-learn, PyTorch, torchvision, timm, transformers, sentence-transformers,
  pillow, opencv.
- Work in Kaggle Notebooks. A GPU is available. Internet is on, so you can download the allowed models.

## Baseline

The starter notebook loads the data and writes a submission file in the right format. Its answer is the baseline, the sample submission: it gives every question the most common
training answer, "no" (`answer_id` 0). "no" and "yes" both appear 858 times in training; the tie went to "no".

It scores **0.1647** on the public leaderboard and **0.1686** on the private one.

## Hints

1. How well can you do from the question alone, without the photo? What does that tell you?
2. How well can you do from the photo alone, without the question? Why is that so low?
3. Your image model and your text model each give you a vector. How can you combine two vectors into one?
4. Some answers can only be right for some questions. "How many dogs?" is never answered "blue". Can you use that?
5. There is no answer key for the test questions. How do you measure your progress without the leaderboard?
   If you split the training set, should you split by question or by photo?
