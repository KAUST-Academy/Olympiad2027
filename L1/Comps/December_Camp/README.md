# Day 54 Competition: Air Watch

**Saturday 26 December 2026, 16:20 to 18:20 (Riyadh time). 2 hours.** The camp's final exam runs before it.

**Join on Kaggle:** https://www.kaggle.com/t/f8d8c4c2a0f54ae7a79533bd98c0b5be (invitation link; sign in with the Kaggle account your instructor linked to your student id, then click Join).

**Competition page:** https://www.kaggle.com/competitions/ai-olympiad-l1-2027-air-watch

A lab room is watched by three instruments at once. Two **gas sensors** give one number each: `MQ8` and `MQ5`. A **thermal camera** takes a picture in which colour shows temperature. And for every picture there is a **caption**: a few sentences in English that describe what the thermal picture shows.

At every moment the room was in one of four situations: `NoGas` (clean air), `Perfume`, `Smoke`, or `Mixture` (perfume and smoke together).

**Your task:** for every row of `test.csv`, predict the situation, and beat the starter solution.

## Timeline

| What | Riyadh time (UTC+3) | UTC |
|---|---|---|
| Competition opens, starter notebook and data published | Sat 26 Dec, 16:20 | Sat 26 Dec, 13:20 |
| Competition closes, private leaderboard revealed, notebooks handed in | Sat 26 Dec, 18:20 | Sat 26 Dec, 15:20 |

The clock starts at 16:20 for everybody.

## Files

| File | What it is |
|---|---|
| `train.csv` | 4,320 labelled moments: `MQ8`, `MQ5`, `Caption`, `image_path_uuid` (the image's file name) and `Gas` (the situation) |
| `test.csv` | 1,440 moments with the same columns except `Gas`; the row number (0 to 1439) is the `index` of your submission |
| `images/` | the thermal images of both files, PNG, 224 by 224 pixels |
| `sample_submission.csv` | the exact shape of the file you upload: `index`, `Gas` (`NoGas` for every row) |

The starter downloads the files from the public Kaggle dataset `sattamjaltwaim/air-watch` with `kagglehub`; on Colab it needs no Kaggle key. The same files are on the competition's Data tab.

## The starter notebook

[`starter.ipynb`](starter.ipynb) runs from top to bottom as it is. Choose a GPU on Colab first (Runtime > Change runtime type > T4 GPU): the training takes a few minutes there.

1. **Setup:** installs the checkpoint library, opens your session (replace `PASTE-YOUR-ID` with your own student id), downloads the data.
2. **Loading the data** and a first look at each table.
3. **The baseline model:** a pretrained ResNet-50 trained on the **images only**, with its `Dataset`, `DataLoader`, 5 stratified folds (only fold 0 is trained, three epochs) and the validation F1.
4. **Predicting the test rows**, writing `submission.csv`, and `ck.submit`. Its score is the **baseline**: your points count from it upward.
5. **Your own cells**, then **Finish:** `ck.finish()` hands in your notebook.

Run `ck.submit("submission.csv")` on every file you upload to Kaggle: it checks the file's format and records it.

## Evaluation

The score is **macro F1**: the F1 score of each of the four situations, then their plain average.

- The **public leaderboard** scores 40% of the test rows and is visible during the competition.
- The **private leaderboard** scores the other 60%. It appears at 18:20 and gives the final ranking.
- The validation fold in the notebook gives you a score of your own before you spend a submission.

## Submission format

A CSV file with the header `index,Gas` and exactly one row for every row of `test.csv` (1,440 rows). `Gas` is one of `Mixture`, `NoGas`, `Perfume`, `Smoke`, written exactly like this.

```
index,Gas
0,NoGas
1,Smoke
```

## Rules

1. **Solo only**, one Kaggle account per student, linked to your student id.
2. **20 submissions.**
3. **Your own work, without help:** nobody helps you with the code, and AI assistants (chatbots, Gemini in Colab, Copilot) are off for the whole competition.
4. **Allowed libraries and models:** NumPy, pandas, scikit-learn, matplotlib, Pillow, PyTorch, torchvision, timm and transformers. Pretrained models: the starter's ResNet-50 and the CLIP models the course used. No other pretrained model.
5. **No other data**, and do not search for where the task or the data come from.
6. **Your final notebook** must run from top to bottom in under 30 minutes and write the file you choose as your final submission (**Use for Final Score** on Kaggle, before 18:20).
7. **Hand in your notebook** with `ck.finish()` before 18:20. A score without a notebook does not count.
8. **Final ranking:** the private leaderboard.

## Licence

Adapted from a national AI olympiad task, for teaching only.
