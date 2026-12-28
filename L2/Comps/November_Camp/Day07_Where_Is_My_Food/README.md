# Where Is My Food?

**November Camp · Day 7 · Saturday, 21 November 2026**

[Competition on Kaggle](https://www.kaggle.com/competitions/exam-d1-delivery-time) · [Data files](https://www.kaggle.com/competitions/exam-d1-delivery-time/data) · [Starter notebook](starter.ipynb) · [Sample submission](sample_submission.csv)

Predict how many minutes a food delivery in Riyadh will take, from the order, the restaurant, the courier and the weather.

| Submission | Rows | Scoring |
|---|---:|---|
| `id,minutes` | 18,906 | Mean absolute error · lower is better |

## Task

You order dinner in Riyadh. The app says "35 minutes". The food comes after 55. You are hungry and angry.

A food delivery app wants to give every customer an honest time. It has the history of its past orders:
where the restaurant is, where the customer is, what was ordered, who delivered it, the weather, and how long
the delivery took.

Your job: for each order in the test set, predict the **delivery time in minutes**, from the moment the order is
placed until the food is at the door.

The orders are made up by a computer program that copies how deliveries work in a real city. Nobody can look the
answers up. But the program follows the same logic as real life: kitchens, couriers, traffic, distance and weather.

## The columns

| column | what it means |
|---|---|
| `id` | the order id, for example `O000123`. The number is random and says nothing about the order. |
| `order_time` | when the order was placed, local Riyadh time, as text `YYYY-MM-DD HH:MM` |
| `restaurant_id` | the restaurant, for example `R0042` (420 restaurants) |
| `cuisine` | the kind of food: `burger`, `shawarma`, `pizza`, `kabsa`, `sushi`, `indian`, `coffee_dessert`, `healthy` |
| `restaurant_lat`, `restaurant_lon` | where the restaurant is (latitude and longitude, in degrees) |
| `customer_lat`, `customer_lon` | where the food goes (latitude and longitude, in degrees) |
| `n_items` | the number of items in the order |
| `order_value_sar` | the price of the order in Saudi riyals, after any discount |
| `promo` | 1 if the customer used a discount code, else 0 |
| `payment` | `card` or `cash` |
| `courier_id` | the courier who delivered the order, for example `C0310` |
| `vehicle` | the courier's vehicle: `car` or `motorbike` |
| `courier_experience_months` | how many full months the courier had worked for the app when the order was placed. Empty when the app has no record yet. |
| `temperature_c` | the temperature in degrees Celsius at the hour of the order |
| `sandstorm` | 1 if there was a sandstorm warning that day, else 0 |
| `ramadan` | 1 if the day is in Ramadan, else 0 |
| `minutes` | **the answer** (train only): the delivery time in minutes, with one decimal |

What is **not** given:

- The distance between the restaurant and the customer, and the route. You only have the coordinates.
- The hour and the day of the week as separate columns. They are inside `order_time`.
- The traffic, and how busy the restaurant and the couriers were at that moment.
- How fast each kitchen and each courier is.
- `minutes` for the test orders.

Train and test are not from the same time. The train orders are from 1 March to 30 November 2025. The test orders
are later: from 1 December 2025 to 31 March 2026. Some restaurants opened in December 2025, so they appear in the
test set but never in the train set.

## Worked example

```
id       order_time        restaurant_id cuisine  restaurant_lat restaurant_lon customer_lat customer_lon n_items order_value_sar promo payment courier_id vehicle   courier_experience_months temperature_c sandstorm ramadan minutes
O900417  2025-06-12 13:40  R0103         pizza    24.71210       46.67455       24.74870     46.69102     3       98.40           0     card    C0215      car       14.0                      44.0          0         0       52.3
O900418  2025-03-15 18:05  R0277         kabsa    24.80315       46.62190       24.79650     46.63330     2       91.00           0     cash    C0512      motorbike                           29.0          0         1       41.8
O900419  2025-10-03 02:10  R0019         shawarma 24.64002       46.71020       24.65110     46.70470     1       16.50           1     card    C0088      motorbike 5.0                       30.0          0         0       21.6
```

The second courier has no experience value: the app had no record of this courier yet.

## Files

| file | rows | what it is |
|---|---|---|
| `train.csv` | 42,928 | past orders with the answer `minutes` (19 columns) |
| `test.csv` | 18,906 | later orders without `minutes` (18 columns) |
| `sample_submission.csv` | 18,906 | the submission format: `id, minutes` (every value is the train mean) |
| `starter.ipynb` | | the starting notebook |

## Getting started

Open [`starter.ipynb`](starter.ipynb) in a Kaggle notebook with the [competition data](https://www.kaggle.com/competitions/exam-d1-delivery-time/data) attached. Run the cells in order. Check the IDs and column names in `submission.csv` against [`sample_submission.csv`](sample_submission.csv).

## Submission and evaluation

Upload `submission.csv` with the columns `id, minutes` and one row for every order of `test.csv`:

```
id,minutes
O000004,41.5
O000006,23.0
```

The score is the **mean absolute error (MAE) in minutes**:

    MAE = mean of | your minutes - true minutes |

Lower is better. An MAE of 5 means your predictions are wrong by 5 minutes on average.
Every minute of error counts the same, on a quick order and on a very late one.

The public leaderboard uses 30% of the test orders. The other 70% are the private leaderboard. Only the private
leaderboard decides the ranking. You see it after the end.

## Exam rules

- Individual work. Do not talk to anyone about the task during the exam.
- No LLM assistants or chatbots (ChatGPT, Gemini, Copilot, Claude and the like). No code completion by AI.
- No external data. Everything you need is in the files.
- Allowed libraries: numpy, pandas, scipy, scikit-learn, xgboost, lightgbm, catboost, PyTorch.
- Work in a Kaggle Notebook. A GPU is available, but a CPU is enough for this task.

## Baseline

`starter.ipynb` drops `id` and `order_time`, turns every text column into an integer code and trains
scikit-learn's `HistGradientBoostingRegressor` with its default settings. It runs in a few seconds on a CPU.
When run on Kaggle it scores **7.425** on the public leaderboard and **7.536** on the private leaderboard
(MAE in minutes). Other library versions give slightly different numbers. Predicting the train mean for every order scores 12.18 / 12.29.

Edit the cell marked **YOUR SOLUTION**.

## Hints

1. Two columns are the coordinates of the restaurant, two are the coordinates of the customer.
   What do the four of them really tell you together?
2. `order_time` is only text for the baseline. What is hidden in it? When are the roads of Riyadh full,
   when does everybody order food, and what changes in Ramadan?
3. Some restaurants in the test set are new. What can you still say about a restaurant you have never seen?
4. A restaurant id has hundreds of values. How can you turn it into one useful number, without letting a row
   see its own answer?
5. Is an empty `courier_experience_months` just a gap to fill, or does it tell you something?
6. Your cross-validation score looks better than the leaderboard. Why might that be?
   How can you make your validation look more like the test?
7. The score counts every minute of error the same. Does the loss your model trains on do the same?
