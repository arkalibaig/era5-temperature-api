# Karakoram Next-Day Temperature Model

Predicts tomorrow's mean temperature at a station in Gilgit-Baltistan from today's weather readings. It's built on my own Karakoram ERA5 climate dataset (35 years of daily data, 5 stations).

The result is a small but real gain over the lazy guess of "tomorrow will be the same as today". On years the model never saw, it's off by 1.72°C on average, against 1.78°C for the lazy guess. This is a learning project, not a forecasting tool. The Limits section explains why.

## The data

Daily, bias-corrected weather data from 1990 to 2024 for five stations: Chilas, Gilgit, Hunza, Khunjerab and Skardu. Each row is one station on one day, with temperatures, precipitation, wind, radiation, cloud cover and a weather code. I published the dataset on Kaggle and Zenodo: [dataset link here].

## The problem

Given today's readings at a station, predict tomorrow's mean temperature (`temperature_2m_mean`). The target is made by shifting that column back one day, separately for each station, so the last day of one station never leaks into the next.

## A problem I found in the data

While cleaning, I found 265 rows with a negative `sunshine_duration`, which is physically impossible. All 265 are from before 2016, and none are from after. That pattern points to my bias correction pushing near-zero values below zero, though I haven't proven that. I set those values to 0 for this project. The published dataset still has them, and I plan to fix the correction and release a new version.

Sunshine duration turned out not to matter for the model anyway (see below), so it isn't in the final feature set.

## How I split and tested

Weather is a time series, so a random split would let the model see days right next to the ones it's tested on. I split by date instead:

| Set | Years | Rows | Used for |
|---|---|---|---|
| Train | 1990 to 2018 | 52,960 | fitting the model |
| Validation | 2019 to 2021 | 5,480 | comparing ideas and settings |
| Test | 2022 to 2024 | 5,475 | final score |

All choices were made on validation. The test set was only used for final scores. I did look at it twice, once for a random forest and once for the gradient boosting model, and I picked boosting using validation scores, not test scores.

## What I tried

The metric is RMSE in °C (roughly the typical miss, with big misses counting extra). Lower is better.

| Step | Validation RMSE |
|---|---|
| Baseline: tomorrow = today | 1.735 |
| Random forest predicting temperature directly | 1.768 |
| Random forest predicting the change from today | 1.720 |
| Plus past-day features (`change_1d`, `change_3d`) | 1.697 |
| Random forest, depth 15 | 1.677 |
| Gradient boosting (learning rate 0.05, 500 rounds) | **1.672** |

Things I learned along the way:

- The first forest lost to the baseline. Predicting tomorrow's temperature directly wasn't enough.
- Predicting the **change** and adding it to today's temperature helped. The model starts from the lazy guess and only has to learn a correction.
- Giving the model memory helped a bit. `change_1d` and `change_3d` are today's temperature minus the value 1 and 3 days ago, computed per station.
- Sunshine duration made no difference (1.768 with it, 1.769 without), so I dropped it.
- Gradient boosting with default settings scored 1.699. Lowering the learning rate to 0.05 with the default 100 rounds got 1.703, because it ran out of rounds. Giving it 500 rounds fixed that.
- Boosting and the forest are close to a tie. I went with boosting because it trains in seconds, scores slightly better and the model file is 828 KB, against 26 MB for the forest.

## Final result

| Model | Test RMSE |
|---|---|
| Baseline: tomorrow = today | 1.776 |
| Random forest | 1.733 |
| Gradient boosting (final) | **1.724** |

## The final model

A scikit-learn pipeline with a one-hot encoder for `station` and a `HistGradientBoostingRegressor` (`learning_rate=0.05`, `max_iter=500`, `random_state=42`). It learns the change in temperature, so the final prediction is today's mean temperature plus the predicted change. Month is included so the model knows the season.

I dropped location and sun-time columns (`lat`, `lon`, `district`, `elevation_m`, `sunrise`, `sunset`, `daylight_duration`), the labels `era5_period` and `bias_corrected`, and `et0_fao_evapotranspiration`.

## Limits

The model only sees one station's own readings from today and the last few days. Tomorrow's weather depends a lot on what the atmosphere is doing around it, like systems moving in from elsewhere, and that isn't in this table. Temperature also changes slowly from day to day, so "same as today" is already hard to beat. A 3% gain is honest, but it's small.

The data is bias-corrected reanalysis, not raw station measurements, and the correction has the sunshine problem described above. Don't use this for real forecasting.

## What's next

- Wrap the model in a FastAPI service and a Docker container, the same way I did for my [insurance charges API](https://github.com/arkalibaig/insurance-charges-api)
- Try adding the other stations' same-day changes as inputs, since weather in one valley may show up in the next a day later
- Fix the sunshine values in the dataset and publish a new version

## Author

Arkali Baig, [@arkalibaig](https://github.com/arkalibaig)
