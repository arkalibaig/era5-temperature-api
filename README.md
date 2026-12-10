# Karakoram Next-Day Temperature Model

Predicts tomorrow's mean temperature at a station in Gilgit-Baltistan from today's weather readings. It's built on my own Karakoram ERA5 climate dataset (35 years of daily data, 5 stations).

The result is a small but real gain over the lazy guess of "tomorrow will be the same as today". On years the model never saw, it's off by 1.72°C on average, against 1.78°C for the lazy guess. This is a learning project, not a forecasting tool. The Limits section explains why.

## The data

Daily, bias-corrected weather data from 1990 to 2024 for five stations: Chilas, Gilgit, Hunza, Khunjerab and Skardu. Each row is one station on one day, with temperatures, precipitation, wind, radiation, cloud cover and a weather code. I published the dataset on Kaggle and Zenodo: [dataset link here].

## The problem

Given today's readings at a station, predict tomorrow's mean temperature (`temperature_2m_mean`). The target is made by shifting that column back one day, separately for each station, so the last day of one station never leaks into the next.

## Problems I found in the data

While cleaning and setting input ranges for the API, I found three columns with values that break physical limits:

| Column | Problem |
|---|---|
| `sunshine_duration` | 265 negative values, all from before 2016 |
| `cloud_cover_mean` | 126 values above 100, and a minimum of about -18 |
| `precipitation_hours` | 1,044 values above 24 (up to 72.8), almost all at Hunza and Khunjerab |

The sunshine pattern (all pre-2016, none after) points to my bias correction pushing near-zero values past their limit, and the other two look like the same kind of problem. I haven't proven the cause, so treat it as a likely explanation. I set the negative sunshine values to 0 for this project. Cloud cover and precipitation hours were left as they are, since they affect under 2% of rows. The published dataset still has all of it, and I plan to fix the correction script and release a new version.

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

## Running the API

You only need Docker installed.

```bash
docker build -t era5-api .
docker run -p 8000:8000 era5-api
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) and use `POST /predict`.

The endpoint takes today's readings for one station, plus the mean temperature 1 and 3 days ago (`mean_1d_ago`, `mean_3d_ago`). It works out the two changes itself, asks the model for the change in temperature, and returns today's mean plus that change.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"station":"Chilas","temperature_2m_max":24.1,"temperature_2m_min":13.8,"temperature_2m_mean":18.4,"apparent_temperature_max":25.5,"apparent_temperature_min":14.4,"apparent_temperature_mean":19.0,"precipitation_sum":3.1,"rain_sum":3.1,"snowfall_sum":0.0,"precipitation_hours":6.0,"wind_speed_10m_max":4.8,"wind_speed_10m_mean":1.9,"wind_gusts_10m_max":24.1,"wind_direction_10m_dominant":221.0,"shortwave_radiation_sum":23.56,"cloud_cover_mean":56.0,"weather_code":55,"month":5,"mean_1d_ago":18.8,"mean_3d_ago":24.5}'
```

Example response:

```json
{"predicted_temperature": 19.21}
```

The same weather with `"station": "Hunza"` gives about 18.82, so the station is being used by the model. This matches what the model returns in the notebook for the same row.

Text is cleaned before it's checked, so `" GILGIT "` is accepted as `Gilgit`. A station outside the five returns a 422 that lists them. Input ranges sit just outside what the model saw in training. For `cloud_cover_mean` (-20 to 110) and `precipitation_hours` (up to 75) that goes past the physical limits, because the training data does too (see "Problems I found in the data").

## Limits

The model only sees one station's own readings from today and the last few days. Tomorrow's weather depends a lot on what the atmosphere is doing around it, like systems moving in from elsewhere, and that isn't in this table. Temperature also changes slowly from day to day, so "same as today" is already hard to beat. A 3% gain is honest, but it's small.

The data is bias-corrected reanalysis, not raw station measurements, and the correction has the sunshine problem described above. Don't use this for real forecasting.

## What's next

- Try adding the other stations' same-day changes as inputs, since weather in one valley may show up in the next a day later
- Fix the correction script so sunshine, cloud cover and precipitation hours stay within their physical limits (`rain_sum` also goes above `precipitation_sum` in places), then publish a new dataset version and retrain
- Add automated tests for the API, the same way I plan to for the insurance one

## Author

Arkali Baig, [@arkalibaig](https://github.com/arkalibaig)
