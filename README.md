# SmogCast

SmogCast forecasts tomorrow's average PM2.5 (fine particle pollution) for Lahore and Islamabad, Pakistan. It also estimates the air and the chance of fog in each quarter of the day.

`smogcast.py` downloads the data, cleans and merges it, and trains and compares five models. `webpage.py` is the webpage: a simple page with one city at a time, showing tomorrow's forecast and how past forecasts did, and a second page that explains it with flow charts and graphs. After a restart it shows the last forecast from earlier that day while it reads the sensors. Its look is in `design/` and its photos are in `static/`.

- [EXPERIMENTS.md](EXPERIMENTS.md) tells the story of what we tried, what helped and what did not.
- [notebooks/SmogCast.ipynb](notebooks/SmogCast.ipynb) explains the data and models with charts.

## How to run it

1. Install Python 3.11 and the libraries: `pip install -r requirements.txt`
2. Get a free key from [OpenAQ](https://openaq.org) and put it in a file named `.env`: `OPENAQ_API_KEY=your-key`
3. `python smogcast.py download`
4. `python smogcast.py train`
5. `python smogcast.py times` trains the time-of-day and fog models
6. `streamlit run webpage.py`

## Data

- **PM2.5:** hourly readings from the US diplomatic monitors, through OpenAQ
- **Weather:** Copernicus ERA5, through [Open-Meteo](https://open-meteo.com) (CC BY 4.0)
- **Weather forecasts:** Japan Meteorological Agency GSM, through Open-Meteo (CC BY 4.0)
- **Fog:** airport weather reports from Lahore and Islamabad, through the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu) and, on the live page, [aviationweather.gov](https://aviationweather.gov)

**Photos** ([Unsplash License](https://unsplash.com/license)): [Badshahi Mosque](https://unsplash.com/photos/a-large-white-and-red-building-surrounded-by-trees-qme-nmhIZA8) by Malik Tayyab and [Faisal Mosque](https://unsplash.com/photos/modern-mosque-with-tall-minarets-against-mountains-deA84YktS-c) by ekrem osmanoglu.

A prediction is made at the end of today. It uses pollution and weather up to today, including how the evening is going, and a forecast of tomorrow's weather that had been issued by the end of yesterday. Tomorrow's actual weather is never used, because that would be data leakage.

## Models

Every model shares the same steps: scaling, filling gaps from similar days, and learning the logarithm of PM2.5. Very unhealthy days count double while learning, except in KNN, which has no such option. Settings and the final model are chosen on October 2021 to September 2024, training only on earlier days each time.

The page also warns of very polluted days. The chance comes from how far off the model's past forecasts were, and the warning starts at 25% (step 12 in `EXPERIMENTS.md`).

`python -m unittest discover tests` checks the warning, the likely range, the data cleaning, and that later days never change an earlier forecast's inputs.

Average error (MAE, in µg/m³; lower is better):

| Model | Tuning years | Test: winter 2024-25, both cities | Test: following year, Islamabad |
|---|---|---|---|
| Tomorrow = today | 19.16 | 35.15 | 10.14 |
| Ridge | 14.78 | 27.08 | 8.13 |
| KNN | 17.95 | 35.52 | 10.58 |
| **SVR (chosen)** | **14.27** | **25.11** | **7.66** |
| Random Forest | 15.49 | 30.98 | 7.96 |
| MLP | 14.66 | 27.81 | 9.03 |

## Times of day and fog

Four more SVR models split tomorrow into night (12 to 6 AM), morning, afternoon and evening. They are scaled so that they average to the day's forecast. On the live page this is used for Lahore only. Islamabad's forecast is split using its sensors' pattern over the last seven days, because the models did badly there on recent days. A logistic regression for each city and quarter gives the chance of fog, meaning visibility below 1 km at the airport, from October to March. Scores are in [results/time_of_day.csv](results/time_of_day.csv) and [results/time_of_day_live.csv](results/time_of_day_live.csv), and step 9 of [EXPERIMENTS.md](EXPERIMENTS.md) explains them.

## Limits

- Fog is forecast for the airports, not the motorways, and is much weaker for Islamabad. "Low" does not mean no fog.
- This is a course project, not an official air quality forecast.
- Winter 2024-25 has been scored several times during development, so treat those numbers as slightly optimistic.
- SVR's lead over Ridge and MLP is not certain.
- The worst smog days in Lahore are still forecast too low.
- Lahore's US monitor stopped in February 2025, so there is no later Lahore test yet.
- Satellite crop fire counts (NASA FIRMS, NOAA-20) were tested and did not improve the forecasts, so they are left out.
