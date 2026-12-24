# SmogCast

SmogCast forecasts tomorrow's average PM2.5 (fine particle pollution) for Lahore and Islamabad, Pakistan.

`smogcast.py` downloads the data, cleans and merges it, and trains and compares five models. `webpage.py` shows the air quality now, tomorrow's forecast, and how past forecasts did.

- [EXPERIMENTS.md](EXPERIMENTS.md) tells the story of what we tried, what helped and what did not.
- [notebooks/SmogCast.ipynb](notebooks/SmogCast.ipynb) explains the data and models with charts.

## How to run it

1. Install Python 3.11 and the libraries: `pip install numpy pandas scikit-learn joblib streamlit altair`
2. Get a free key from [OpenAQ](https://openaq.org) and put it in a file named `.env`: `OPENAQ_API_KEY=your-key`
3. `python smogcast.py download`
4. `python smogcast.py train`
5. `streamlit run webpage.py`

## Data

- **PM2.5:** hourly readings from the US diplomatic monitors, through OpenAQ
- **Weather:** Copernicus ERA5, through [Open-Meteo](https://open-meteo.com) (CC BY 4.0)
- **Weather forecasts:** Japan Meteorological Agency GSM, through Open-Meteo (CC BY 4.0)

A prediction is made at the end of today. It uses pollution and weather up to today, and a forecast of tomorrow's weather that had been issued by the end of yesterday. Tomorrow's actual weather is never used, because that would be data leakage.

## Models

Every model shares the same steps: scaling, filling gaps from similar days, and learning the logarithm of PM2.5. Settings and the final model are chosen on October 2021 to September 2024, training only on earlier days each time.

Average error (MAE, in µg/m³; lower is better):

| Model | Tuning years | Test: winter 2024-25, both cities | Test: following year, Islamabad |
|---|---|---|---|
| Tomorrow = today | 19.16 | 35.15 | 10.14 |
| Ridge | 16.06 | 31.56 | 8.97 |
| KNN | 18.10 | 35.86 | 10.35 |
| **SVR (chosen)** | **15.41** | **29.98** | **7.91** |
| Random Forest | 15.90 | 32.58 | 8.32 |
| MLP | 15.94 | 32.71 | 10.01 |

## Limits

- This is a course project, not an official air quality forecast.
- Winter 2024-25 has been scored several times during development, so treat those numbers as slightly optimistic.
- The gap between SVR and the next best models is small.
- Lahore's US monitor stopped in February 2025, so there is no later Lahore test yet.
- Satellite crop fire counts (NASA FIRMS, NOAA-20) were tested and did not improve the forecasts, so they are left out.
