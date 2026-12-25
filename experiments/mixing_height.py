"""Step 10: would tomorrow's mixing height improve the forecast?

    python experiments/mixing_height.py

Scores every model on the tuning years only. The winter test is not touched.
Needs the files made by "python smogcast.py download".
"""
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc

HOURLY_FILE = sc.DATA / "weather_forecast_48h_hourly.csv"
MIXING = ["mixing_height_mean_m", "mixing_height_min_m", "mixing_height_max_m"]
SEVERE = 225.4


def forecast_details():
    """Tomorrow's cloud, wind and warming by time of day, from the same 48-hour-old forecasts."""
    if not HOURLY_FILE.exists():
        variables = ["temperature_2m", "wind_speed_10m", "cloud_cover"]
        source = ("https://previous-runs-api.open-meteo.com/v1/forecast", "jma_gsm", variables, "_previous_day2")
        with ThreadPoolExecutor(4) as pool:
            jobs = [(*source, city, years) for city in sc.CITIES for years in sc.year_ranges()]
            pd.concat(pool.map(sc.open_meteo_hours, jobs)).to_csv(HOURLY_FILE, index=False)
    hours = pd.read_csv(HOURLY_FILE)
    hours["date"] = pd.to_datetime(hours.time.str[:10]) - pd.Timedelta(days=1)  # goes on today's row
    hour = hours.time.str[11:13].astype(int)
    night, midday, evening = hour < 6, (hour >= 11) & (hour < 17), hour >= 18

    def part(column, rows, how="mean"):
        return hours[column].where(rows).groupby([hours.city, hours.date]).agg(how)

    warmest = part("temperature_2m", midday, "max")
    details = {"fc_cloud_midday": part("cloud_cover", midday), "fc_cloud_dark": part("cloud_cover", night | evening),
               "fc_warming": warmest - part("temperature_2m", night, "min"),
               "fc_cooling": warmest - part("temperature_2m", evening, "min")}
    for name, rows in (("night", night), ("midday", midday), ("evening", evening)):
        details[f"fc_log_wind_{name}"] = np.log(part("wind_speed_10m", rows).clip(lower=0.1))
    return pd.DataFrame(details)


def estimate_mixing(table, inputs, actual):
    """Estimate tomorrow's mixing height. Each year is estimated by a model fitted on earlier days only."""
    estimate = pd.DataFrame(np.nan, index=table.index, columns=[f"est_{c}" for c in MIXING])
    usable = table[inputs].notna().all(axis=1)
    known = usable & table[actual].notna().all(axis=1)

    def fill(learn, rows):
        forest = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5, n_jobs=6, random_state=0)
        estimate.loc[rows] = forest.fit(table.loc[learn, inputs], table.loc[learn, actual]).predict(table.loc[rows, inputs])

    first = table.target_date < "2020-10-01"  # training days in every round, estimated from the other quarters
    quarter = table.target_date.dt.to_period("Q")
    for q in quarter[first].unique():
        fill(known & first & (quarter != q), usable & first & (quarter == q))
    for year in range(2020, 2024):
        start, end = pd.Timestamp(f"{year}-10-01"), pd.Timestamp(f"{year + 1}-10-01")
        fill(known & (table.target_date < start), usable & (table.target_date >= start) & (table.target_date < end))
    return estimate


def tuning_predictions(name, past, columns, splits):
    """Tune a model, then predict each tuning year from earlier days."""
    model, grid = sc.FIVE_MODELS[name]
    pipeline = sc.build_pipeline(model)
    search = GridSearchCV(pipeline, {f"regressor__model__{k}": v for k, v in grid.items()}, cv=splits,
                          scoring="neg_mean_absolute_error", n_jobs=6, refit=False)
    search.fit(past[columns], past.target, **sc.day_weights(model, past.target))
    best = pipeline.set_params(**search.best_params_)
    parts = []
    for learn, check in splits:
        old = past.iloc[learn]
        fitted = clone(best).fit(old[columns], old.target, **sc.day_weights(model, old.target))
        parts.append(fitted.predict(past[columns].iloc[check]))
    return np.concatenate(parts)


def main():
    warnings.filterwarnings("ignore")
    table = sc.add_features(sc.load_merged())
    base = sc.feature_columns(table)
    actual = [f"actual_{c}" for c in MIXING]
    table[actual] = np.log1p(table.groupby("city")[MIXING].shift(-1))
    details = forecast_details()
    table = table.merge(details.reset_index(), on=["city", "date"], how="left")
    inputs = [c for c in base if c.startswith("next_")] + list(details) + ["season_sin", "season_cos", "is_lahore"]
    estimate = estimate_mixing(table, inputs, actual)
    table = table.join(estimate)

    past = table.dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"])
    past = past[past.target_date < sc.TEST_START].reset_index(drop=True)
    splits = sc.tuning_splits(past.target_date)
    checked = past.iloc[np.concatenate([check for _, check in splits])]
    truth, severe = checked.target.to_numpy(), checked.target.to_numpy() > SEVERE
    week, random = checked.target_date.dt.strftime("%G%V").to_numpy(), np.random.default_rng(sc.SEED)

    versions = {"now": [], "actual height (leaks, upper limit only)": actual, "forecast details": list(details),
                "estimated height": list(estimate), "details and estimate": list(details) + list(estimate)}
    results = []
    for name in sc.FIVE_MODELS:
        for version, extra in versions.items():
            error = np.abs(tuning_predictions(name, past, base + extra, splits) - truth)
            if version == "now":
                before = error
            weeks = pd.Series(before - error).groupby(week).agg(["sum", "size"]).to_numpy()
            drawn = weeks[random.integers(0, len(weeks), (4000, len(weeks)))].sum(axis=1)
            low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
            results.append({"model": name, "inputs": version, "tuning_MAE": error.mean(), "severe_days_MAE": error[severe].mean(),
                            "gain": (before - error).mean(), "gain_low": low, "gain_high": high})
            print(pd.DataFrame(results[-1:]).round(2).to_string(index=False, header=len(results) == 1), flush=True)
    pd.DataFrame(results).round(2).to_csv(sc.RESULTS / "mixing_height.csv", index=False)


if __name__ == "__main__":
    main()
