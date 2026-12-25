"""Step 14: do training days from other cities help?

    python experiments/more_cities.py download
    python experiments/more_cities.py

Adds days from US monitors in other cities to the training data. Errors are
still measured on Lahore and Islamabad, on the tuning years only. Every extra
day is earlier than the days being forecast. The winter test is not touched.
"""
import gzip
import re
import sys
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc

FOLDER = sc.DATA / "more_cities"
LAST = "2024-09-30"
CITIES = {  # latitude, longitude, time zone, and the US monitor's OpenAQ location and sensor
    "Peshawar": (34.0, 71.54, "Asia/Karachi", 8088, 23455), "Karachi": (24.84, 67.01, "Asia/Karachi", 8156, 23747),
    "Delhi": (28.597, 77.19, "Asia/Kolkata", 8118, 23534), "Mumbai": (19.066, 72.868, "Asia/Kolkata", 8039, 23320),
    "Hyderabad": (17.44, 78.47, "Asia/Kolkata", 8557, 24857), "Dhaka": (23.796, 90.42, "Asia/Dhaka", 8415, 24434),
    "Kathmandu": (27.72, 85.32, "Asia/Kathmandu", 3460, 7711), "Tashkent": (41.36, 69.28, "Asia/Tashkent", 8881, 25916),
    "Dushanbe": (38.58, 68.72, "Asia/Dushanbe", 8684, 25215), "Bishkek": (42.87, 74.6, "Asia/Bishkek", 8225, 23972)}
ARCHIVE = "https://openaq-data-archive.s3.amazonaws.com"  # OpenAQ's public daily files
# Chosen before seeing any result: cities near the plains with heavy winter smog.
NEAR = ["Peshawar", "Delhi", "Dhaka", "Kathmandu"]
GROUPS = {"none": [], "Peshawar": ["Peshawar"], "Delhi": ["Delhi"], "four smoggy cities": NEAR, "all ten": list(CITIES)}
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
SOURCES = {"weather": ("https://archive-api.open-meteo.com/v1/archive", "era5", VARIABLES + ["dew_point_2m", "boundary_layer_height"], ""),
           "forecast": ("https://previous-runs-api.open-meteo.com/v1/forecast", "jma_gsm", VARIABLES, "_previous_day2")}


def years():
    return [(start, min(end, LAST)) for start, end in sc.year_ranges() if start <= LAST]


def weather(job):
    kind, city = job
    path = FOLDER / f"{city}_{kind}.csv"
    if path.exists():
        return
    base, model, variables, suffix = SOURCES[kind]
    latitude, longitude, zone = CITIES[city][:3]
    parts = []
    for start, end in years():
        query = urllib.parse.urlencode({
            "latitude": latitude, "longitude": longitude, "start_date": start, "end_date": end, "models": model,
            "hourly": ",".join(v + suffix for v in variables), "timezone": zone, "wind_speed_unit": "ms"})
        parts.append(pd.DataFrame(sc.get_json(f"{base}?{query}", attempts=8)["hourly"]))
    hours = pd.concat(parts)
    hours.columns = [c.removesuffix(suffix) for c in hours.columns]
    sc.daily_weather(hours.assign(city=city), "next_" if kind == "forecast" else "").to_csv(path)
    print(path.name, flush=True)


def archive_day(name):
    with urllib.request.urlopen(f"{ARCHIVE}/{name}", timeout=60) as response:
        return pd.read_csv(BytesIO(gzip.decompress(response.read())))


def pollution(city):
    path = FOLDER / f"{city}_pm25.csv"
    if path.exists():
        return
    _, _, _, location, sensor = CITIES[city]
    names = []
    for start, _ in years():
        query = urllib.parse.urlencode({"list-type": 2, "prefix": f"records/csv.gz/locationid={location}/year={start[:4]}/"})
        with urllib.request.urlopen(f"{ARCHIVE}/?{query}", timeout=60) as response:
            names += re.findall(r"<Key>(.*?)</Key>", response.read().decode())
    with ThreadPoolExecutor(16) as pool:
        days = pd.concat(pool.map(archive_day, names))
    days = days[(days.parameter == "pm25") & (days.sensors_id == sensor)]
    # The archive marks the end of each hour, and the rest of the project the start.
    zone = days.datetime.str[19:]
    start = (pd.to_datetime(days.datetime.str[:19]) - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%dT%H:%M:%S")
    hours = pd.DataFrame({"sensor_id": sensor, "time_local": start + zone, "pm25": days.value})
    hours.drop_duplicates(["sensor_id", "time_local"]).sort_values("time_local").to_csv(path, index=False)
    print(path.name, len(hours), flush=True)


def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:  # Open-Meteo limits how often we may ask
        list(pool.map(weather, [(kind, city) for city in CITIES for kind in SOURCES]))
        list(pool.map(pollution, CITIES))


def extra_days(like):
    """The other cities, cleaned and prepared by the project's own code."""
    ours = sc.CITIES
    sc.CITIES = {city: {"sensors": [info[4]]} for city, info in CITIES.items()}
    try:
        hours = pd.concat(pd.read_csv(FOLDER / f"{city}_pm25.csv") for city in CITIES)
        air = sc.clean_pm25(hours[hours.pm25 < 900])  # 985 and 1985 are fault codes
    finally:
        sc.CITIES = ours
    merged = pd.concat(pd.read_csv(FOLDER / f"{city}_weather.csv", parse_dates=["date"]) for city in CITIES)
    forecast = pd.concat(pd.read_csv(FOLDER / f"{city}_forecast.csv", parse_dates=["date"]) for city in CITIES)
    forecast["date"] -= pd.Timedelta(days=1)
    for table in (air, forecast):
        merged = merged.merge(table, on=["city", "date"], how="left", validate="one_to_one")
    whole = pd.MultiIndex.from_product([list(CITIES), pd.date_range(merged.date.min(), merged.date.max())], names=["city", "date"])
    extra = sc.add_features(merged.set_index(["city", "date"]).reindex(whole).reset_index())
    # Pressure mostly shows a city's height above the sea, so it is moved to Lahore's usual level.
    early = pd.Timestamp("2021-10-01")
    for column in ("pressure_mean_hpa", "next_pressure_mean_hpa"):
        usual = extra[extra.date < early].groupby("city")[column].mean()
        extra[column] += like[(like.city == "Lahore") & (like.date < early)][column].mean() - extra.city.map(usual)
    return extra.dropna(subset=["pm25", "target"])


def forecasts(model, past, extra, columns, splits, share, change):
    """Forecast each tuning year. Extra days count as this share of our own."""
    parts = []
    for learn, check in splits:
        old, new = past.iloc[learn], past.iloc[check]
        rows = pd.concat([old, extra[extra.target_date < new.target_date.min()]])
        weights = sc.day_weights(model.regressor.named_steps["model"], rows.target)
        if weights:
            weights["model__sample_weight"] = weights["model__sample_weight"] * np.where(np.arange(len(rows)) < len(old), 1, share)
        target = rows.target / rows.pm25 if change else rows.target
        predicted = clone(model).fit(rows[columns], target, **weights).predict(new[columns])
        parts.append(predicted * new.pm25 if change else predicted)
    return np.concatenate(parts)


def main():
    warnings.filterwarnings("ignore")
    table = sc.add_features(sc.load_merged())
    columns, extra = sc.feature_columns(table), extra_days(table)
    past = table.dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"])
    past = past[past.target_date < sc.TEST_START].reset_index(drop=True)
    splits = sc.tuning_splits(past.target_date)
    checked = past.iloc[np.concatenate([check for _, check in splits])]
    truth, week = checked.target.to_numpy(), checked.target_date.dt.strftime("%G%V").to_numpy()
    severe, lahore = truth > 225.4, (checked.city == "Lahore").to_numpy()
    print(extra.groupby("city").target.agg(["size", "mean", "max"]).round(0).to_string(), "\n")

    models = {"SVR": SVR(C=30, epsilon=0.05, gamma=0.001), "SVR, C=100": SVR(C=100, epsilon=0.05, gamma=0.001), "Ridge": Ridge(alpha=10)}
    versions = [(name, change, group, share) for name in models for change in (False, True)
                for group, cities in GROUPS.items() for share in ((1, 0.5, 0.25) if cities else (1,))]
    errors = Parallel(6)(delayed(forecasts)(sc.build_pipeline(models[name]), past, extra[extra.city.isin(GROUPS[group])], columns, splits, share, change)
                         for name, change, group, share in versions)
    errors = [np.abs(predicted - truth) for predicted in errors]
    results = []
    for (name, change, group, share), error in zip(versions, errors):
        gain = pd.Series(errors[0] - error).groupby(week).agg(["sum", "size"]).to_numpy()  # against the present SVR
        drawn = gain[np.random.default_rng(sc.SEED).integers(0, len(gain), (4000, len(gain)))].sum(axis=1)
        low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
        results.append({"model": name, "target": "change" if change else "level", "extra_cities": group, "share": share,
                        "tuning_MAE": error.mean(), "Lahore": error[lahore].mean(), "Islamabad": error[~lahore].mean(),
                        "severe_days_MAE": error[severe].mean(), "gain": gain[:, 0].sum() / gain[:, 1].sum(), "gain_low": low, "gain_high": high})
    results = pd.DataFrame(results).round(2)
    print(results.to_string(index=False))
    results.to_csv(sc.RESULTS / "more_cities.csv", index=False)


if __name__ == "__main__":
    download() if sys.argv[1:] == ["download"] else main()
