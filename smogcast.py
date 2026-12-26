"""SmogCast: forecast tomorrow's average PM2.5 in Lahore and Islamabad.

    python smogcast.py download    fetch the data (needs OPENAQ_API_KEY in .env)
    python smogcast.py train       tune, compare and save the five models
    python smogcast.py tune        only show tuning errors, for trying ideas
    python smogcast.py times       test and save the time-of-day and fog models

When a prediction is made, and what it may use
----------------------------------------------
A prediction is made at the end of today, for the average of tomorrow. It uses
  * PM2.5 up to today, including its last three hours,
  * today's weather, including the evening,
  * the forecast of tomorrow's weather, taken 48 hours before each hour, so
    all of it was issued by the end of yesterday.
Tomorrow's actual weather is never used, because that would be data leakage.

Data: PM2.5 from the US diplomatic monitors through OpenAQ. Weather data by
Open-Meteo.com (CC BY 4.0), from Copernicus ERA5 and the Japan Meteorological
Agency's GSM forecasts.
"""
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils.validation import has_fit_parameter

ROOT = Path(__file__).resolve().parent
DATA, RESULTS, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"
PM_FILE = DATA / "pm25_us_hourly.csv"
WEATHER_FILE = DATA / "weather_daily.csv"
FORECAST_FILE = DATA / "weather_forecast_48h_daily.csv"
VISIBILITY_FILE = DATA / "airport_visibility.csv"
FIRES_FILE = DATA / "fires_daily.csv"  # optional: city, date and fire_* columns

START = "2019-05-01"
CITIES = {  # monitor location, and OpenAQ sensors in order of preference
    "Lahore": {"lat": 31.560078, "lon": 74.33589, "sensors": [25135]},
    "Islamabad": {"lat": 33.7235, "lon": 73.11822, "sensors": [25066, 1343270]},
}
AIRPORTS = {"Lahore": "OPLA", "Islamabad": "OPIS"}
SEED = 42

# Both cities have readings for the whole main test. Lahore's stop at its end.
TEST_START, TEST_END = pd.Timestamp("2024-10-01"), pd.Timestamp("2025-02-17")
# Each tuning round trains on everything before a year and is scored on it.
TUNING_YEARS = [("2021-10-01", "2022-10-01"),
                ("2022-10-01", "2023-10-01"),
                ("2023-10-01", "2024-10-01")]
BASELINE = "Tomorrow = today"
# Levels the alarm watches, and the chance it warns from. With honest chances, 25%
# is right when a missed day is three times as bad as a false alarm (step 12).
ALARM_LEVELS = {"chance_very_unhealthy": 125.4, "chance_hazardous": 225.4}
ALARM_FROM = 0.25


# ---------------------------------------------------------------- download

def get_json(url, headers=None, attempts=5):
    request = urllib.request.Request(url, headers={"User-Agent": "python-client", **(headers or {})})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (408, 429) and error.code < 500 or attempt == attempts - 1:
                raise RuntimeError(f"HTTP {error.code} from {urllib.parse.urlsplit(url).netloc}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
        time.sleep(15 * (attempt + 1))


def year_ranges():
    today = datetime.now(timezone.utc).date().isoformat()  # Open-Meteo rejects later dates
    return [(max(START, f"{year}-01-01"), min(today, f"{year}-12-31"))
            for year in range(int(START[:4]), int(today[:4]) + 1)]


def openaq_hours(job, attempts=5):
    sensor, (start, end), key = job
    rows, page = [], 1
    while True:
        query = urllib.parse.urlencode({
            "limit": 1000, "page": page, "datetime_from": f"{start}T00:00:00+05:00",
            "datetime_to": f"{pd.Timestamp(end) + pd.Timedelta(days=1):%Y-%m-%d}T00:00:00+05:00"})
        results = get_json(f"https://api.openaq.org/v3/sensors/{sensor}/hours?{query}",
                           {"X-API-Key": key}, attempts)["results"]
        rows += [(sensor, r["period"]["datetimeFrom"]["local"], r["value"]) for r in results]
        if len(results) < 1000:
            return rows
        page += 1


def open_meteo_hours(job):
    """Hourly weather. suffix "_previous_day2" means forecast 48 hours before."""
    base, model, variables, suffix, city, (start, end) = job
    query = urllib.parse.urlencode({
        "latitude": CITIES[city]["lat"], "longitude": CITIES[city]["lon"],
        "start_date": start, "end_date": end, "models": model,
        "hourly": ",".join(v + suffix for v in variables),
        "timezone": "Asia/Karachi", "wind_speed_unit": "ms"})
    hours = pd.DataFrame(get_json(f"{base}?{query}")["hourly"])
    hours.columns = [c.removesuffix(suffix) for c in hours.columns]
    return hours.assign(city=city)


def daily_weather(hours, prefix=""):
    """Complete days only. Wind is averaged as a vector, not as angles."""
    mixing = "boundary_layer_height"
    hours = hours.dropna(subset=[c for c in hours.columns if c != mixing]).copy()
    hours["date"] = hours.time.str[:10]
    angle = np.radians(hours.wind_direction_10m)
    hours["u"] = -hours.wind_speed_10m * np.sin(angle)
    hours["v"] = -hours.wind_speed_10m * np.cos(angle)
    wanted = {
        "temp_mean_c": ("temperature_2m", "mean"), "temp_min_c": ("temperature_2m", "min"),
        "temp_max_c": ("temperature_2m", "max"),
        "humidity_mean_pct": ("relative_humidity_2m", "mean"),
        "dew_point_mean_c": ("dew_point_2m", "mean"),
        "rain_sum_mm": ("precipitation", "sum"),
        "pressure_mean_hpa": ("surface_pressure", "mean"),
        "wind_speed_mean_ms": ("wind_speed_10m", "mean"),
        "wind_speed_max_ms": ("wind_speed_10m", "max"),
        "wind_u_mean_ms": ("u", "mean"), "wind_v_mean_ms": ("v", "mean"),
        "mixing_height_mean_m": (mixing, "mean"), "mixing_height_min_m": (mixing, "min"),
        "mixing_height_max_m": (mixing, "max"),
    }
    wanted = {prefix + k: v for k, v in wanted.items() if v[0] in hours}
    groups = hours.groupby(["city", "date"])
    daily = groups.agg(**wanted)
    if not prefix:  # 6 pm to midnight shows how today is ending
        evening = hours[hours.time.str[11:13] >= "18"].groupby(["city", "date"])
        daily["evening_log_wind"] = np.log(evening.wind_speed_10m.mean().clip(lower=0.1))
        daily["evening_log_rain"] = np.log1p(evening.precipitation.sum())
        daily["evening_temp_c"] = evening.temperature_2m.mean()
        daily["evening_humidity_pct"] = evening.relative_humidity_2m.mean()
        daily["evening_log_mixing_height"] = np.log(evening[mixing].mean())
    if mixing in hours:  # Open-Meteo has no ERA5 mixing height for early 2024
        columns = [c for c in daily if "mixing_height" in c]
        daily.loc[groups[mixing].count() < 24, columns] = np.nan
    return daily[groups.size() == 24].round(3)


def download():
    env = (ROOT / ".env").read_text(encoding="utf-8").splitlines()
    key = next(line.split("=", 1)[1].strip() for line in env if line.startswith("OPENAQ_API_KEY="))
    DATA.mkdir(exist_ok=True)
    variables = ["temperature_2m", "relative_humidity_2m", "precipitation",
                 "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
    sources = [
        (WEATHER_FILE, "", ("https://archive-api.open-meteo.com/v1/archive", "era5",
                            variables + ["dew_point_2m", "boundary_layer_height"], "")),
        (FORECAST_FILE, "next_", ("https://previous-runs-api.open-meteo.com/v1/forecast",
                                  "jma_gsm", variables, "_previous_day2")),
    ]
    with ThreadPoolExecutor(4) as pool:
        for path, prefix, source in sources:
            jobs = [(*source, city, years) for city in CITIES for years in year_ranges()]
            daily = daily_weather(pd.concat(pool.map(open_meteo_hours, jobs)), prefix)
            daily.to_csv(path)
            print(f"{path.name}: {len(daily)} city-days", flush=True)
        jobs = [(sensor, years, key) for city in CITIES.values()
                for sensor in city["sensors"] for years in year_ranges()]
        rows = [row for part in pool.map(openaq_hours, jobs) for row in part]
    hours = pd.DataFrame(rows, columns=["sensor_id", "time_local", "pm25"])
    hours = hours.drop_duplicates(["sensor_id", "time_local"]).sort_values(["sensor_id", "time_local"])
    hours.to_csv(PM_FILE, index=False)
    print(f"{PM_FILE.name}: {len(hours)} hours")
    download_visibility()


# ------------------------------------------------------- clean and prepare

def good_hours(hours, stuck_hours=12):
    """Hourly readings without zeros and spells stuck on one value."""
    hours = hours.dropna(subset="pm25").sort_values(["sensor_id", "time_local"])
    run = hours.groupby("sensor_id").pm25.diff().ne(0).cumsum()
    run_length = hours.groupby(run).pm25.transform("size")
    return hours[(run_length < stuck_hours) & (hours.pm25 > 0)]


def clean_pm25(hours, min_hours=18, stuck_hours=12):
    """Daily means per city, without stuck, zero or clearly faulty readings.

    late_log_ratio compares the last three hours of the day with the whole day.
    It is above zero when pollution was rising as the day ended.
    """
    hours = good_hours(hours, stuck_hours)
    keys = [hours.sensor_id, pd.to_datetime(hours.time_local.str[:10])]
    late = hours.pm25.where(hours.time_local.str[11:13] >= "21").groupby(keys).agg(["mean", "count"])
    days = hours.pm25.groupby(keys).agg(["mean", "size"])
    late = np.log(late["mean"].where(late["count"] >= 2) / days["mean"])
    days = days.loc[days["size"] >= min_hours, "mean"]

    cities = {}
    for city, info in CITIES.items():
        series, ending = days[info["sensors"][0]], late[info["sensors"][0]]
        for backup in info["sensors"][1:]:
            series, ending = series.combine_first(days[backup]), ending.combine_first(late[backup])
        series = series.sort_index()
        # Three or more days in a row below 20% of the 31-day median is a fault,
        # such as Lahore reading 8 every day in early February 2020. The day on
        # each side mixes good and bad hours, so it goes too.
        low = series < 0.2 * series.rolling("31D", center=True).median()
        spell = low.groupby(low.ne(low.shift()).cumsum()).transform("size")
        bad = low & (spell >= 3)
        bad |= bad.shift(1, fill_value=False) | bad.shift(-1, fill_value=False)
        cities[city] = pd.DataFrame({"pm25": series[~bad].round(2), "late_log_ratio": ending.round(4)}).dropna(subset="pm25")
    return pd.concat(cities, names=["city", "date"]).reset_index()


def load_merged():
    """One row per city and calendar day. PM2.5 is blank on unusable days."""
    merged = pd.read_csv(WEATHER_FILE, parse_dates=["date"])
    forecast = pd.read_csv(FORECAST_FILE, parse_dates=["date"])
    forecast["date"] -= pd.Timedelta(days=1)  # tomorrow's forecast goes on today's row
    tables = [clean_pm25(pd.read_csv(PM_FILE)), forecast]
    if FIRES_FILE.exists():
        tables.append(pd.read_csv(FIRES_FILE, parse_dates=["date"]))
    for table in tables:
        merged = merged.merge(table, on=["city", "date"], how="left", validate="one_to_one")
    return merged.sort_values(["city", "date"]).reset_index(drop=True)


def add_features(merged):
    """Add pollution history, season, and tomorrow's PM2.5 as the target."""
    parts = []
    for city, rows in merged.groupby("city"):
        rows = rows.sort_values("date").copy()
        if not (rows.date.diff().dropna() == pd.Timedelta(days=1)).all():
            raise ValueError(f"{city} needs exactly one row for every calendar day")
        log_pm = np.log(rows.pm25)
        week = log_pm.rolling(7, min_periods=1).mean()
        rows["log_pm_today"] = log_pm
        for lag in (1, 2, 3, 7):  # a missing day falls back to the past week's mean
            rows[f"log_pm_lag{lag}"] = log_pm.shift(lag).fillna(week)
        rows["log_pm_mean3"] = log_pm.rolling(3, min_periods=1).mean()
        rows["log_pm_mean7"] = week
        rows["rain_sum_3d_mm"] = rows.rain_sum_mm.rolling(3, min_periods=1).sum()
        rows["target_date"] = rows.date + pd.Timedelta(days=1)
        angle = 2 * np.pi * rows.target_date.dt.dayofyear / 365.25
        rows["season_sin"], rows["season_cos"] = np.sin(angle), np.cos(angle)
        rows["is_lahore"] = float(city == "Lahore")
        rows["target"] = rows.pm25.shift(-1)
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def feature_columns(table):
    # wind_from_deg is only in older weather files. The u and v parts replace it.
    skip = ("city", "date", "pm25", "target_date", "target", "wind_from_deg")
    return [c for c in table.columns if c not in skip]


# ----------------------------------------------------------------- models

def build_pipeline(model):
    """The steps every model shares. They are fitted on training rows only."""
    steps = Pipeline([("scale", StandardScaler()),
                      ("impute", KNNImputer(n_neighbors=10)),
                      ("model", model)])
    # Models learn log PM2.5, because errors grow with the pollution level.
    return TransformedTargetRegressor(steps, func=np.log, inverse_func=np.exp)


FIVE_MODELS = {  # model, and the settings to try
    "Ridge": (Ridge(), {"alpha": [1, 10, 30, 100]}),
    "KNN": (KNeighborsRegressor(weights="distance"), {"n_neighbors": [5, 10, 20, 40], "p": [1, 2]}),
    "SVR": (SVR(), {"C": [1, 3, 10, 30], "gamma": [0.001, 0.003, 0.01], "epsilon": [0.05, 0.15]}),
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=SEED),
                      {"min_samples_leaf": [5, 10], "max_features": [0.33, 0.66]}),
    "MLP": (MLPRegressor(max_iter=1000, early_stopping=True, random_state=SEED),
            {"hidden_layer_sizes": [(16,), (32,), (32, 16)], "alpha": [1, 10, 30],
             "learning_rate_init": [0.001, 0.005]}),
}


def day_weights(model, target):
    """Days above 125.4 (very unhealthy) count double, for models that allow it."""
    if not has_fit_parameter(model, "sample_weight"):
        return {}
    return {"model__sample_weight": np.where(target > 125.4, 2.0, 1.0)}


def tuning_splits(dates):
    return [(np.flatnonzero(dates < start), np.flatnonzero((dates >= start) & (dates < end)))
            for start, end in TUNING_YEARS]


def scores(actual, predicted):
    error = np.asarray(predicted) - np.asarray(actual)
    return {"days": len(error), "MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "R2": 1 - (error ** 2).sum() / ((actual - np.mean(actual)) ** 2).sum()}


def past_misses(model, rows, columns):
    """How far off a model was, as log ratios, on the last year of these rows, learning only from the days before it."""
    cut = rows.target_date.max() - pd.Timedelta(days=365)
    old, last = rows[rows.target_date < cut], rows[rows.target_date >= cut]
    weights = day_weights(model.regressor.named_steps["model"], old.target) if hasattr(model, "regressor") else {}
    return np.log(last.target.to_numpy() / clone(model, safe=False).fit(old[columns], old.target, **weights).predict(last[columns]))


def chance_above(forecast, misses, level):
    """The share of past misses that would carry a forecast over a level."""
    return (np.log(np.asarray(forecast, dtype=float))[:, None] + misses > np.log(level)).mean(axis=1)


def likely_range(forecast, misses):
    """Where the middle 80% of past misses would put the actual value."""
    low, high = np.exp(np.quantile(misses, [0.1, 0.9]))
    return forecast * low, forecast * high


def train(score_test=True):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    table = add_features(load_merged())
    columns = feature_columns(table)
    rows = table.dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"]).reset_index(drop=True)
    past = rows[rows.target_date < TEST_START].reset_index(drop=True)
    test = rows[rows.target_date >= TEST_START]
    splits = tuning_splits(past.target_date)
    print(f"{len(columns)} features, {len(past)} training rows, {len(test)} test rows")

    tuned_on = np.concatenate([valid for _, valid in splits])
    tuning_mae = {BASELINE: (past.pm25 - past.target).abs()[tuned_on].mean()}
    predictions = test[["city", "target_date"]].assign(actual=test.target, **{BASELINE: test.pm25})
    fitted, settings = {}, {}
    for name, (model, grid) in FIVE_MODELS.items():
        search = GridSearchCV(build_pipeline(model),
                              {f"regressor__model__{k}": v for k, v in grid.items()},
                              cv=splits, scoring="neg_mean_absolute_error", n_jobs=6)
        search.fit(past[columns], past.target, **day_weights(model, past.target))
        fitted[name] = search.best_estimator_
        settings[name] = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
        # Fold scores weighted by their number of days, so each day counts once.
        fold_mae = [-search.cv_results_[f"split{i}_test_score"][search.best_index_] for i in range(len(splits))]
        tuning_mae[name] = np.average(fold_mae, weights=[len(valid) for _, valid in splits])
        predictions[name] = fitted[name].predict(test[columns])
        print(f"{name}: tuning MAE {tuning_mae[name]:.2f} {settings[name]}", flush=True)

    if not score_test:
        return
    winter = predictions[predictions.target_date <= TEST_END]
    periods = {"winter 2024-25, both cities": winter,
               "winter 2024-25, Lahore": winter[winter.city == "Lahore"],
               "winter 2024-25, Islamabad": winter[winter.city == "Islamabad"],
               "following year, Islamabad": predictions[predictions.target_date > TEST_END]}
    comparison = pd.DataFrame([
        {"test": period, "model": name, "tuning_MAE": tuning_mae[name], **scores(part.actual, part[name])}
        for period, part in periods.items() for name in tuning_mae]).round(2)
    print("\n" + comparison.to_string(index=False))

    # The tuning years choose the model. The test only reports how it did.
    best = min(fitted, key=tuning_mae.get)
    print(f"\nChosen model: {best}")
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    predictions.round(2).to_csv(RESULTS / "test_predictions.csv", index=False)
    (RESULTS / "settings.json").write_text(json.dumps({"chosen": best, **settings}, indent=2), encoding="utf-8")
    # The saved model is refitted on every day, including the test period.
    final = clone(fitted[best]).fit(rows[columns], rows.target, **day_weights(FIVE_MODELS[best][0], rows.target))
    # The misses, for the likely range and the alarm, come from the days before the test, when both cities still had a US monitor.
    joblib.dump({"name": best, "features": columns, "model": final, "misses": past_misses(fitted[best], past, columns),
                 "trained_through": str(rows.target_date.max().date())}, MODELS / "smogcast.joblib")


# ------------------------------------------------------- time of day and fog

BLOCKS = ["Night", "Morning", "Afternoon", "Evening"]  # six hours each, from midnight
FOG_LIMIT_M = 1000  # fog, or smog as thick as fog
FOG_MONTHS = [10, 11, 12, 1, 2, 3]
FOG_INPUTS = [f"visibility_{block}" for block in BLOCKS] + [
    "next_humidity_mean_pct", "next_wind_speed_mean_ms", "next_temp_min_c", "next_temp_max_c",
    "next_log_rain", "season_sin", "season_cos"]


def visibility_m(report):
    """Visibility in metres from an airport weather report (METAR). 9999 means 10 km or more."""
    if "CAVOK" in report:
        return 10000
    found = re.search(r"\d{6}Z .*?\s(\d{4})(?:NDV)?\s", report)
    return int(found[1]) if found else np.nan


def download_visibility():
    """Airport reports since 2019, from the Iowa Environmental Mesonet archive."""
    parts = []
    for city, station in AIRPORTS.items():
        query = urllib.parse.urlencode({
            "station": station, "data": "metar", "year1": 2019, "month1": 10, "day1": 1,
            "year2": datetime.now().year + 1, "month2": 1, "day2": 1, "tz": "Asia/Karachi",
            "format": "onlycomma", "latlon": "no", "missing": "M"})
        request = urllib.request.Request(f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{query}",
                                         headers={"User-Agent": "python-client"})
        with urllib.request.urlopen(request, timeout=180) as response:
            reports = pd.read_csv(io.StringIO(response.read().decode()))
        parts.append(pd.DataFrame({"city": city, "time": reports.valid, "visibility_m": reports.metar.map(visibility_m)}))
        time.sleep(5)  # the archive asks for one request at a time
    visibility = pd.concat(parts).dropna().drop_duplicates(["city", "time"])
    visibility.to_csv(VISIBILITY_FILE, index=False)
    print(f"{VISIBILITY_FILE.name}: {len(visibility)} reports")


def add_fog_inputs(table):
    angle = 2 * np.pi * (table.date + pd.Timedelta(days=1)).dt.dayofyear / 365.25
    return table.assign(next_log_rain=np.log1p(table.next_rain_sum_mm),
                        season_sin=np.sin(angle), season_cos=np.cos(angle))


def block_means(hours):
    """Average PM2.5 in each quarter of a day, from at least four hours."""
    parts = {}
    for city, info in CITIES.items():
        for sensor in info["sensors"]:
            rows = hours[hours.sensor_id == sensor]
            groups = rows.pm25.groupby([pd.to_datetime(rows.time_local.str[:10]).rename("date"),
                                        rows.time_local.str[11:13].astype(int) // 6]).agg(["mean", "size"])
            means = groups["mean"].where(groups["size"] >= 4).unstack().set_axis(BLOCKS, axis=1)
            parts[city] = parts[city].combine_first(means) if city in parts else means
    return pd.concat(parts, names=["city", "date"]).reset_index()


def fog_table():
    """One row per city and day: visibility today up to 10 pm, and tomorrow's lowest per quarter."""
    reports = pd.read_csv(VISIBILITY_FILE, parse_dates=["time"])
    parts = []
    for city, rows in reports.groupby("city"):
        day, block = rows.time.dt.normalize().rename("date"), rows.time.dt.hour // 6
        groups = rows.visibility_m.groupby([day, block]).agg(["min", "size"])
        lowest = groups["min"].where(groups["size"] >= 4).unstack().set_axis(BLOCKS, axis=1).asfreq("D")
        early = rows.time.dt.hour < 22
        seen = rows.visibility_m[early].groupby([day[early], block[early]]).min().unstack().set_axis(BLOCKS, axis=1)
        seen = np.log(seen.clip(lower=50)).add_prefix("visibility_")
        parts.append(lowest.shift(-1).join(seen).assign(city=city).reset_index())
    forecast = pd.read_csv(FORECAST_FILE, parse_dates=["date"])
    forecast["date"] -= pd.Timedelta(days=1)
    table = add_fog_inputs(pd.concat(parts).merge(forecast, on=["city", "date"]))
    return table[(table.date + pd.Timedelta(days=1)).dt.month.isin(FOG_MONTHS)]


def fog_model():
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.3))


def train_times():
    """Tomorrow's PM2.5 and fog in each quarter of the day, scored on days not learned from."""
    if not VISIBILITY_FILE.exists():
        download_visibility()
    settings = json.loads((RESULTS / "settings.json").read_text(encoding="utf-8"))["SVR"]
    table = add_features(load_merged())
    columns = feature_columns(table)
    blocks = block_means(good_hours(pd.read_csv(PM_FILE)))
    tomorrow = blocks.assign(date=blocks.date - pd.Timedelta(days=1))
    rows = table.dropna(subset=["pm25", "target"]).merge(tomorrow, on=["city", "date"], how="left")
    rows = rows.merge(blocks, on=["city", "date"], how="left", suffixes=("", "_today"))
    past = rows[rows.target_date < TEST_START].sort_values(["target_date", "city"]).reset_index(drop=True)

    def fit(data, target):
        data = data.dropna(subset=[target])
        return clone(build_pipeline(SVR(**settings))).fit(data[columns], data[target], **day_weights(SVR(), data[target]))

    parts = []
    for learn, check in tuning_splits(past.target_date):
        old, new = past.iloc[learn], past.iloc[check]
        guess = pd.DataFrame({block: fit(old, block).predict(new[columns]) for block in BLOCKS}, index=new.index)
        # The quarters are scaled so that they average to the daily forecast.
        guess = guess.mul(fit(old, "target").predict(new[columns]) / guess.mean(axis=1), axis=0)
        parts.append(new.join(guess, rsuffix="_forecast"))
    tested, results = pd.concat(parts), []
    for city, data in tested[tested.target_date.dt.month.isin(FOG_MONTHS[:5])].groupby("city"):
        for block in BLOCKS:
            both = data.dropna(subset=[block, f"{block}_today"])
            results.append({"forecast": "PM2.5", "city": city, "time": block, "days": len(both),
                            "MAE": (both[f"{block}_forecast"] - both[block]).abs().mean(),
                            "MAE_same_as_today": (both[f"{block}_today"] - both[block]).abs().mean()})

    fog, fog_models = fog_table(), {}
    for city, data in fog.groupby("city"):
        for block in BLOCKS:
            data_ = data.dropna(subset=[block])
            parts = []
            for year in range(2021, data_.date.max().year + 1):
                start, end = f"{year}-10-01", f"{year + 1}-04-01"
                old, new = data_[data_.date < start], data_[(data_.date >= start) & (data_.date < end)]
                if len(new):
                    chance = fog_model().fit(old[FOG_INPUTS], old[block] < FOG_LIMIT_M).predict_proba(new[FOG_INPUTS])[:, 1]
                    parts.append(pd.DataFrame({"chance": chance, "fog": new[block] < FOG_LIMIT_M}))
            seen = pd.concat(parts)
            likely, possible = seen.chance >= 0.5, (seen.chance >= 0.2) & (seen.chance < 0.5)
            results.append({"forecast": "Fog", "city": city, "time": block, "days": len(seen), "fog_days": seen.fog.sum(),
                            "fog_days_warned": (seen.fog & (likely | possible)).sum(),
                            "fog_when_likely": seen.fog[likely].mean(), "fog_when_possible": seen.fog[possible].mean(),
                            "fog_when_low": seen.fog[~likely & ~possible].mean()})
            fog_models[city, block] = fog_model().fit(data_[FOG_INPUTS], data_[block] < FOG_LIMIT_M)
    results = pd.DataFrame(results).round(2)
    print(results.to_string(index=False))
    results.to_csv(RESULTS / "time_of_day.csv", index=False)
    joblib.dump({"features": columns, "pm25": {block: fit(rows, block) for block in BLOCKS}, "fog": fog_models},
                MODELS / "times.joblib")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command not in ("download", "train", "tune", "times"):
        raise SystemExit("Usage: python smogcast.py download | train | tune | times")
    {"download": download, "train": train, "tune": lambda: train(score_test=False), "times": train_times}[command]()
