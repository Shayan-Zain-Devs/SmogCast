"""Step 17: should the model also learn from the live sensors?

    python experiments/live_training.py download
    python experiments/live_training.py

The model learned from US monitors, which have stopped. This adds days measured
by the live sensors, on the US scale, and forecasts September to December 2026
month by month. Each month's model has seen only earlier days.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc
from more_cities import extra_days

FILE = sc.DATA / "live_sensors_hourly.csv"
FIRST, LAST = "2026-02-22", "2026-12-24"  # the present sensors start on the first day
MODEL = sc.build_pipeline(SVR(C=30, epsilon=0.05, gamma=0.001))


def corrections():
    return json.loads((sc.RESULTS / "pm25_corrections.json").read_text(encoding="utf-8"))


def download():
    env = (sc.ROOT / ".env").read_text(encoding="utf-8").splitlines()
    key = next(line.split("=", 1)[1].strip() for line in env if line.startswith("OPENAQ_API_KEY="))
    parts = [pd.read_csv(FILE)] if FILE.exists() else []
    have = set(parts[0].sensor_id) if parts else set()
    for city, correction in corrections().items():
        for sensor in correction["paqi_sensor_ids"]:
            if sensor in have:
                continue
            began = time.time()
            try:
                rows = sc.openaq_hours((sensor, (FIRST, LAST), key), attempts=4)
            except (RuntimeError, OSError) as error:
                print(city, sensor, error, flush=True)
                continue
            parts.append(pd.DataFrame(rows, columns=["sensor_id", "time_local", "pm25"]).assign(city=city))
            pd.concat(parts).to_csv(FILE, index=False)
            print(city, sensor, len(rows), flush=True)
            time.sleep(max(0, 10 - (time.time() - began)))  # stay under 60 requests a minute


def sensor_days():
    """Daily PM2.5 on the US scale, and how each day ended, as the webpage works them out."""
    hours, days = pd.read_csv(FILE), []
    hours["time"] = pd.to_datetime(hours.time_local.str[:19])
    for city, correction in corrections().items():
        table = hours[(hours.city == city) & (hours.pm25 > 0)].pivot_table(index="time", columns="sensor_id", values="pm25")

        def on_us_scale(values):
            median = values.median(axis=1).where(values.notna().sum(axis=1) >= 3)
            return np.exp(correction["a"]) * median ** correction["b"]

        day, late = table.groupby(table.index.normalize()), table[table.index.hour >= 21]
        whole = day.mean().where(day.count() >= 18)
        late = late.groupby(late.index.normalize())
        ending = late.mean().where((late.count() >= 2) & whole.notna())
        level = on_us_scale(whole)
        days.append(pd.DataFrame({"city": city, "pm25": level, "late_log_ratio": np.log(on_us_scale(ending) / level)}).rename_axis("date").reset_index())
    return pd.concat(days).dropna(subset="pm25")


def main():
    warnings.filterwarnings("ignore")
    merged, live = sc.load_merged(), sensor_days()
    columns = sc.feature_columns(sc.add_features(merged))
    old = sc.add_features(merged).dropna(subset=["pm25", "target"])
    old = old[old.target_date < FIRST]
    recent = merged[merged.date >= FIRST].drop(columns=["pm25", "late_log_ratio"]).merge(live, on=["city", "date"], how="left")
    recent = sc.add_features(recent.sort_values(["city", "date"])).dropna(subset=["pm25", "target"])
    print(recent.groupby("city").size().to_string(), "\n")

    # How much sensor days count, and whether to use step 14's version (Peshawar's days, and learning the change from today).
    versions = {"US monitors only": (0, False), "sensor days count fully": (1, False), "sensor days count double": (2, False),
                "sensor days count 4 times": (4, False), "step 14": (0, True), "step 14, sensor days count fully": (1, True)}
    peshawar = extra_days(sc.add_features(merged)).query("city == 'Peshawar'")
    parts = []
    for month in pd.period_range("2026-09", "2026-12", freq="M"):
        start = max(month.start_time, pd.Timestamp("2026-09-13"))
        check = recent[(recent.target_date >= start) & (recent.target_date <= month.end_time)]
        part = check[["city", "target_date", "target"]].assign(**{sc.BASELINE: check.pm25})
        seen = recent[recent.target_date < start]
        for name, (share, step14) in versions.items():
            history = pd.concat([old, peshawar]) if step14 else old
            rows = pd.concat([history, seen]) if share else history
            weights = sc.day_weights(MODEL.regressor.named_steps["model"], rows.target)["model__sample_weight"]
            weights = weights * np.where(np.arange(len(rows)) < len(history), 1, share)
            target = rows.target / rows.pm25 if step14 else rows.target
            part[name] = clone(MODEL).fit(rows[columns], target, model__sample_weight=weights).predict(check[columns])
            if step14:
                part[name] *= check.pm25
        parts.append(part)
    tested = pd.concat(parts)
    week, results = tested.target_date.dt.strftime("%G%V"), []
    for city in ("both", *sc.CITIES):
        rows = tested.city.eq(city) | (city == "both")
        first = (tested["US monitors only"] - tested.target).abs()
        for name in (sc.BASELINE, *versions):
            error = (tested[name] - tested.target).abs()
            gain = (first - error)[rows].groupby(week[rows]).agg(["sum", "size"]).to_numpy()
            drawn = gain[np.random.default_rng(sc.SEED).integers(0, len(gain), (4000, len(gain)))].sum(axis=1)
            low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
            results.append({"city": city, "learned_from": name, "days": rows.sum(), "MAE": error[rows].mean(), "bias": (tested[name] - tested.target)[rows].mean(),
                            "gain": gain[:, 0].sum() / gain[:, 1].sum(), "gain_low": low, "gain_high": high})
    results = pd.DataFrame(results).round(2)
    print(results.to_string(index=False))
    results.to_csv(sc.RESULTS / "live_training.csv", index=False)


if __name__ == "__main__":
    download() if sys.argv[1:] == ["download"] else main()
