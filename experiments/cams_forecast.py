"""Step 11: could the CAMS pollution forecast improve ours?

    python experiments/cams_forecast.py

This is an optimistic check, not a fair test. Open-Meteo's CAMS archive does not say when
each value was forecast, so tomorrow's values may come from runs made tomorrow.
It must not be used to train the real model. Tuning years only; the winter test
is not touched. Needs the files made by "python smogcast.py download".
"""
import sys
import urllib.parse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc
from mixing_height import SEVERE, tuning_predictions

CAMS_FILE = sc.DATA / "cams_pm25_hourly.csv"
CAMS_START, CAMS_END = "2022-08-01", "2024-10-01"  # the archive starts in August 2022


def daily_cams():
    """Daily log CAMS PM2.5 per city. Days below 3 are archive faults (14 and 15 December 2022)."""
    if not CAMS_FILE.exists():
        parts = []
        for city, info in sc.CITIES.items():
            query = urllib.parse.urlencode({
                "latitude": info["lat"], "longitude": info["lon"], "timezone": "Asia/Karachi", "hourly": "pm2_5",
                "domains": "cams_global", "start_date": CAMS_START, "end_date": CAMS_END})
            hours = sc.get_json(f"https://air-quality-api.open-meteo.com/v1/air-quality?{query}")["hourly"]
            parts.append(pd.DataFrame(hours).assign(city=city))
        pd.concat(parts).to_csv(CAMS_FILE, index=False)
    hours = pd.read_csv(CAMS_FILE).dropna()
    hours["date"] = pd.to_datetime(hours.time.str[:10])
    days = hours.groupby(["city", "date"]).pm2_5.mean()
    return np.log(days.where(days >= 3)).rename("cams_today").reset_index()


def main():
    warnings.filterwarnings("ignore")
    table = sc.add_features(sc.load_merged())
    base = sc.feature_columns(table)
    table = table.merge(daily_cams(), on=["city", "date"], how="left")
    table["cams_change"] = table.groupby("city").cams_today.shift(-1) - table.cams_today
    past = table.dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"])
    past = past[past.target_date < sc.TEST_START].reset_index(drop=True)
    splits = sc.tuning_splits(past.target_date)
    rows = past.iloc[np.concatenate([check for _, check in splits])].copy()
    rows["svr"] = tuning_predictions("SVR", past, base, splits)
    rows = rows.dropna(subset=["cams_change"])
    rows["miss"] = np.log(rows.target / rows.svr)
    print("CAMS change against SVR's miss, correlation:",
          {city: round(part.cams_change.corr(part.miss), 2) for city, part in rows.groupby("city")})

    # Method 1: correct SVR's forecast with the change CAMS expects, learned on one year and scored on the other.
    second = rows.target_date >= sc.TUNING_YEARS[2][0]
    corrected = pd.DataFrame(index=rows.index, columns=["without", "with"], dtype=float)
    for learn, check in ((rows[~second], rows[second]), (rows[second], rows[~second])):
        for version in corrected:
            def inputs(part):
                lahore = part.is_lahore.to_numpy()
                change = part.cams_change.to_numpy() * (version == "with")
                return np.column_stack([lahore, change, change * lahore])
            fitted = RidgeCV(np.logspace(-1, 3, 9)).fit(inputs(learn), learn.miss)
            corrected.loc[check.index, version] = check.svr * np.exp(fitted.predict(inputs(check)))

    # Method 2: CAMS as an input to SVR, trained only on days that have it, scored on the last tuning year.
    have = past.dropna(subset=["cams_change"])
    old, new = have[have.target_date < sc.TUNING_YEARS[2][0]], have[have.target_date >= sc.TUNING_YEARS[2][0]]
    svr = sc.build_pipeline(sc.SVR(C=30, epsilon=0.05, gamma=0.001))
    direct = pd.DataFrame({version: clone(svr).fit(old[base + extra], old.target, **sc.day_weights(sc.SVR(), old.target))
                           .predict(new[base + extra])
                           for version, extra in (("without", []), ("with", ["cams_today", "cams_change"]))}, index=new.index)

    results, random = [], np.random.default_rng(sc.SEED)
    for method, guess, part in (("correcting SVR, two years", corrected, rows), ("input to SVR, last year", direct, new)):
        errors = guess.sub(part.target, axis=0).abs()
        severe = part.target > SEVERE
        weeks = (errors["without"] - errors["with"]).groupby(part.target_date.dt.strftime("%G%V")).agg(["sum", "size"]).to_numpy()
        drawn = weeks[random.integers(0, len(weeks), (4000, len(weeks)))].sum(axis=1)
        low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
        results.append({"method": method, "days": len(part), "MAE_without": errors["without"].mean(), "MAE_with_cams": errors["with"].mean(),
                        "gain": (errors["without"] - errors["with"]).mean(), "gain_low": low, "gain_high": high,
                        "severe_days": severe.sum(), "severe_without": errors["without"][severe].mean(),
                        "severe_with_cams": errors["with"][severe].mean()})
    results = pd.DataFrame(results).round(2)
    print(results.to_string(index=False))
    results.to_csv(sc.RESULTS / "cams_forecast.csv", index=False)


if __name__ == "__main__":
    main()
