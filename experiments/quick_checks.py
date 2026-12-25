"""Step 15: smaller ideas for lowering the error, and how far it could fall.

    python experiments/quick_checks.py

Tries one change at a time to the chosen SVR, on the tuning years only. "Actual
weather" uses tomorrow's real weather, so it leaks and only shows a limit.
"""
import sys
import urllib.parse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc

WIND_FILE = sc.DATA / "wind_forecast_8_cities.csv"
PLACES = {"Amritsar": (31.63, 74.87), "Ludhiana": (30.9, 75.85), "Multan": (30.2, 71.5), "Faisalabad": (31.4, 73.1),
          "Sargodha": (32.1, 72.7), "Sialkot": (32.5, 74.5), "Peshawar": (34.0, 71.5), "Delhi": (28.6, 77.2)}
WEIGHTS = {"double above 125.4": lambda t: np.where(t > 125.4, 2.0, 1.0), "square root": lambda t: np.sqrt(t / t.mean()),
           "in proportion": lambda t: t / t.mean()}


def wind_around():
    """Tomorrow's wind in eight places around the two cities, from the same 48-hour-old forecasts."""
    if not WIND_FILE.exists():
        parts = []
        for start, end in sc.year_ranges():
            query = urllib.parse.urlencode({
                "latitude": ",".join(str(a) for a, _ in PLACES.values()), "longitude": ",".join(str(b) for _, b in PLACES.values()),
                "start_date": start, "end_date": end, "models": "jma_gsm", "timezone": "Asia/Karachi", "wind_speed_unit": "ms",
                "hourly": "wind_speed_10m_previous_day2,wind_direction_10m_previous_day2"})
            answer = sc.get_json(f"https://previous-runs-api.open-meteo.com/v1/forecast?{query}")
            parts += [pd.DataFrame(place["hourly"]).assign(place=name) for name, place in zip(PLACES, answer)]
        pd.concat(parts).to_csv(WIND_FILE, index=False)
    hours = pd.read_csv(WIND_FILE)
    hours["date"] = pd.to_datetime(hours.time.str[:10]) - pd.Timedelta(days=1)
    speed, angle = hours.wind_speed_10m_previous_day2, np.radians(hours.wind_direction_10m_previous_day2)
    hours["u"], hours["v"] = -speed * np.sin(angle), -speed * np.cos(angle)
    wide = hours.groupby(["date", "place"])[["u", "v"]].mean().unstack()
    wide.columns = [f"wind_{a}_{b}" for a, b in wide.columns]
    return wide


def evening_details():
    """How the day is ending, in more detail than the present inputs."""
    hours = sc.good_hours(pd.read_csv(sc.PM_FILE))
    sensors = {sensor: city for city, info in sc.CITIES.items() for sensor in info["sensors"]}
    hours = hours.assign(city=hours.sensor_id.map(sensors), date=pd.to_datetime(hours.time_local.str[:10]),
                         hour=hours.time_local.str[11:13].astype(int), log_pm=np.log(hours.pm25.clip(lower=1)))
    table = hours.pivot_table(index=["city", "date"], columns="hour", values="log_pm")
    details = pd.DataFrame({"end_last": table[[22, 23]].mean(axis=1), "end_evening": table[[18, 19, 20]].mean(axis=1),
                            "end_midday": table[list(range(11, 17))].mean(axis=1), "end_night": table[list(range(6))].mean(axis=1),
                            "end_highest": table.max(axis=1)})
    details["end_slope"] = details.end_last - details.end_evening
    details["end_against_yesterday"] = details.end_last - details.groupby("city").end_last.shift(1)
    return details


def forecasts(past, columns, splits, C=30, gamma=0.001, epsilon=0.05, weights="double above 125.4", change=False, by_city=False, keep=1, seed=0):
    parts = []
    for learn, check in splits:
        if keep < 1:
            learn = np.random.default_rng(seed).choice(learn, int(len(learn) * keep), replace=False)
        old, new = past.iloc[learn], past.iloc[check]
        predicted = pd.Series(0.0, new.index)
        for cities in ([["Lahore"], ["Islamabad"]] if by_city else [list(sc.CITIES)]):
            a, b = old[old.city.isin(cities)], new[new.city.isin(cities)]
            model = sc.build_pipeline(SVR(C=C, gamma=gamma, epsilon=epsilon))
            model.fit(a[columns], a.target / a.pm25 if change else a.target, model__sample_weight=WEIGHTS[weights](a.target.to_numpy()))
            predicted[b.index] = model.predict(b[columns]) * (b.pm25 if change else 1)
        parts.append(predicted.to_numpy())
    return np.concatenate(parts)


def main():
    warnings.filterwarnings("ignore")
    table = sc.add_features(sc.load_merged())
    base = sc.feature_columns(table)
    today = [c for c in base if c in pd.read_csv(sc.WEATHER_FILE, nrows=1).columns]
    actual = [f"actual_{c}" for c in today]
    table[actual] = table.groupby("city")[today].shift(-1)
    details, wind = evening_details(), wind_around()
    table = table.merge(details.reset_index(), on=["city", "date"], how="left").merge(wind.reset_index(), on="date", how="left")
    past = table.dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"])
    past = past[past.target_date < sc.TEST_START].reset_index(drop=True)
    splits = sc.tuning_splits(past.target_date)
    checked = past.iloc[np.concatenate([check for _, check in splits])]
    truth, week = checked.target.to_numpy(), checked.target_date.dt.strftime("%G%V").to_numpy()
    no_forecast = [c for c in base if not c.startswith("next_")]

    ideas = {"now": {}, "change from today": {"change": True}, "one model per city": {"by_city": True},
             "more detail on the evening": {"columns": base + list(details)}, "wind in 8 places": {"columns": base + list(wind)},
             "weights: square root": {"weights": "square root"}, "weights: in proportion": {"weights": "in proportion"}}
    ideas |= {f"C={C}, gamma={g}": {"C": C, "gamma": g} for C, g in ((10, 0.002), (100, 0.001), (300, 0.001), (100, 0.0003), (300, 0.0003), (1000, 0.0003), (1000, 0.0001))}
    ideas |= {f"epsilon={e}": {"epsilon": e} for e in (0.02, 0.1)}
    ideas |= {"no weather forecast": {"columns": no_forecast}, "actual weather (leaks, limit only)": {"columns": no_forecast + actual}}
    ideas |= {f"{keep:.0%} of the training days, draw {seed + 1}": {"keep": keep, "seed": seed} for keep in (0.25, 0.5, 0.75) for seed in range(6)}
    errors = Parallel(6)(delayed(forecasts)(past, **{"columns": base, "splits": splits, **idea}) for idea in ideas.values())
    errors = [np.abs(predicted - truth) for predicted in errors]
    results = []
    for name, error in zip(ideas, errors):
        gain = pd.Series(errors[0] - error).groupby(week).agg(["sum", "size"]).to_numpy()
        drawn = gain[np.random.default_rng(sc.SEED).integers(0, len(gain), (4000, len(gain)))].sum(axis=1)
        low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
        results.append({"idea": name, "tuning_MAE": error.mean(), "severe_days_MAE": error[truth > 225.4].mean(),
                        "gain": gain[:, 0].sum() / gain[:, 1].sum(), "gain_low": low, "gain_high": high})
    results = pd.DataFrame(results)
    results["idea"] = results.idea.str.replace(r", draw \d", "", regex=True)
    results = results.groupby("idea", sort=False).mean().round(2).reset_index()
    print(results.to_string(index=False))
    results.to_csv(sc.RESULTS / "quick_checks.csv", index=False)


if __name__ == "__main__":
    main()
