"""Step 13: how often the "likely" range holds.

    python experiments/forecast_range.py

Compares the first range, taken from the 2026 replay, with one taken from the
model's past misses. Each past-miss range uses only days before the ones it is
checked on. Needs "python smogcast.py download".
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc
from hazard_alarm import MODEL, fit_svr


def main():
    warnings.filterwarnings("ignore")
    table = sc.add_features(sc.load_merged())
    columns = sc.feature_columns(table)
    rows = table.dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"])
    past = rows[rows.target_date < sc.TEST_START].reset_index(drop=True)
    test = rows[(rows.target_date >= sc.TEST_START) & (rows.target_date <= sc.TEST_END)]
    replay = pd.read_csv(sc.RESULTS / "live_replay.csv").rename(columns={"actual": "target"}).dropna()
    first = (replay.target / replay.forecast).groupby(replay.city).quantile([0.1, 0.9]).unstack()

    def with_range(old, new, forecast):
        low, high = sc.likely_range(forecast, sc.past_misses(MODEL, old, columns))
        return new[["city", "target"]].assign(forecast=forecast, low=low, high=high)

    tuning = pd.concat(with_range(past.iloc[a], past.iloc[b], fit_svr(past.iloc[a], columns).predict(past.iloc[b][columns]))
                       for a, b in sc.tuning_splits(past.target_date))
    winter = with_range(past, test, fit_svr(past, columns).predict(test[columns]))
    results = []
    for where, data in (("tuning years", tuning), ("winter 2024-25", winter),
                        ("live replay 2026", with_range(past, replay, replay.forecast.to_numpy()))):
        for name, low, high in (("from the replay", data.forecast * data.city.map(first[0.1]), data.forecast * data.city.map(first[0.9])),
                                ("from past misses", data.low, data.high)):
            held = data.target.between(low, high)
            for city, part in [("both", data), *data.groupby("city")]:
                index = data.city.eq(city) | (city == "both")
                results.append({"data": where, "range": name, "city": city, "days": len(part), "held": held[index].sum(),
                                "share": round(held[index].mean(), 3), "above": (data.target > high)[index].sum(),
                                "high_over_low": round(np.median((high / low)[index]), 2)})
    results = pd.DataFrame(results)
    print(results.to_string(index=False))
    results.to_csv(sc.RESULTS / "forecast_range.csv", index=False)


if __name__ == "__main__":
    main()
