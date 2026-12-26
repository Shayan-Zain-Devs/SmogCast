"""Step 16: a fair test of the CAMS pollution forecast.

    python experiments/cams_download.py
    python experiments/cams_archive.py

Uses archived forecasts with known issue times. Today's 00 UTC run (5 am in
Pakistan) is published by about 3 pm, so it is known when we forecast at night.
Scores every model on the tuning years only. The winter test is not touched.
"""
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc
from cams_download import FOLDER
from mixing_height import SEVERE, tuning_predictions


def cams_days():
    """CAMS's own view of today and tomorrow for each city, on today's row."""
    parts = []
    for path in sorted(FOLDER.glob("*.nc")):
        with h5py.File(path) as file:
            hours = file["forecast_period"][:]
            dates = pd.to_datetime(file["forecast_reference_time"][:], unit="s")
            latitude, longitude = file["latitude"][:], file["longitude"][:]
            for city, info in sc.CITIES.items():
                near = np.abs(latitude - info["lat"]).argmin(), np.abs(longitude - info["lon"]).argmin()
                values = pd.DataFrame(file["pm2p5"][:, :, near[0], near[1]].T * 1e9, index=dates, columns=hours)
                # 0 to 18 hours ahead is today from 5 am to 11 pm, and 21 to 42 is tomorrow from 2 am to 11 pm.
                today, tomorrow = values.loc[:, 0:18].mean(axis=1), values.loc[:, 21:42]
                parts.append(pd.DataFrame({"city": city, "date": dates, "cams_tomorrow": np.log(tomorrow.mean(axis=1)),
                                           "cams_change": np.log(tomorrow.mean(axis=1) / today),
                                           "cams_highest": np.log(tomorrow.max(axis=1))}))
    return pd.concat(parts).drop_duplicates(["city", "date"])


def main():
    warnings.filterwarnings("ignore")
    cams = cams_days()
    table = sc.add_features(sc.load_merged())
    base = sc.feature_columns(table)
    past = table.merge(cams, on=["city", "date"], how="left").dropna(subset=["pm25", "target"]).sort_values(["target_date", "city"])
    past = past[past.target_date < sc.TEST_START].reset_index(drop=True)
    print(f"{past.cams_change.notna().mean():.0%} of days have a CAMS forecast")
    splits = sc.tuning_splits(past.target_date)
    checked = past.iloc[np.concatenate([check for _, check in splits])]
    truth, severe = checked.target.to_numpy(), checked.target.to_numpy() > SEVERE
    week, random = checked.target_date.dt.strftime("%G%V").to_numpy(), np.random.default_rng(sc.SEED)
    versions = {"now": [], "change": ["cams_change"], "all three": ["cams_tomorrow", "cams_change", "cams_highest"]}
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
    pd.DataFrame(results).round(2).to_csv(sc.RESULTS / "cams_archive.csv", index=False)


if __name__ == "__main__":
    main()
