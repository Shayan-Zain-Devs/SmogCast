"""Clean the US monitor history and put today's live sensors on the same scale.

Run download_pm25.py first. Needs pandas and numpy.

No live PAQI sensor has usable overlap with a US monitor, because PAQI values
shifted around 22 February 2026, after both US monitors had stopped. The
correction is therefore chained through sensors that overlap with each side:

  Islamabad: PAQI -> AirGradient -> US Embassy
  Lahore:    PAQI -> AirGradient -> Clarity -> US Consulate

Each link is a power law, log(y) = a + b * log(x), tested by leaving out one
calendar month at a time.

Writes:
  data/pm25_us_daily.csv      cleaned daily means for the US monitors
  data/pm25_corrections.json  the chained correction and test errors per city
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
MIN_HOURS = 18
STUCK_HOURS = 12  # this many identical readings in a row means a stuck monitor
PAQI_SHIFT = "2026-02-22"
LIVE_WITHIN = pd.Timedelta(days=2)
US = {"Lahore": [25135], "Islamabad": [25066, 1343270]}  # in order of preference
CLARITY = 7466365


def us_daily():
    hours = pd.read_csv(DATA / "pm25_us_hourly.csv").dropna(subset="pm25")
    hours = hours.sort_values(["sensor_id", "time_local"])
    changed = hours.groupby("sensor_id").pm25.diff().ne(0)
    run_length = hours.groupby(changed.cumsum()).pm25.transform("size")
    hours = hours[(run_length < STUCK_HOURS) & (hours.pm25 > 0)]
    hours["day"] = pd.to_datetime(hours.time_local.str[:10])
    days = hours.groupby(["sensor_id", "day"]).pm25.agg(["mean", "size"])
    days = days[days["size"] >= MIN_HOURS]["mean"]
    cities = {}
    for city, sensor_ids in US.items():
        series = days[sensor_ids[0]]
        for sensor_id in sensor_ids[1:]:
            series = series.combine_first(days[sensor_id])
        cities[city] = series.rename("pm25")
    return cities


def panel_median(daily, sensor_ids, at_least):
    panel = daily[daily.columns.intersection(sensor_ids)]
    return panel.median(axis=1).where(panel.count(axis=1) >= at_least)


def fit(x, y):
    b, a = np.polyfit(np.log(x), np.log(y), 1)
    return a, b


def test_link(x, y):
    """Fit y from x and report errors on months left out of the fit."""
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    month = pair.index.to_period("M")
    predicted = pd.Series(index=pair.index, dtype=float)
    for m in month.unique():
        a, b = fit(pair.x[month != m], pair.y[month != m])
        predicted[month == m] = np.exp(a + b * np.log(pair.x[month == m]))
    a, b = fit(pair.x, pair.y)
    return {
        "a": a, "b": b, "days": len(pair), "months": int(month.nunique()),
        "from": str(pair.index[0].date()), "to": str(pair.index[-1].date()),
        "error_pct_uncorrected": 100 * float((abs(pair.x - pair.y) / pair.y).median()),
        "error_pct_corrected": 100 * float((abs(predicted - pair.y) / pair.y).median()),
        "log_rmse": float(np.sqrt(np.mean(np.log(predicted / pair.y) ** 2))),
        "x_range": [float(pair.x.min()), float(pair.x.max())],
    }


def main():
    sensors = pd.read_csv(DATA / "pm25_sensors.csv").set_index("sensor_id")
    daily = pd.read_csv(DATA / "pm25_daily.csv")
    daily["day"] = pd.to_datetime(daily.time_local.str[:10])
    daily = daily[(daily.hours >= MIN_HOURS) & (daily.pm25 > 0)]
    daily = daily.pivot_table(index="day", columns="sensor_id", values="pm25")
    last = pd.to_datetime(sensors.last_utc)
    us = us_daily()

    pd.concat(us, names=["city"]).round(2).to_csv(DATA / "pm25_us_daily.csv")

    corrections = {}
    for city in US:
        here = sensors.city == city
        live = here & (sensors.provider == "Hawanama") & (last >= last.max() - LIVE_WITHIN)
        # The Urban Unit's AirGradient network, which spans both sides of the gap.
        bridge = here & (sensors.owner == "The Urban Unit")
        live_ids = [int(i) for i in sensors.index[live]]
        paqi = panel_median(daily, live_ids, 3).loc[PAQI_SHIFT:]
        airgradient = panel_median(daily, sensors.index[bridge], 4)

        links = {"PAQI to AirGradient": test_link(paqi, airgradient)}
        if city == "Lahore":
            clarity = daily[CLARITY]
            links["AirGradient to Clarity"] = test_link(airgradient, clarity)
            links["Clarity to US"] = test_link(clarity, us[city])
        else:
            links["AirGradient to US"] = test_link(airgradient, us[city])

        a, b = 0.0, 1.0
        for link in links.values():
            a, b = link["a"] + link["b"] * a, link["b"] * b
        corrections[city] = {
            "formula": "us_scale = exp(a) * paqi_median ** b",
            "a": a, "b": b,
            # Assumes the links' errors are independent.
            "chained_log_rmse": float(np.sqrt(sum(l["log_rmse"] ** 2 for l in links.values()))),
            "valid_from": PAQI_SHIFT,
            "paqi_sensor_ids": live_ids,
            "links": links,
        }

        series = us[city]
        span = (series.index[-1] - series.index[0]).days + 1
        print(f"\n{city}: US history {series.index[0].date()} to {series.index[-1].date()}, "
              f"{len(series)} usable of {span} days")
        for name, l in links.items():
            print(f"  {name}: {l['days']} days in {l['months']} months ({l['from']} to {l['to']}), "
                  f"median error {l['error_pct_uncorrected']:.0f}% -> {l['error_pct_corrected']:.0f}%")
        print(f"  chained log RMSE {corrections[city]['chained_log_rmse']:.2f}")
        for value in (25, 50, 100, 200, 300):
            print(f"  PAQI {value} -> US scale {np.exp(a) * value ** b:.0f}")

    (DATA / "pm25_corrections.json").write_text(json.dumps(corrections, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
