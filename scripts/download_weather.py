"""Download daily weather for Lahore and Islamabad from Open-Meteo.

Uses the ERA5 reanalysis for every date, so the series is consistent over the
years. ERA5 runs about five days behind; incomplete days are left out.
Open-Meteo has no ERA5 mixing height for 2024-01-01 to 2024-07-01, so those
columns are blank then.
Needs pandas and numpy, but no API key.

Weather data by Open-Meteo.com (CC BY 4.0), from Copernicus ERA5.

Writes data/weather_daily.csv, one row per city and local calendar day.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "weather_daily.csv"
API = "https://archive-api.open-meteo.com/v1/archive?"
START = "2019-05-01"  # a few weeks before the first PM2.5 reading
# Locations of the US monitors.
CITIES = {"Lahore": (31.560078, 74.33589), "Islamabad": (33.7235, 73.11822)}
HOURLY = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
          "surface_pressure", "wind_speed_10m", "wind_direction_10m",
          "boundary_layer_height"]


def fetch(job):
    city, start, end = job
    lat, lon = CITIES[city]
    url = API + urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "hourly": ",".join(HOURLY), "models": "era5",
        "timezone": "Asia/Karachi", "wind_speed_unit": "ms"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                hours = pd.DataFrame(json.load(response)["hourly"])
            hours.insert(0, "city", city)
            return hours
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500 or attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
        time.sleep(15 * (attempt + 1))


def to_daily(hours):
    hours = hours.dropna(subset=[c for c in HOURLY if c != "boundary_layer_height"]).copy()
    hours["date"] = hours.time.str[:10]
    # Average wind as a vector: 350 and 10 degrees average to 0, not 180.
    # u is the eastward part and v the northward part of the flow.
    angle = np.radians(hours.wind_direction_10m)
    hours["u"] = -hours.wind_speed_10m * np.sin(angle)
    hours["v"] = -hours.wind_speed_10m * np.cos(angle)
    daily = hours.groupby(["city", "date"]).agg(
        hours=("time", "size"),
        temp_mean_c=("temperature_2m", "mean"),
        temp_min_c=("temperature_2m", "min"),
        temp_max_c=("temperature_2m", "max"),
        humidity_mean_pct=("relative_humidity_2m", "mean"),
        dew_point_mean_c=("dew_point_2m", "mean"),
        rain_sum_mm=("precipitation", "sum"),
        pressure_mean_hpa=("surface_pressure", "mean"),
        wind_speed_mean_ms=("wind_speed_10m", "mean"),
        wind_speed_max_ms=("wind_speed_10m", "max"),
        wind_u_mean_ms=("u", "mean"),
        wind_v_mean_ms=("v", "mean"),
        mixing_height_mean_m=("boundary_layer_height", "mean"),
        mixing_height_min_m=("boundary_layer_height", "min"),
        mixing_height_max_m=("boundary_layer_height", "max"),
        mixing_hours=("boundary_layer_height", "count"),
    )
    mixing = [c for c in daily.columns if c.startswith("mixing_height")]
    daily.loc[daily.mixing_hours < 24, mixing] = np.nan
    daily = daily[daily.hours == 24].drop(columns=["hours", "mixing_hours"])
    from_direction = np.degrees(np.arctan2(-daily.wind_u_mean_ms, -daily.wind_v_mean_ms)) % 360
    daily.insert(daily.columns.get_loc("wind_u_mean_ms"), "wind_from_deg", from_direction)
    return daily.round(2)


def main():
    today = datetime.now(timezone(timedelta(hours=5))).date().isoformat()
    jobs = [(city, max(START, f"{year}-01-01"), min(today, f"{year}-12-31"))
            for city in CITIES for year in range(int(START[:4]), int(today[:4]) + 1)]
    with ThreadPoolExecutor(4) as pool:
        daily = to_daily(pd.concat(pool.map(fetch, jobs)))
    OUT.parent.mkdir(exist_ok=True)
    daily.to_csv(OUT)
    for city, rows in daily.groupby("city"):
        dates = pd.to_datetime(rows.index.get_level_values("date"))
        missing = (dates.max() - dates.min()).days + 1 - len(dates)
        print(f"{city}: {len(dates)} days, {dates.min().date()} to {dates.max().date()}, "
              f"{missing} missing")


if __name__ == "__main__":
    main()
