"""SmogCast webpage: current air quality, tomorrow's forecast, and a track record.

    streamlit run webpage.py     open the page
    python webpage.py            only save tomorrow's forecast (run after 10 pm)

Live readings come from low-cost PAQI sensors, corrected to the scale of the US
monitors the model learned from (results/pm25_corrections.json). A forecast is
saved once, before its day begins, and never changed. Only the actual value is
added later. Saved forecasts: data/live_forecasts.csv
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import smogcast as sc

LOG = sc.DATA / "live_forecasts.csv"
LOG_COLUMNS = ["city", "target_date", "issued_at", "pm25_last_24h", "forecast", "low", "high", "actual"]
REPLAY = sc.RESULTS / "live_replay.csv"
SAVE_FROM_HOUR = 22  # earlier forecasts are shown but not saved, because they are less accurate
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation",
             "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
COLORS = {"Lahore": "#f47230", "Islamabad": "#257de0"}
# US EPA 2024 limits: highest PM2.5, highest AQI, name, colour
CATEGORIES = [(9.0, 50, "Good", "#2e9e4f"), (35.4, 100, "Moderate", "#d9a400"),
              (55.4, 150, "Unhealthy for sensitive groups", "#ef7d1a"),
              (125.4, 200, "Unhealthy", "#d93a3a"), (225.4, 300, "Very unhealthy", "#8a3f97"),
              (325.4, 500, "Hazardous", "#7e0023")]


def now():
    return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)


def aqi(pm25):
    """AQI number, category name and colour for a PM2.5 level."""
    pm25, low_pm, low_aqi = np.floor(pm25 * 10) / 10, 0.0, 0
    for high_pm, high_aqi, name, color in CATEGORIES:
        if pm25 <= high_pm or name == "Hazardous":
            value = low_aqi + (pm25 - low_pm) / (high_pm - low_pm) * (high_aqi - low_aqi)
            return min(500, round(value)), name, color
        low_pm, low_aqi = high_pm + 0.1, high_aqi + 1


def aqi_text(pm25):
    return "500+" if pm25 > 325.4 else str(aqi(pm25)[0])


# --------------------------------------------------------------- live data

def corrected(table, correction, axis=1):
    """Median of the sensors on the US monitor scale. Needs at least 3 sensors."""
    median = table.median(axis=axis).where(table.notna().sum(axis=axis) >= 3)
    return np.exp(correction["a"]) * median ** correction["b"]


def last_day(sensors, correction, end):
    """The 24 hours before a moment, and its last three hours compared with them."""
    window = sensors[(sensors.index >= end - pd.Timedelta(hours=24)) & (sensors.index < end)]
    late = window[window.index >= end - pd.Timedelta(hours=3)]
    whole = window.mean().where(window.count() >= 18)
    late = late.mean().where((late.count() >= 2) & whole.notna())
    level, late = corrected(pd.DataFrame([whole, late]), correction)
    return level, np.log(late / level)


def late_ratio(sensors, correction, end):
    """How today is ending, as if it were already midnight.

    Pollution has a daily rhythm, so a reading before midnight is adjusted by
    how the same hour compared with midnight on the past days.
    """
    midnight = end.normalize()
    usual = [last_day(sensors, correction, midnight - pd.Timedelta(days=d))[1]
             - last_day(sensors, correction, end - pd.Timedelta(days=d + 1))[1] for d in range(7)]
    return last_day(sensors, correction, end)[1] + np.nanmean(usual)


def fetch_sensors(corrections, start):
    env = (sc.ROOT / ".env").read_text(encoding="utf-8").splitlines()
    key = next(line.split("=", 1)[1].strip() for line in env if line.startswith("OPENAQ_API_KEY="))
    today = f"{now():%Y-%m-%d}"
    waiting = [sensor for c in corrections.values() for sensor in c["paqi_sensor_ids"]]
    total, rows = len(waiting), []

    def ask(sensor):
        try:
            return sc.openaq_hours((sensor, (start, today), key), attempts=1)
        except (RuntimeError, OSError):
            return None

    # OpenAQ allows 60 requests a minute and sometimes fails briefly, so only
    # the sensors that did not answer are asked again.
    for pause in (0, 5, 60):
        time.sleep(pause)
        with ThreadPoolExecutor(3) as pool:
            answers = list(pool.map(ask, waiting))
        rows += [row for answer in answers if answer for row in answer]
        waiting = [sensor for sensor, answer in zip(waiting, answers) if answer is None]
        if len(waiting) <= total / 10:
            break
    if len(waiting) > total / 3:
        raise RuntimeError(f"{len(waiting)} of {total} live sensors did not answer")
    hours = pd.DataFrame(rows, columns=["sensor_id", "time", "pm25"])
    hours["time"] = pd.to_datetime(hours.time.str[:19])
    return hours[hours.pm25 > 0].pivot_table(index="time", columns="sensor_id", values="pm25")


def match_era5(live, era5):
    """Shift live weather by its average gap to ERA5, which the model learned from.

    ERA5 is about 5 days late, so the gap is measured on 60 days ending a week ago.
    """
    cities = []
    for city in live.index.unique("city"):
        now_, past = live.loc[city], era5.loc[city]
        gap = (past - now_).rolling("60D", min_periods=20).mean().shift(7, freq="D").reindex(now_.index)
        fixed = now_ + gap
        rain = fixed.columns[fixed.columns.str.contains("rain")]
        fixed[rain] = now_[rain]
        for column in fixed.columns[fixed.columns.str.contains("speed|mixing")]:
            fixed[column] = fixed[column].clip(lower=0)
        cities.append(fixed.assign(city=city).reset_index())
    return pd.concat(cities, ignore_index=True)


def fetch_weather(today):
    start = f"{today - pd.Timedelta(days=80):%Y-%m-%d}"
    utc_today = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"
    tomorrow = f"{today + pd.Timedelta(days=1):%Y-%m-%d}"
    every = VARIABLES + ["dew_point_2m", "boundary_layer_height"]
    sources = [("https://api.open-meteo.com/v1/forecast", "best_match", every, "", (start, f"{today:%Y-%m-%d}")),
               ("https://archive-api.open-meteo.com/v1/archive", "era5", every, "", (start, utc_today)),
               ("https://previous-runs-api.open-meteo.com/v1/forecast", "jma_gsm", VARIABLES,
                "_previous_day2", (tomorrow, tomorrow))]
    jobs = [(*s[:4], city, s[4]) for s in sources for city in sc.CITIES]
    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(sc.open_meteo_hours, jobs))
    tables = []
    for i, prefix in enumerate(["", "", "next_"]):
        daily = sc.daily_weather(pd.concat(parts[2 * i:2 * i + 2]), prefix)
        tables.append(daily.rename(index=pd.Timestamp, level="date"))
    return match_era5(tables[0], tables[1]), tables[2].reset_index()


# --------------------------------------------------------------- forecasts

def read_log():
    if not LOG.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(LOG, parse_dates=["target_date", "issued_at"])


def forecast_range():
    """How far actual values fell from forecasts in the 2026 replay, middle 80%."""
    replay = pd.read_csv(REPLAY)
    return (replay.actual / replay.forecast).groupby(replay.city).quantile([0.1, 0.9]).unstack()


def update():
    """Read the sensors, forecast tomorrow, save it if due, and add past actuals."""
    corrections = json.loads((sc.RESULTS / "pm25_corrections.json").read_text(encoding="utf-8"))
    log, clock = read_log(), now()
    today = clock.normalize()
    waiting = log[log.actual.isna()].target_date
    start = min([today - pd.Timedelta(days=9), *waiting[waiting >= today - pd.Timedelta(days=35)]])
    hours = fetch_sensors(corrections, f"{start:%Y-%m-%d}")
    weather, issued = fetch_weather(today)
    issued["date"] -= pd.Timedelta(days=1)

    current, daily = {}, []
    for city, correction in corrections.items():
        sensors = hours.reindex(columns=correction["paqi_sensor_ids"]).dropna(how="all")
        hourly = corrected(sensors, correction).dropna()
        by_day = sensors.groupby(sensors.index.normalize())
        days = corrected(by_day.mean().where(by_day.count() >= 18), correction)
        end = hourly.index[-1] + pd.Timedelta(hours=1)
        last_24h, _ = last_day(sensors, correction, end)
        spread = np.exp(correction["chained_log_rmse"])
        current[city] = {"time": end, "pm25": hourly.iloc[-1],
                         "sensors": int(sensors.loc[hourly.index[-1]].notna().sum()),
                         "last_24h": last_24h, "spread": spread}
        finished = days[days.index < today].dropna()
        # Today is not over, so the last 24 hours stand in for it.
        daily.append(pd.concat([finished, pd.Series({today: last_24h})]).rename("pm25")
                     .rename_axis("date").reset_index().assign(
                         city=city, late_log_ratio=late_ratio(sensors, correction, end)))
        if clock.hour >= 3 or today - finished.index.max() > pd.Timedelta(days=1):
            rows = (log.city == city) & log.actual.isna()
            log.loc[rows, "actual"] = log.target_date[rows].map(finished.round(1))

    merged = weather[weather.date >= today - pd.Timedelta(days=9)]
    for table in (pd.concat(daily), issued):
        merged = merged.merge(table, on=["city", "date"], how="left", validate="one_to_one")
    saved = joblib.load(sc.MODELS / "smogcast.joblib")
    rows = sc.add_features(merged)
    rows = rows[rows.date == today].set_index("city")

    ranges, new = forecast_range(), []
    for city, reading in current.items():
        inputs = rows.loc[[city], saved["features"]]
        # The pipeline can fill mixing height. Anything else missing means no forecast.
        needed = inputs.loc[:, ~inputs.columns.str.contains("mixing")]
        fresh = clock - reading["time"] <= pd.Timedelta(hours=6)
        if needed.isna().any(axis=None) or not fresh:
            continue
        value = float(saved["model"].predict(inputs)[0])
        reading["forecast"] = {"city": city, "target_date": today + pd.Timedelta(days=1),
                               "issued_at": clock.floor("s"), "pm25_last_24h": round(reading["last_24h"], 1),
                               "forecast": round(value, 1), "low": round(value * ranges.loc[city, 0.1], 1),
                               "high": round(value * ranges.loc[city, 0.9], 1), "actual": np.nan}
        already = ((log.city == city) & (log.target_date == today + pd.Timedelta(days=1))).any()
        # The clock is read again, because downloading could run past midnight.
        if clock.hour >= SAVE_FROM_HOUR and not already and now().normalize() == today:
            new.append(reading["forecast"])
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True) if len(log) else pd.DataFrame(new)
    if len(log):
        temporary = LOG.with_suffix(".tmp")
        log[LOG_COLUMNS].to_csv(temporary, index=False)
        temporary.replace(LOG)
    return current, clock


# -------------------------------------------------------------------- page

def chip(pm25):
    _, name, color = aqi(pm25)
    return (f"<span style='background:{color};color:white;padding:2px 10px;border-radius:10px;"
            f"font-size:0.85rem'>{name}</span>")


def chart(data, city, actual_name):
    """Forecast against actual, with a gap wherever a day is missing."""
    data = data.set_index("target_date")[["forecast", "actual"]].asfreq("D")
    long = data.rename(columns={"forecast": "Forecast", "actual": actual_name})
    long = long.rename_axis("day").reset_index().melt("day", var_name="line", value_name="pm25")
    base = alt.Chart(long).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b %Y", grid=False, labelAngle=0, tickCount=6)),
        y=alt.Y("pm25:Q", title="PM2.5 (µg/m³, daily average)"),
        color=alt.Color("line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Forecast", actual_name], range=[COLORS[city], "#191919"])),
        tooltip=[alt.Tooltip("day:T", title="Day", format="%d %b %Y"), alt.Tooltip("line:N", title="Line"),
                 alt.Tooltip("pm25:Q", title="PM2.5", format=".0f")])
    return (base.mark_line(strokeWidth=2) + base.mark_circle(size=90 if len(data) < 40 else 25)).properties(height=320)


def errors(data):
    return f"{(data.forecast - data.actual).abs().mean():.1f}"


@st.cache_data(ttl=1800, show_spinner="Reading the live sensors…")
def cached_update():
    return update()


def page():
    st.set_page_config(page_title="SmogCast", page_icon="🌫️", layout="wide")
    st.title("SmogCast")
    st.write("Air quality now, and a forecast for tomorrow, in Lahore and Islamabad.")
    # The live part is slow, so it fills in after the rest of the page is shown.
    live, track, rest = st.container(), st.container(), st.container()
    with rest:
        show_replay()
    with live:
        show_live()
    with track:
        show_track_record()


def show_live():
    try:
        current, clock = cached_update()
    except Exception as error:  # the rest of the page still works without live data
        st.error(f"Live data is not available right now ({type(error).__name__}). Please try again later.")
        return
    log = read_log()
    for column, (city, reading) in zip(st.columns(2), current.items()):
        with column, st.container(border=True):
            st.subheader(city)
            left, right = st.columns(2)
            pm, spread = reading["pm25"], reading["spread"]
            left.metric("AQI now (estimate)", aqi_text(pm))
            left.markdown(chip(pm), unsafe_allow_html=True)
            left.caption(f"Likely between {aqi_text(pm / spread)} and {aqi_text(pm * spread)}. "
                         f"PM2.5 about {pm:.0f} µg/m³. "
                         f"Hour ending {reading['time']:%d %b, %I:%M %p}, {reading['sensors']} sensors.")
            if clock - reading["time"] > pd.Timedelta(hours=6):
                left.warning("These readings are more than 6 hours old.")
            tomorrow = clock.normalize() + pd.Timedelta(days=1)
            kept = log[(log.city == city) & (log.target_date == tomorrow)]
            shown = kept.iloc[0] if len(kept) else reading.get("forecast")
            if shown is None:
                right.info("No forecast right now, because some of the data it needs is missing.")
                continue
            right.metric(f"Forecast for {tomorrow:%a %d %b}", f"AQI {aqi_text(shown['forecast'])}")
            right.markdown(chip(shown["forecast"]), unsafe_allow_html=True)
            right.caption(f"Average for the day, PM2.5 about {shown['forecast']:.0f} µg/m³. "
                          f"8 in 10 days should land between AQI {aqi_text(shown['low'])} and {aqi_text(shown['high'])}. "
                          + (f"Saved {shown['issued_at']:%d %b, %I:%M %p}." if len(kept)
                             else "Early estimate. The final one is saved after 10 PM."))

    st.info("**How sure are these numbers?** The live sensors are low-cost. After our correction they are "
            "typically off by about 30%, so treat the AQI as an estimate and look at the range.")


def show_track_record():
    log = read_log()
    st.header("Track record: forecasts saved before the day")
    st.write("Each forecast here was written down before its day began and has not been changed since. "
             "The actual value comes from the corrected live sensors.")
    if log.empty:
        st.write("No forecasts have been saved yet. The first will be saved after 10 PM.")
    else:
        done = log.dropna(subset=["actual"])
        if done.empty:
            st.write("No forecast day has finished yet, so there is nothing to compare so far.")
        for city, rows in done.groupby("city"):
            st.markdown(f"**{city}** (average error {errors(rows)} µg/m³ over {len(rows)} days)")
            st.altair_chart(chart(rows, city, "Actual (live sensors)"), width="stretch")
        table = log.sort_values(["target_date", "city"], ascending=[False, True])
        st.dataframe(table[["target_date", "city", "forecast", "low", "high", "actual", "issued_at"]].assign(
            target_date=table.target_date.dt.strftime("%d %b %Y"),
            issued_at=table.issued_at.dt.strftime("%d %b %Y, %I:%M %p"),
            actual=table.actual.map(lambda v: "waiting" if pd.isna(v) else f"{v:.1f}")).rename(columns={
                "target_date": "Day", "city": "City", "forecast": "Forecast PM2.5", "low": "Low", "high": "High",
                "actual": "Actual PM2.5", "issued_at": "Saved at"}), hide_index=True, width="stretch")


def show_replay():
    st.header("Replay of past days (not real forecasts)")
    st.warning("A replay shows what the model **would have** said on days that had already happened. "
               "The model had not learned from these days, but nothing here was published in advance.")
    choices = {"September to December 2026, live sensors": (REPLAY, "Actual (live sensors)"),
               "October 2024 onwards, US monitors": (sc.RESULTS / "test_predictions.csv", "Actual (US monitor)")}
    left, right = st.columns([2, 1])
    choice = left.selectbox("Period", list(choices))
    city = right.selectbox("City", list(sc.CITIES))
    path, actual_name = choices[choice]
    replay = pd.read_csv(path, parse_dates=["target_date"]).rename(columns={"SVR": "forecast"})
    replay = replay[replay.city == city]
    st.altair_chart(chart(replay, city, f"{actual_name}"), width="stretch")
    simple = (replay[sc.BASELINE] - replay.actual).abs().mean()
    st.caption(f"Replay, {len(replay)} days. Average error {errors(replay)} µg/m³, against {simple:.1f} for simply "
               f"assuming tomorrow is like today.")

    st.header("About")
    st.markdown(
        "- This is a course project, not an official warning. The worst smog days tend to be underestimated.\n"
        "- The forecast uses recent pollution, today's weather, and a weather forecast for tomorrow made by the end of "
        "yesterday. It never uses tomorrow's actual weather.\n"
        "- AQI uses the US EPA 2024 PM2.5 scale. Other apps may use other scales, sensors or hours.\n"
        "- PM2.5: Pakistan Air Quality Initiative sensors and US diplomatic monitors, through OpenAQ. "
        "Weather data by [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0), from Copernicus ERA5, the Japan "
        "Meteorological Agency and other weather services.")


if __name__ == "__main__":
    if st.runtime.exists():
        page()
    else:
        for name, info in update()[0].items():
            print(name, info.get("forecast", "no forecast, data missing"))
