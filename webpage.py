"""SmogCast webpage: the air now and tomorrow, and a second page on how it works.

    streamlit run webpage.py     open the page
    python webpage.py            only save tomorrow's forecast (run after 10 pm)

Live readings come from low-cost PAQI sensors, corrected to the scale of the US
monitors the model learned from (results/pm25_corrections.json). A forecast is
saved once, before its day begins, and never changed. Only the actual value is
added later. Saved forecasts: data/live_forecasts.csv, and by time of day in
data/live_times.csv.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import smogcast as sc

LOG = sc.DATA / "live_forecasts.csv"
TIMES_LOG = sc.DATA / "live_times.csv"
LOG_COLUMNS = ["city", "target_date", "issued_at", "pm25_last_24h", "forecast", "low", "high", *sc.ALARM_LEVELS, "actual"]
REPLAY = sc.RESULTS / "live_replay.csv"
SAVE_FROM_HOUR = 22  # earlier forecasts are shown but not saved, because they are less accurate
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation",
             "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
# The level each city is warned about. Islamabad has had too few hazardous days to warn of them (step 12).
ALARMS = {"Lahore": ("chance_hazardous", "a hazardous day", "خطرناک دن کا امکان"),
          "Islamabad": ("chance_very_unhealthy", "a very unhealthy day or worse", "انتہائی مضرِ صحت دن کا امکان")}
REPO = "https://github.com/Shayan-Zain-Devs/SmogCast"
URDU = {"Lahore": "لاہور", "Islamabad": "اسلام آباد"}
LANDMARK = {"Lahore": "Badshahi Mosque", "Islamabad": "Faisal Mosque and the Margalla Hills"}
COLORS = {"Lahore": "#a8321e", "Islamabad": "#1d5fa6"}
# US EPA 2024 limits: highest PM2.5, highest AQI, name, colour
CATEGORIES = [(9.0, 50, "Good", "#0c6b3c"), (35.4, 100, "Moderate", "#f3b61f"),
              (55.4, 150, "Unhealthy for sensitive groups", "#dd7a1c"),
              (125.4, 200, "Unhealthy", "#a8321e"), (225.4, 300, "Very unhealthy", "#6b2a5b"),
              (325.4, 500, "Hazardous", "#3a0d14")]
# The same names in Urdu, and what to do
WORDS = {"Good": ("اچھی", "Good day to be outside."),
         "Moderate": ("درمیانی", "Fine for most people."),
         "Unhealthy for sensitive groups": ("حساس افراد کے لیے مضر", "Children, older people and people with asthma should take it easy outside."),
         "Unhealthy": ("مضرِ صحت", "Spend less time outside. Wear a mask."),
         "Very unhealthy": ("انتہائی مضرِ صحت", "Stay indoors if you can. Wear a mask outside."),
         "Hazardous": ("خطرناک", "Avoid going outside.")}
TIMES = {"Night": ("12 to 6 AM", "رات"), "Morning": ("6 AM to 12", "صبح"),
         "Afternoon": ("12 to 6 PM", "دوپہر"), "Evening": ("6 PM to 12", "شام")}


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
    ahead = (f"{today:%Y-%m-%d}", f"{today + pd.Timedelta(days=1):%Y-%m-%d}")
    every = VARIABLES + ["dew_point_2m", "boundary_layer_height"]
    sources = [("https://api.open-meteo.com/v1/forecast", "best_match", every, "", (start, f"{today:%Y-%m-%d}")),
               ("https://archive-api.open-meteo.com/v1/archive", "era5", every, "", (start, utc_today)),
               ("https://previous-runs-api.open-meteo.com/v1/forecast", "jma_gsm", VARIABLES,
                "_previous_day2", ahead)]
    jobs = [(*s[:4], city, s[4]) for s in sources for city in sc.CITIES]
    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(sc.open_meteo_hours, jobs))
    tables = []
    for i, prefix in enumerate(["", "", "next_"]):
        daily = sc.daily_weather(pd.concat(parts[2 * i:2 * i + 2]), prefix)
        tables.append(daily.rename(index=pd.Timestamp, level="date"))
    return match_era5(tables[0], tables[1]), tables[2].reset_index()


def fetch_airports():
    """Visibility at each city's airport over the last day. Empty if it cannot be read."""
    ids = ",".join(sc.AIRPORTS.values())
    try:
        reports = sc.get_json(f"https://aviationweather.gov/api/data/metar?ids={ids}&format=json&hours=30", attempts=2)
        table = pd.DataFrame([(r["icaoId"], r["obsTime"], sc.visibility_m(r["rawOb"])) for r in reports],
                             columns=["airport", "time", "visibility_m"]).dropna()
    except (RuntimeError, OSError, KeyError, TypeError) as error:
        print(f"Airport reports failed: {error}")
        return pd.DataFrame({"airport": [], "time": pd.to_datetime([]), "visibility_m": []})
    table["time"] = pd.to_datetime(table.time, unit="s") + pd.Timedelta(hours=5)
    return table


# --------------------------------------------------------------- forecasts

def pm25_known_at(sensors, correction, end, day):
    """Daily PM2.5 as it stood at a moment of a day. The last 24 hours stand in for that day."""
    seen = sensors[sensors.index < end]
    by_day = seen.groupby(seen.index.normalize())
    days = corrected(by_day.mean().where(by_day.count() >= 18), correction)
    finished = days[days.index < day].dropna()
    known = pd.concat([finished, pd.Series({day: last_day(seen, correction, end)[0]})]).rename("pm25")
    return known.rename_axis("date").reset_index().assign(late_log_ratio=late_ratio(seen, correction, end))


def model_inputs(weather, issued, known, day):
    """One row per city: everything the model may know at the end of a day."""
    merged = weather[(weather.date >= day - pd.Timedelta(days=9)) & (weather.date <= day)]
    for table in (known, issued):
        merged = merged.merge(table, on=["city", "date"], how="left", validate="one_to_one")
    rows = sc.add_features(merged)
    return rows[rows.date == day].set_index("city")


def complete(inputs):
    """The pipeline can fill mixing height. Anything else missing means no forecast."""
    return inputs.loc[:, ~inputs.columns.str.contains("mixing")].notna().all(axis=None)


def week_pattern(hourly, day):
    """Average PM2.5 in each quarter, relative to its day, over the seven full days before this one."""
    hourly = hourly[(hourly.index >= day - pd.Timedelta(days=7)) & (hourly.index < day)]
    quarters = hourly.groupby([hourly.index.normalize(), hourly.index.hour // 6]).agg(["mean", "count"])
    quarters = quarters["mean"].where(quarters["count"] >= 4).unstack().reindex(columns=range(4)).dropna()
    return dict(zip(sc.BLOCKS, quarters.div(quarters.mean(axis=1), axis=0).mean())) if len(quarters) >= 3 else None


def times_forecast(times, inputs, daily, seen, issued, pattern=None):
    """PM2.5 and the chance of fog in each quarter of tomorrow. A pattern replaces the four PM2.5 models."""
    pm25 = pattern or {block: float(model.predict(inputs)[0]) for block, model in times["pm25"].items()}
    scale = daily / np.mean(list(pm25.values()))  # so the quarters average to the day's forecast
    row = {block: round(value * scale, 1) for block, value in pm25.items()}
    row |= {f"fog_{block}": np.nan for block in sc.BLOCKS}
    if (issued.date.iloc[0] + pd.Timedelta(days=1)).month in sc.FOG_MONTHS and len(seen) >= 12:
        lowest = np.log(seen.visibility_m.groupby(seen.time.dt.hour // 6).min().clip(lower=50))
        known = {f"visibility_{block}": lowest.get(i, np.nan) for i, block in enumerate(sc.BLOCKS)}
        fog_inputs = sc.add_fog_inputs(issued.assign(**known))[sc.FOG_INPUTS]
        for block in sc.BLOCKS:
            row[f"fog_{block}"] = round(float(times["fog"][inputs.index[0], block].predict_proba(fog_inputs)[0, 1]), 2)
    return row


# ------------------------------------------------------------------ update

def read_log():
    if not LOG.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    # Logs saved before the alarm was added have no chances in them.
    return pd.read_csv(LOG, parse_dates=["target_date", "issued_at"]).reindex(columns=LOG_COLUMNS)


def read_times():
    return pd.read_csv(TIMES_LOG, parse_dates=["target_date", "issued_at"]) if TIMES_LOG.exists() else None


def save(table, path):
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def update():
    """Read the sensors, forecast tomorrow, save it if due, and add past actuals."""
    corrections = json.loads((sc.RESULTS / "pm25_corrections.json").read_text(encoding="utf-8"))
    log, clock = read_log(), now()
    today, one_day = clock.normalize(), pd.Timedelta(days=1)
    waiting = log[log.actual.isna()].target_date
    start = min([today - pd.Timedelta(days=11), *waiting[waiting >= today - pd.Timedelta(days=35)]])
    hours = fetch_sensors(corrections, f"{start:%Y-%m-%d}")
    weather, issued = fetch_weather(today)
    issued["date"] -= one_day
    airports = fetch_airports()

    current, known, known_yesterday = {}, [], []
    for city, correction in corrections.items():
        sensors = hours.reindex(columns=correction["paqi_sensor_ids"]).dropna(how="all")
        hourly = corrected(sensors, correction).dropna()
        by_day = sensors.groupby(sensors.index.normalize())
        days = corrected(by_day.mean().where(by_day.count() >= 18), correction)
        end = hourly.index[-1] + pd.Timedelta(hours=1)
        so_far = hourly[hourly.index >= today]
        current[city] = {"time": end, "pm25": hourly.iloc[-1],
                         "sensors": int(sensors.loc[hourly.index[-1]].notna().sum()),
                         "last_24h": last_day(sensors, correction, end)[0],
                         "spread": np.exp(correction["chained_log_rmse"]),
                         "pattern": week_pattern(hourly, today) if city == "Islamabad" else None,
                         "today_so_far": so_far.mean() if len(so_far) >= 3 else None}
        finished = days[days.index < today].dropna()
        known.append(pm25_known_at(sensors, correction, end, today).assign(city=city))
        # At 10 pm the newest readings are from about 8 pm.
        known_yesterday.append(pm25_known_at(sensors, correction, today - pd.Timedelta(hours=4), today - one_day).assign(city=city))
        if clock.hour >= 3 or today - finished.index.max() > one_day:
            rows = (log.city == city) & log.actual.isna()
            log.loc[rows, "actual"] = log.target_date[rows].map(finished.round(1))

    saved = joblib.load(sc.MODELS / "smogcast.joblib")
    if "misses" not in saved:
        raise RuntimeError("This model is from an older version. Run: python smogcast.py train")
    times = joblib.load(sc.MODELS / "times.joblib") if (sc.MODELS / "times.joblib").exists() else None
    rows = model_inputs(weather, issued, pd.concat(known), today)
    rows_yesterday = model_inputs(weather, issued, pd.concat(known_yesterday), today - one_day)

    new, new_times = [], []
    for city, reading in current.items():
        inputs = rows_yesterday.loc[[city], saved["features"]]
        if complete(inputs):  # shown only when no forecast for today was saved
            reading["today_replay"] = float(saved["model"].predict(inputs)[0])
        inputs = rows.loc[[city], saved["features"]]
        if not complete(inputs) or clock - reading["time"] > pd.Timedelta(hours=6):
            continue
        value = float(saved["model"].predict(inputs)[0])
        low, high = sc.likely_range(value, saved["misses"])
        about = {"city": city, "target_date": today + one_day, "issued_at": clock.floor("s")}
        reading["forecast"] = {**about, "pm25_last_24h": round(reading["last_24h"], 1),
                               "forecast": round(value, 1), "low": round(low, 1), "high": round(high, 1), "actual": np.nan,
                               **{name: round(float(sc.chance_above([value], saved["misses"], level)[0]), 2)
                                  for name, level in sc.ALARM_LEVELS.items()}}
        # Islamabad's US monitor has its own daily pattern, so the city's sensors give it instead (step 9).
        by_time = times and (reading["pattern"] or city != "Islamabad")
        if by_time:
            seen = airports[(airports.airport == sc.AIRPORTS[city]) & (airports.time >= clock - one_day)
                            & (airports.time.dt.hour < 22)]
            coming = issued[(issued.city == city) & (issued.date == today)]
            reading["times"] = {**about, **times_forecast(times, inputs, value, seen, coming, reading["pattern"])}
        already = ((log.city == city) & (log.target_date == today + one_day)).any()
        # The clock is read again, because downloading could run past midnight.
        if clock.hour >= SAVE_FROM_HOUR and not already and now().normalize() == today:
            new.append(reading["forecast"])
            if by_time:
                new_times.append(reading["times"])
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True) if len(log) else pd.DataFrame(new)
    if new_times:
        save(pd.concat([read_times(), pd.DataFrame(new_times)], ignore_index=True), TIMES_LOG)
    if len(log):
        save(log[LOG_COLUMNS], LOG)
    return current, clock


# -------------------------------------------------------------------- page
# Colours and lettering are in design/style.css, the city photos in static/.

@st.cache_resource
def live_state():
    return {"lock": Lock(), "pool": ThreadPoolExecutor(1), "job": None, "result": None, "failed": False, "next": 0.0}


def live():
    """The newest live data, and whether the last try failed.

    A refresh takes over a minute, so it runs in the background and the page
    keeps showing the previous one. One refresh at a time, every 30 minutes,
    because OpenAQ limits how often we may ask.
    """
    state = live_state()
    with state["lock"]:
        if state["job"] and state["job"].done():
            error = state["job"].exception()
            if error:
                print(f"Live data failed: {type(error).__name__}: {error}")
            else:
                state["result"] = state["job"].result()
            state["failed"] = error is not None
            state["next"] = time.time() + (300 if error else 1800)
            state["job"] = None
        if state["job"] is None and time.time() >= state["next"]:
            state["job"] = state["pool"].submit(update)
        return state["result"], state["failed"]


def ur(text):
    return f'<span lang="ur" dir="rtl">{text}</span>'


def html(body):
    st.html(f'<div class="sc">{body}</div>')


def clock_text(moment):
    return f"{moment:%I:%M %p}".lstrip("0")


def day_text(day):
    return f"{day:%a} {day.day} {day:%b}"


def top(active):
    links = "".join(f'<a href="{path}" target="_self"{" aria-current=page" if name == active else ""}>{name}</a>'
                    for name, path in [("Forecast", "./"), ("How it works", "how-it-works")])
    html(f'<header class="top"><a class="name" href="./" target="_self">SmogCast</a><nav>{links}</nav></header>'
         f'<div class="tiles"></div>')


def foot():
    html(f'<footer class="foot"><div class="tiles"></div><div><p>A student project, not an official warning.</p>'
         f'<p><a href="how-it-works" target="_self">Sources and method</a></p>'
         f'<p><a href="{REPO}" target="_blank">GitHub</a></p></div></footer>')


def reading(when, when_urdu, pm25, note, advice=False):
    _, name, _ = aqi(pm25)
    steps = "".join(f'<i style="background:{color}"{" class=on" if level == name else ""}></i>'
                    for _, _, level, color in CATEGORIES)
    urdu, action = WORDS[name]
    return (f'<div class="reading"><p class="when">{when} {ur(when_urdu)}</p>'
            f'<p class="number">{aqi_text(pm25)}<small>AQI</small></p><div class="scale" aria-hidden="true">{steps}</div>'
            f'<p class="level">{name} {ur(urdu)}</p>'
            + (f'<p class="advice">{action}</p>' if advice else "") + f'<p class="note">{note}</p></div>')


def city_panel(city, result, failed, log):
    """The city's name and photo, with the air now and tomorrow under it."""
    today = now().normalize()
    if result is None:
        body = ("The live sensors are not answering. We will try again in a few minutes." if failed
                else "Reading the sensors. This takes about a minute and a half.")
        body = f'<p class="waiting">{body}</p>'
    else:
        current, clock = result
        info = current[city]
        pm, spread, taken = info["pm25"], info["spread"], info["time"]
        old = now() - taken > pd.Timedelta(hours=6)
        body = reading("Last reading" if old else f"Latest, {taken.hour % 12 or 12}&nbsp;{taken:%p}", "آخری پیمائش" if old else "تازہ ترین", pm,
                       f"Estimate for {clock_text(taken) + ', ' + day_text(taken) if old else 'this hour only'}. "
                       f"Likely {aqi_text(pm / spread)} to {aqi_text(pm * spread)}.")
        target = clock.normalize() + pd.Timedelta(days=1)
        kept = log[(log.city == city) & (log.target_date == target)]
        shown = kept.iloc[0] if len(kept) else info.get("forecast")
        # Just after midnight the newest forecast can already be for today.
        when, urdu = ("Today", "آج") if target == today else ("Tomorrow", "آنے والا کل")
        if shown is None:
            body += f'<div class="reading"><p class="when">{when} {ur(urdu)}</p><p>No forecast right now. Some data is missing.</p></div>'
        else:
            alarm = alarm_line(city, shown, when.lower())
            body += reading(f"{when}, {day_text(target)}", urdu, shown["forecast"],
                            f"Day average, likely {aqi_text(shown['low'])} to {aqi_text(shown['high'])}. "
                            + ("Final forecast." if len(kept) else "Early estimate, final after 10 PM."), advice=True) + alarm
    if result is not None:
        body += today_line(city, result[0][city], log)
    return (f'<section class="city {city.lower()}"><div class="sign"><h2><span class="en">{city}</span>{ur(URDU[city])}</h2></div>'
            f'<img class="photo" src="app/static/{city.lower()}.jpg" alt="{LANDMARK[city]}"><div class="readings">{body}</div></section>')


def chance_text(chance):
    return "under 5%" if chance < 0.05 else "over 95%" if chance > 0.95 else f"{chance:.0%}"


def alarm_line(city, forecast, day):
    """The chance of a very polluted day, and a warning when it is high enough."""
    column, what, urdu = ALARMS[city]
    chance = forecast.get(column, np.nan)
    if pd.isna(chance):
        return ""
    warn = chance >= sc.ALARM_FROM
    return (f'<div class="alarm{" on" if warn else ""}"><p class="when">{"Warning for " + day if warn else "No warning for " + day} {ur(urdu)}</p>'
            f'<p>Chance of {what}: <b>{chance_text(chance)}</b></p><p class="note">We warn from {sc.ALARM_FROM:.0%}, to miss fewer bad days. '
            f'Some warnings will be false alarms.</p></div>')


def today_line(city, info, log):
    """What was forecast for today, next to today's air so far."""
    today = now().normalize()
    kept = log[(log.city == city) & (log.target_date == today)]
    value = kept.iloc[0].forecast if len(kept) else info.get("today_replay")
    if value is None or info["time"] < today or info["time"].normalize() != today:
        return ""  # just after midnight there is nothing to compare yet
    said = "Saved before the day began." if len(kept) else "Replay: worked out afterwards, not saved in advance."
    so_far = info["today_so_far"]
    actual = (f"Average so far today <b>{aqi_text(so_far)}</b> {aqi(so_far)[1]}, midnight to {clock_text(info['time'])}." if so_far
              else "Not enough readings yet.")
    return (f'<div class="today"><p class="when">Today, {day_text(today)} {ur("آج")}</p>'
            f'<p>Forecast for the whole day <b>{aqi_text(value)}</b> {aqi(value)[1]}.<br>{actual}</p><p class="note">{said}</p></div>')


def fog_word(chance, city, block, record):
    """Likely, Possible or Low. Likely is only used where it came true on at least 6 in 10 days in testing."""
    if pd.isna(chance):
        return "Not known"
    if chance >= 0.5 and record.loc[(city, block), "fog_when_likely"] >= 0.6:
        return "Likely"
    return "Possible" if chance >= 0.2 else "Low"


def show_times(result):
    """Tomorrow's air and fog in each quarter of the day."""
    if result is None:
        return
    current, clock = result
    target = clock.normalize() + pd.Timedelta(days=1)
    saved, record = read_times(), pd.read_csv(sc.RESULTS / "time_of_day.csv")
    record = record[record.forecast == "Fog"].set_index(["city", "time"])
    tables = ""
    for city in sc.CITIES:
        kept = saved[(saved.city == city) & (saved.target_date == target)] if saved is not None else []
        row = kept.iloc[0] if len(kept) else current[city].get("times")
        if row is None:
            continue
        lines = ""
        for block, (hours, urdu) in TIMES.items():
            _, name, color = aqi(row[block])
            fog = fog_word(row[f"fog_{block}"], city, block, record)
            lines += (f'<tr><th scope="row">{block} {ur(urdu)}<span>{hours}</span></th>'
                      f'<td class="air"><i style="background:{color}"></i><b>{aqi_text(row[block])}</b> <span>{name}</span></td>'
                      f'<td class="fog {fog.split()[0].lower()}">{fog}</td></tr>')
        tables += (f'<div><h3>{city}</h3><table class="times"><tr><th>Time</th><th>Air (AQI)</th><th>Fog</th></tr>{lines}</table></div>')
    if tables:
        day = "today" if target == now().normalize() else "tomorrow"
        html(f'<div class="heading"><div class="pair"><h2>When to go out {day}</h2>{ur("کل کس وقت نکلیں؟" if day == "tomorrow" else "آج کس وقت نکلیں؟")}</div>'
             f'<p>{day_text(target)}. Estimates for each part of the day.</p><div class="two">{tables}</div>'
             f'<p class="drive"><b>Driving?</b> Fog here means you can see less than 1 km near the city airport. It can be '
             f'different on the motorway, so call the Motorway Police on <a href="tel:130">130</a> before you leave.</p></div>')


@st.fragment(run_every="10s")
def show_cities():
    result, failed = live()
    log = read_log()
    html('<div class="cities">' + "".join(city_panel(city, result, failed, log) for city in sc.CITIES) + "</div>")
    show_times(result)


def chart(data, city, unit="AQI"):
    """The actual air as bars (or an area for long periods) and the forecast as a line."""
    data = data.set_index("target_date")[["forecast", "actual"]].asfreq("D").rename_axis("day").reset_index()
    if unit == "AQI":
        for column in ("forecast", "actual"):
            data[column] = data[column].map(lambda v: aqi(v)[0], na_action="ignore")
    short = len(data) <= 45
    font = "Anek Latin, Segoe UI, sans-serif"
    axis = alt.Axis(format="%d %b" if short else "%b %Y", grid=False, labelAngle=0, tickCount=5, domainColor="#4a5b50")
    if short:  # date labels at noon, under the middle of their bars
        axis.values = [alt.DateTime(year=d.year, month=d.month, date=d.day, hours=12) for d in data.day[::len(data) // 5 + 1]]
    x = alt.X("day:T", title=None, axis=axis)
    y_axis = alt.Axis(values=[100, 200, 300, 400, 500]) if unit == "AQI" else alt.Axis(tickCount=5)
    y = alt.Y("actual:Q", title=unit, axis=y_axis)
    tips = [alt.Tooltip("day:T", title="Day", format="%d %b %Y"),
            alt.Tooltip("forecast:Q", title="Forecast", format=".0f"),
            alt.Tooltip("actual:Q", title="Actual", format=".0f")]
    if short:  # the middle of each day, so the line sits over its own bars
        x = x.timeUnit("yearmonthdate").bandPosition(0.5)
    base = alt.Chart(data).encode(x=x, tooltip=tips)
    smog, line = "#a39478", COLORS[city]
    air = (base.mark_bar(color=smog, width=alt.RelativeBandSize(0.72)) if short
           else base.mark_area(color=smog, opacity=0.75)).encode(y=y)
    says = base.encode(y=alt.Y("forecast:Q", title=unit))
    layers = [air, says.mark_line(color="white", strokeWidth=6)] if short else [air]
    layers.append(says.mark_line(color=line, strokeWidth=3 if short else 1.8))
    if short:
        layers.append(says.mark_circle(color=line, size=46, opacity=1))
    return (alt.layer(*layers).properties(height=300)
            .configure(font=font, background="white").configure_view(stroke=None)
            .configure_axis(labelFont=font, titleFont=font, labelFontSize=14, titleFontSize=14, titleFontWeight="normal", labelColor="#4a5b50",
                            titleColor="#4a5b50", gridColor="#e3e9e4", ticks=False, labelPadding=8)
            .configure_axisY(domain=False, titleAngle=0, titleAlign="left", titleAnchor="end", titleY=-8, titleX=-34))


def key(city):
    return (f'<div class="key"><span><i style="background:{COLORS[city]}"></i>Forecast</span>'
            f'<span><i class="air"></i>Actual air</span></div>')


def two_charts(data):
    with st.container(key="charts"):
        for column, city in zip(st.columns(2, gap="large"), sc.CITIES):
            rows = data[data.city == city]
            if rows.empty:
                continue
            right = sum(aqi(f)[1] == aqi(a)[1] for f, a in zip(rows.forecast, rows.actual))
            with column:
                html(f'<div class="charthead"><h3>{city}</h3><p>Right air level on {right} of {len(rows)} days.</p>{key(city)}</div>')
                st.altair_chart(chart(rows, city), width="stretch", theme=None)


def forecast_page():
    top("Forecast")
    show_cities()
    done = read_log().dropna(subset=["actual"])
    replay = pd.read_csv(REPLAY, parse_dates=["target_date"])
    last = replay.target_date.max()
    replay = replay[replay.target_date > last - pd.Timedelta(days=30)]
    title = f'<div class="pair"><h2>Was the forecast right?</h2>{ur("کیا پیشگوئی درست تھی؟")}</div>'
    if len(done):
        html(f'<div class="heading">{title}<p>Each forecast was saved before its day began.</p></div>')
        two_charts(done[done.target_date > done.target_date.max() - pd.Timedelta(days=30)])
    else:
        first = replay.target_date.min()
        html(f'<div class="heading">{title}<p>This is a replay of {first.day} {first:%b} to {last.day} {last:%b}. We worked '
             f'these forecasts out afterwards. Forecasts saved in advance will replace them here.</p></div>')
        two_charts(replay)
    foot()


def score_table():
    scores = pd.read_csv(sc.RESULTS / "model_comparison.csv")
    wide = scores.pivot(index="model", columns="test", values="MAE")
    order = list(scores.model.unique())
    chosen = json.loads((sc.RESULTS / "settings.json").read_text(encoding="utf-8"))["chosen"]
    tests = list(scores.test.unique())
    head = "".join(f"<th>{test[0].upper() + test[1:]}</th>" for test in tests)
    rows = "".join(f'<tr{" class=best" if model == chosen else ""}><td>{model}{" (used here)" if model == chosen else ""}</td>'
                   + "".join(f"<td>{wide.loc[model, test]:.1f}</td>" for test in tests) + "</tr>" for model in order)
    return f'<div class="scroll"><table><tr><th>Model</th>{head}</tr>{rows}</table></div>'


def times_text():
    scores = pd.read_csv(sc.RESULTS / "time_of_day_live.csv").groupby("city")[["MAE", "MAE_same_as_today"]].mean()
    parts = [f"{row.MAE:.1f} µg/m³ in {city}, against {row.MAE_same_as_today:.1f} for assuming the same as today"
             for city, row in scores.loc[list(sc.CITIES)].iterrows()]
    return "In a replay of September to December 2026, the average error was " + ", and ".join(parts) + "."


def fog_text():
    scores = pd.read_csv(sc.RESULTS / "time_of_day.csv")
    fog = scores[(scores.forecast == "Fog") & (scores.time == "Morning")].set_index("city")
    parts = [f"{fog.fog_days_warned[city]:.0f} of {fog.fog_days[city]:.0f} foggy mornings in {city}" for city in sc.CITIES]
    return ("In testing on later winters, it warned of " + " and ".join(parts) + '. "Low" does not mean no fog.')


def alarm_text():
    scores = pd.read_csv(sc.RESULTS / "hazard_alarm.csv")
    scores = scores[scores.data == "winter 2024-25"].set_index(["city", "level", "rule"])
    parts = []
    for city, level in (("Lahore", "Hazardous"), ("Islamabad", "Very unhealthy or worse")):
        row = scores.loc[(city, level, f"chance of {sc.ALARM_FROM:.0%} or more")]
        parts.append(f"{row.caught} of {row.bad_days} {level.lower()} days in {city}, with {row.false_alarms} false alarms")
    return "In winter 2024-25 it would have warned of " + ", and ".join(parts) + "."


def range_text():
    scores = pd.read_csv(sc.RESULTS / "forecast_range.csv")
    row = scores[(scores.data == "winter 2024-25") & (scores.range == "from past misses") & (scores.city == "both")].iloc[0]
    return (f"The likely range is meant to hold on 8 of 10 days. It comes from earlier years, and in winter 2024-25 "
            f"it held on {row.held} of {row.days} days.")


def saved_chance(row):
    chance = getattr(row, ALARMS[row.city][0])
    return "not saved" if pd.isna(chance) else chance_text(chance)


def details_page():
    top("How it works")
    html(f"""<main class="more"><section><h1>How SmogCast works</h1>
<div class="repo"><p>All the code is public.</p><p class="go"><a href="{REPO}" target="_blank">Open SmogCast on GitHub</a></p>
<p><a href="{REPO}/blob/main/notebooks/SmogCast.ipynb" target="_blank">Notebook with the data and charts</a></p>
<p><a href="{REPO}/blob/main/EXPERIMENTS.md" target="_blank">What we tried, and what failed</a></p></div></section>
<section><h2>The forecast</h2>
<p>Each evening the model looks at recent pollution, how the day is ending, today's weather and a weather forecast for
tomorrow. It then estimates tomorrow's average PM2.5, the fine dust that makes up most of the smog. We show that as an AQI number.</p>
<p>The weather forecast it uses was made by the end of yesterday. Tomorrow's real weather is never used.</p></section>
<section><h2>Times of day and fog</h2>
<p>In Lahore, four more models split tomorrow into night, morning, afternoon and evening. In Islamabad, the day's forecast
follows the pattern of the last seven days. {times_text()}</p>
<p>The fog forecast learned from airport reports since 2019. {fog_text()}</p></section>
<section><h2>Warnings for very polluted days</h2>
<p>The forecast tends to be too low on the worst days. So we also look at how far off past forecasts were, and work out the
chance that the day passes a dangerous level. From {sc.ALARM_FROM:.0%} we show a warning. {alarm_text()}</p>
<p>In Islamabad the warning is for very unhealthy days, because it has had too few hazardous ones to learn from.</p></section>
<section><h2>How far off it is</h2>
<p>Average error in µg/m³ of PM2.5, on days the models had not learned from. Lower is better. The winter days were
checked several times while we built this, so those numbers are slightly optimistic.</p>{score_table()}</section></main>""")

    with st.container(key="replay"):
        html('<div class="more"><h2>Replay of past days</h2><p>What the model would have said on days that had already '
             'happened. None of this was published in advance.</p></div>')
        periods = {"Sep to Dec 2026, live sensors": REPLAY, "Oct 2024 onwards, US monitors": sc.RESULTS / "test_predictions.csv"}
        left, right = st.columns([2, 1])
        path = periods[left.selectbox("Period", list(periods))]
        city = right.selectbox("City", list(sc.CITIES))
        replay = pd.read_csv(path, parse_dates=["target_date"]).rename(columns={"SVR": "forecast"})
        replay = replay[replay.city == city]
        error = (replay.forecast - replay.actual).abs().mean()
        simple = (replay[sc.BASELINE] - replay.actual).abs().mean()
        html(f'<p>{len(replay)} days. Average error {error:.1f} µg/m³, against {simple:.1f} for assuming tomorrow is like '
             f'today.</p>{key(city)}')
        st.altair_chart(chart(replay, city, "µg/m³"), width="stretch", theme=None)

    log = read_log().sort_values(["target_date", "city"], ascending=[False, True])
    rows = "".join(
        f"<tr><td>{r.target_date:%d %b %Y}</td><td>{r.city}</td><td>{r.forecast:.0f}</td><td>{r.low:.0f} to {r.high:.0f}</td>"
        f"<td>{saved_chance(r)}</td>"
        f"<td>{'waiting' if pd.isna(r.actual) else f'{r.actual:.0f}'}</td><td>{r.issued_at:%d %b}, {clock_text(r.issued_at)}</td></tr>"
        for r in log.itertuples())
    table = (f'<div class="scroll"><table><tr><th>Day</th><th>City</th><th>Forecast</th><th>Likely range</th><th>Chance of warning level</th><th>Actual</th>'
             f'<th>Saved</th></tr>{rows}</table></div>' if rows else "<p>None have been saved yet.</p>")
    html(f"""<main class="more"><section><h2>Forecasts saved in advance</h2>
<p>From 10 PM the page saves one forecast for the next day and never changes it. The actual value is added when the day
is over. PM2.5 in µg/m³.</p>{table}</section>
<section><h2>Sources</h2><ul>
<li>PM2.5 now: Pakistan Air Quality Initiative sensors, through <a href="https://openaq.org" target="_blank">OpenAQ</a></li>
<li>PM2.5 history: US diplomatic monitors in Lahore and Islamabad, through OpenAQ</li>
<li>Weather: <a href="https://open-meteo.com" target="_blank">Open-Meteo.com</a> (CC BY 4.0), from Copernicus ERA5, the Japan
Meteorological Agency and other weather services</li>
<li>Fog: airport weather reports from Lahore and Islamabad, through the
<a href="https://mesonet.agron.iastate.edu" target="_blank">Iowa Environmental Mesonet</a> and
<a href="https://aviationweather.gov" target="_blank">aviationweather.gov</a></li>
<li>AQI scale: US EPA 2024, for PM2.5 only. Other apps may use other scales, sensors or hours.</li></ul></section>
<section><h2>Photos</h2><ul>
<li><a href="https://commons.wikimedia.org/w/index.php?curid=42177066" target="_blank">Badshahi Mosque, Lahore</a>, by Zaki Imtiaz</li>
<li><a href="https://commons.wikimedia.org/w/index.php?curid=43343063" target="_blank">Faisal Mosque, Islamabad</a>, by Ahmad Haq</li></ul>
<p>Both are from Wikimedia Commons, cropped, under <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank">CC BY-SA 4.0</a>.</p></section>
<section><h2>What to be careful about</h2><ul>
<li>This is a student project, not an official warning.</li>
<li>The live sensors are low-cost. After our correction they are typically off by about 30%.</li>
<li>The worst smog days in Lahore tend to be forecast too low.</li>
<li>{range_text()}</li></ul></section></main>""")
    foot()


def page():
    st.set_page_config(page_title="SmogCast: air in Lahore and Islamabad", page_icon="🌫️", layout="wide")
    st.html(sc.ROOT / "design" / "style.css")
    st.navigation([st.Page(forecast_page, title="Forecast", default=True),
                   st.Page(details_page, title="How it works", url_path="how-it-works")], position="hidden").run()


if __name__ == "__main__":
    if st.runtime.exists():
        page()
    else:
        for name, info in update()[0].items():
            print(name, info.get("forecast", "no forecast, data missing"))
