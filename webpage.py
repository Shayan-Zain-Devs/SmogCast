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
LAST = sc.DATA / "last_result.joblib"  # the newest live result, shown while a restarted page reads the sensors
REPLAY = sc.RESULTS / "live_replay.csv"
SAVE_FROM_HOUR = 22  # earlier forecasts are shown but not saved, because they are less accurate
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation",
             "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
# The level each city is warned about. Islamabad has had too few hazardous days to warn of them (step 12).
ALARMS = {"Lahore": ("chance_hazardous", "a hazardous day", "خطرناک دن کا امکان"),
          "Islamabad": ("chance_very_unhealthy", "a very unhealthy day or worse", "انتہائی مضرِ صحت دن کا امکان")}
REPO = "https://github.com/Shayan-Zain-Devs/SmogCast"
URDU = {"Lahore": "لاہور", "Islamabad": "اسلام آباد"}
PHOTOS = {"Lahore": ("badshahi-mosque.jpg", "Domes of the Badshahi Mosque in haze"),
          "Islamabad": ("faisal-mosque.jpg", "Faisal Mosque and the Margalla Hills")}
COLORS = {"Lahore": "#a8321e", "Islamabad": "#1d5fa6"}
# US EPA 2024 limits: highest PM2.5, highest AQI, name, colour
CATEGORIES = [(9.0, 50, "Good", "#0c6b3c"), (35.4, 100, "Moderate", "#f3b61f"),
              (55.4, 150, "Unhealthy for sensitive groups", "#c4610c"),
              (125.4, 200, "Unhealthy", "#a8321e"), (225.4, 300, "Very unhealthy", "#6b2a5b"),
              (325.4, 500, "Hazardous", "#3a0d14")]
# A darker shade of the one colour that is too pale for text on white
TEXT_COLORS = {"Moderate": "#8a6100"}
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


def chart_aqi(pm25):
    """AQI for the graphs. The scale ends at 500, so above it we go on at the same rate to show the peaks."""
    (low_pm, low_aqi, *_), (high_pm, high_aqi, *_) = CATEGORIES[-2:]
    return aqi(pm25)[0] if pm25 <= high_pm else round(high_aqi + (pm25 - high_pm) * (high_aqi - low_aqi) / (high_pm - low_pm))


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
    temporary = LAST.with_suffix(".tmp")
    joblib.dump((current, clock), temporary)
    temporary.replace(LAST)
    return current, clock


def last_result():
    """The result saved earlier today, or nothing: yesterday's would show the wrong day."""
    try:
        current, clock = joblib.load(LAST)
    except Exception as error:  # missing, damaged or from another version: the page just waits as before
        print(f"No earlier result to show: {type(error).__name__}")
        return None
    return (current, clock) if clock.normalize() == now().normalize() else None


# -------------------------------------------------------------------- page
# Colours and lettering are in design/style.css, the city photos in static/.

@st.cache_resource
def live_state():
    return {"lock": Lock(), "pool": ThreadPoolExecutor(1), "job": None, "result": last_result(), "earlier": True, "failed": False, "next": 0.0}


def live():
    """The newest live data, whether the last try failed, and whether the data is from before a restart.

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
                state["result"], state["earlier"] = state["job"].result(), False
            state["failed"] = error is not None
            state["next"] = time.time() + (300 if error else 1800)
            state["job"] = None
        if state["job"] is None and time.time() >= state["next"]:
            state["job"] = state["pool"].submit(update)
        return state["result"], state["failed"], state["earlier"]


def ur(text):
    return f'<span lang="ur" dir="rtl">{text}</span>'


def html(body):
    st.html(f'<div class="sc">{body}</div>')


def clock_text(moment):
    return f"{moment:%I:%M %p}".lstrip("0")


def day_text(day):
    return f"{day:%a} {day.day} {day:%b}"


def chosen_city():
    """The city in the page's address, so it survives a reload and can be shared."""
    asked = st.query_params.get("city", "").title()
    return asked if asked in sc.CITIES else list(sc.CITIES)[0]


def top(active):
    city = chosen_city().lower()
    links = "".join(f'<a href="{path}?city={city}" target="_self"{" aria-current=page" if name == active else ""}>{name}</a>'
                    for name, path in [("Forecast", "./"), ("How it works", "how-it-works")])
    html(f'<header class="top"><a class="name" href="./?city={city}" target="_self">SmogCast</a><nav>{links}</nav></header>'
         f'<div class="tiles"></div>')


def foot():
    html(f'<footer class="foot"><div class="tiles"></div><div><p>A student project, not an official warning.</p>'
         f'<p><a href="how-it-works?city={chosen_city().lower()}" target="_self">Sources and method</a></p>'
         f'<p><a href="{REPO}" target="_blank">GitHub</a></p></div></footer>')


def color_guide(pm25, day):
    """What each colour means, with the forecast's own level marked."""
    level, items, low = aqi(pm25)[1], "", 0
    for _, high, name, color in CATEGORIES:
        here = name == level
        items += (f'<li{" class=here" if here else ""} style="border-color:{color}"><b>{name}</b>'
                  f'<span>{f"{low}+" if name == "Hazardous" else f"{low} to {high}"}</span>'
                  + (f"<em>{day}</em>" if here else "") + "</li>")
        low = high + 1
    return f'<section class="guide"><h2>What the colours mean</h2><ul>{items}</ul></section>'


def tomorrow(city, result, log):
    """The forecast to show for a city, the day it is for, and whether it is the saved one."""
    current, clock = result
    target = clock.normalize() + pd.Timedelta(days=1)
    kept = log[(log.city == city) & (log.target_date == target)]
    return (kept.iloc[0] if len(kept) else current[city].get("forecast")), target, len(kept) > 0


def is_old(taken):
    return now() - taken > pd.Timedelta(hours=6)


def answer(city, result, failed, log, earlier=False):
    """The city's photo with tomorrow's number, what it means and what to do."""
    file, alt_text = PHOTOS[city]
    photo = f'<img class="photo" src="app/static/{file}" alt="{alt_text}">'
    if result is None:
        body = ("The live sensors are not answering. We will try again in a few minutes." if failed
                else "Reading the sensors. This takes about a minute and a half.")
        return f'<section class="stage">{photo}<div class="answer"><h1>{city}</h1><p class="do">{body}</p></div></section>'
    forecast, target, _ = tomorrow(city, result, log)
    # Just after midnight the newest forecast can already be for today.
    day, urdu = ("Today", "آج") if target == now().normalize() else ("Tomorrow", "آنے والا کل")
    body = f'<h1>{day}, {target:%A} {ur(urdu)}</h1>'
    if forecast is None:
        body += '<p class="do">No forecast right now. Some data is missing.</p>'
    else:
        _, name, color = aqi(forecast["forecast"])
        level_urdu, action = WORDS[name]
        body = (alarm_line(city, forecast, day.lower()) + body
                + f'<p class="number" style="color:{TEXT_COLORS.get(name, color)}">{aqi_text(forecast["forecast"])}<small>AQI</small></p>'
                f'<p class="level">{name}</p><p class="level-urdu">{ur(level_urdu)}</p><p class="do">{action}</p>')
    info = result[0][city]
    around = [f'{"Last reading" if is_old(info["time"]) else "Right now"}: <b>{aqi_text(info["pm25"])}</b>']
    for other in sc.CITIES:
        theirs = tomorrow(other, result, log)[0]
        if other != city and theirs is not None:
            around.append(f'{other} {day.lower()}: <b>{aqi_text(theirs["forecast"])}</b>')
    if earlier:
        around.append(f"From {clock_text(result[1])}. " + ("The live sensors are not answering." if failed else "Updating now."))
    body += '<p class="around">' + "".join(f"<span>{part}</span>" for part in around) + "</p>"
    return f'<section class="stage">{photo}<div class="answer">{body}</div></section>'


def chance_text(chance):
    return "under 5%" if chance < 0.05 else "over 95%" if chance > 0.95 else f"{chance:.0%}"


def alarm_line(city, forecast, day):
    """A warning, only when a very polluted day is likely enough."""
    column, what, urdu = ALARMS[city]
    chance = forecast.get(column, np.nan)
    if pd.isna(chance) or chance < sc.ALARM_FROM:
        return ""
    return (f'<div class="alarm"><p class="when">Warning for {day} {ur(urdu)}</p>'
            f'<p>Chance of {what}: <b>{chance_text(chance)}</b></p></div>')


def today_text(city, info, log):
    """What was forecast for today, next to today's air so far."""
    today = now().normalize()
    kept = log[(log.city == city) & (log.target_date == today)]
    value = kept.iloc[0].forecast if len(kept) else info.get("today_replay")
    if value is None or info["time"].normalize() != today:
        return ""  # just after midnight there is nothing to compare yet
    said = "saved before the day began" if len(kept) else "worked out afterwards, not saved in advance"
    so_far = info["today_so_far"]
    return (f'The forecast for today was {aqi_text(value)}, {said}. '
            + (f"The average so far is {aqi_text(so_far)}." if so_far else "There are not enough readings yet to compare."))


def details(city, result, log):
    """The small print, open until someone closes it."""
    info, (forecast, target, saved) = result[0][city], tomorrow(city, result, log)
    pm, spread, taken = info["pm25"], info["spread"], info["time"]
    day = "today" if target == now().normalize() else "tomorrow"
    lines = []
    if forecast is not None:
        lines.append((day.title(), f'The number is the average for {day_text(target)}, likely {aqi_text(forecast["low"])} to '
                      f'{aqi_text(forecast["high"])}. ' + ("This is the final forecast." if saved else "It is an early estimate, final after 10 PM.")))
        column, what, _ = ALARMS[city]
        chance = forecast.get(column, np.nan)
        if not pd.isna(chance):
            lines.append(("Warnings", f"The chance of {what} is {chance_text(chance)}. We warn from {sc.ALARM_FROM:.0%}, to miss "
                          "fewer bad days, so some warnings will be false alarms."))
    lines.append(("Last reading" if is_old(taken) else "Right now", f"Read at {clock_text(taken)}, {day_text(taken)}. An estimate for that hour, likely "
                  f"{aqi_text(pm / spread)} to {aqi_text(pm * spread)}."))
    if today_text(city, info, log) and day == "tomorrow":
        lines.append(("Today", today_text(city, info, log)))
    lines.append(("Fog", 'Fog means you can see less than 1 km near the city airport. It can be different on the motorway, so call '
                  'the Motorway Police on <a href="tel:130">130</a> before you drive.'))
    return ('<details open><summary><h2>Details</h2><span class="toggle"></span></summary><dl>'
            + "".join(f"<div><dt>{name}</dt><dd>{text}</dd></div>" for name, text in lines) + "</dl></details>")


def fog_word(chance, city, block, record):
    """Likely, Possible or Low. Likely is only used where it came true on at least 6 in 10 days in testing."""
    if pd.isna(chance):
        return "Not known"
    if chance >= 0.5 and record.loc[(city, block), "fog_when_likely"] >= 0.6:
        return "Likely"
    return "Possible" if chance >= 0.2 else "Low"


def best_times(levels):
    """What to say about the parts of a day, and which are in a better air level than the rest."""
    order = [name for *_, name, _ in CATEGORIES]
    best = min(levels.values(), key=order.index)
    if len(set(levels.values())) == 1:
        return f"{best} all day, so " + ("any time is fine." if best in ("Good", "Moderate") else "no time is clearly better."), []
    blocks = [block for block, level in levels.items() if level == best]
    names = " and ".join(block.lower() for block in blocks).replace(" and ", ", ", len(blocks) - 2 if len(blocks) > 2 else 0)
    return f"Cleanest air: {names}.", blocks


def show_times(city, result):
    """Tomorrow's air and fog in each quarter of the day."""
    current, clock = result
    target = clock.normalize() + pd.Timedelta(days=1)
    saved = read_times()
    kept = saved[(saved.city == city) & (saved.target_date == target)] if saved is not None else []
    row = kept.iloc[0] if len(kept) else current[city].get("times")
    if row is None:
        return ""
    record = pd.read_csv(sc.RESULTS / "time_of_day.csv")
    record = record[record.forecast == "Fog"].set_index(["city", "time"])
    said, best = best_times({block: aqi(row[block])[1] for block in TIMES})
    blocks = ""
    for block, (hours, _) in TIMES.items():
        _, name, color = aqi(row[block])
        fog = fog_word(row[f"fog_{block}"], city, block, record)
        notes = ['<b class="best">Cleanest</b>'] * (block in best) + [f"Fog {fog.lower()}"] * (fog in ("Likely", "Possible"))
        blocks += (f'<li style="border-color:{color}"><p class="part">{block} <span>{hours}</span></p>'
                   f'<p class="value">{aqi_text(row[block])}</p>'
                   + (f"<p>{name}</p>" if best else "") + (f'<p>{", ".join(notes)}</p>' if notes else "") + "</li>")
    day, urdu = ("today", "آج کس وقت نکلیں؟") if target == now().normalize() else ("tomorrow", "کل کس وقت نکلیں؟")
    return f'<section class="times"><h2>When to go out {day} {ur(urdu)}</h2><p>{said}</p><ul>{blocks}</ul></section>'


def past_month(log):
    """Thirty days of forecasts and what happened: saved ones after a week of them, a replay until then."""
    done = log.dropna(subset=["actual"])
    saved = done.target_date.nunique() >= 7
    rows = done if saved else pd.read_csv(REPLAY, parse_dates=["target_date"])
    return rows[rows.target_date > rows.target_date.max() - pd.Timedelta(days=30)], saved


def days_right(rows):
    return sum(aqi(f)[1] == aqi(a)[1] for f, a in zip(rows.forecast, rows.actual))


PERIODS = {"Last 30 days": None, "Sep to Dec 2026, live sensors": REPLAY,
           "Oct 2024 onwards, US monitors": sc.RESULTS / "test_predictions.csv"}


def show_record(city, log):
    """The city's past forecasts against the actual air."""
    with st.container(key="record"):
        title, choice = st.columns([2, 1], vertical_alignment="bottom")
        path = PERIODS[choice.selectbox("Period", list(PERIODS))]
        if path is None:
            rows, saved = past_month(log)
        else:
            rows, saved = pd.read_csv(path, parse_dates=["target_date"]).rename(columns={"SVR": "forecast"}), False
        rows = rows[rows.city == city]
        first, last = rows.target_date.min(), rows.target_date.max()
        text = f"The air level was right on {days_right(rows)} of {len(rows)} days, from {first.day} {first:%b %Y} to {last.day} {last:%b %Y}. "
        if path is not None:
            error, simple = ((rows[column] - rows.actual).abs().mean() for column in ("forecast", sc.BASELINE))
            text += f"The average error was {error:.1f} µg/m³, against {simple:.1f} for assuming tomorrow is like today. "
        text += ("Each forecast was saved before its day began." if saved else
                 "This is a replay: we worked these forecasts out afterwards, not in advance.")
        notes = []
        if len(rows) < (last - first).days + 1:
            notes.append("Gaps are days with missing data.")
        if rows[["forecast", "actual"]].max(axis=None) > CATEGORIES[-1][0]:
            notes.append("The official AQI scale stops at 500. Above that, the graph goes on at the same rate to show how bad it got.")
        with title:
            html(f'<h2>Was the forecast right? {ur("کیا پیشگوئی درست تھی؟")}</h2>')
        html(f"<p>{text}</p>{key(city)}")
        st.altair_chart(chart(rows, city), width="stretch", theme=None)
        if notes:
            html(f'<p class="note">{" ".join(notes)}</p>')


def choose(city):
    st.query_params["city"] = city.lower()


@st.fragment(run_every="10s")
def show_city():
    result, failed, earlier = live()
    log, city = read_log(), chosen_city()
    with st.container(key="stage"):
        with st.container(key="switch", horizontal=True):
            for name in sc.CITIES:
                st.button(f"{name}&ensp;{URDU[name]}", key=f"go-{name.lower()}", on_click=choose, args=(name,),
                          type="primary" if name == city else "secondary")
        html(answer(city, result, failed, log, earlier))
    if result is not None:
        forecast, target, _ = tomorrow(city, result, log)
        day = "Today" if target == now().normalize() else "Tomorrow"
        html((color_guide(forecast["forecast"], day) if forecast is not None else "") + show_times(city, result))
    show_record(city, log)
    if result is not None:
        html(f'<div class="under">{details(city, result, log)}</div>')


def date_labels(first, last):
    """The first day and then the start of each month, thinned out so that about six are left."""
    months = [day for day in pd.date_range(first, last, freq="MS") if day - first >= pd.Timedelta(days=12)]
    return [first, *months][::len(months) // 6 + 1]


def chart(data, city):
    """The actual air as bars (or an area for long periods) and the forecast as a line."""
    data = data.set_index("target_date")[["forecast", "actual"]].asfreq("D").rename_axis("day").reset_index()
    for column in ("forecast", "actual"):
        data[column] = data[column].map(chart_aqi, na_action="ignore")
    short = len(data) <= 45
    font = "Anek Latin, Segoe UI, sans-serif"
    axis = alt.Axis(format="%d %b" if short else "%-d %b %Y", grid=False, labelAngle=0, labelOverlap="greedy", labelSeparation=8, domainColor="#4a5b50")
    if short:  # date labels at noon, under the middle of their bars
        axis.values = [alt.DateTime(year=d.year, month=d.month, date=d.day, hours=12) for d in data.day[::len(data) // 5 + 1]]
    else:
        axis.values = [alt.DateTime(year=d.year, month=d.month, date=d.day) for d in date_labels(data.day.min(), data.day.max())]
    x = alt.X("day:T", title=None, axis=axis)
    y = alt.Y("actual:Q", title="AQI", axis=alt.Axis(tickCount=5))
    tips = [alt.Tooltip("day:T", title="Day", format="%d %b %Y"),
            alt.Tooltip("forecast:Q", title="Forecast", format=".0f"),
            alt.Tooltip("actual:Q", title="Actual", format=".0f")]
    if short:  # the middle of each day, so the line sits over its own bars
        x = x.timeUnit("yearmonthdate").bandPosition(0.5)
    base = alt.Chart(data).encode(x=x, tooltip=tips)
    smog, line = "#a39478", COLORS[city]
    air = (base.mark_bar(color=smog, width=alt.RelativeBandSize(0.72)) if short
           else base.mark_area(color=smog, opacity=0.75)).encode(y=y)
    says = base.encode(y=alt.Y("forecast:Q", title="AQI"))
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


def forecast_page():
    top("Forecast")
    show_city()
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


def bars(rows, unit=""):
    """Horizontal bars. Each row is a name, a value, and whether to pick it out."""
    top_value = max(value for _, value, _ in rows)
    return '<ul class="bars">' + "".join(
        f'<li{" class=ours" if ours else ""}><span>{name}</span><i><b style="width:{value / top_value:.1%}"></b></i>'
        f"<em>{value:.1f}{unit}</em></li>" for name, value, ours in rows) + "</ul>"


def part_of(name, part, whole, what, aim=None):
    """How many of the days, as a filled part of a bar."""
    mark = f'<u style="left:{aim:.0%}"></u>' if aim else ""
    return (f'<li class="ours"><span>{name}</span><i class="whole"><b style="width:{part / whole:.1%}"></b>{mark}</i>'
            f"<em>{part:.0f} of {whole:.0f} {what}</em></li>")


def more(text):
    return f'<details><summary>Read more</summary><div>{text}</div></details>'


def flow_picture():
    def boxes(items):
        return "<ul>" + "".join(f"<li><b>{name}</b><span>{text}</span></li>" for name, text in items) + "</ul>"
    goes_in = [("Smog so far", "Today and the past week"), ("How today is ending", "Its last three hours"),
               ("Today's weather", "Wind, rain, heat, humidity"), ("Tomorrow's weather", "From a forecast, never the real thing")]
    comes_out = [("Tomorrow's AQI", "The big number"), ("Likely range", "From how far off it was before"),
                 ("Warning", "When a very bad day is likely"), ("Times of day and fog", "Night, morning, afternoon, evening")]
    return (f'<div class="flow"><div><h3>What goes in</h3>{boxes(goes_in)}</div><div class="model"><p><b>The model</b>'
            f"<span>Learned from days since May 2019</span></p></div><div><h3>What comes out</h3>{boxes(comes_out)}</div></div>")


def test_picture():
    steps = [("1. Learn", "From May 2019", "The model studies past days and what the air did next."),
             ("2. Choose", "Oct 2021 to Sep 2024", "Each year is forecast by a model that has only seen the days before it. We keep the best one."),
             ("3. Check", "Oct 2024 to Feb 2025", "The best one forecasts a winter it did not learn from.")]
    return '<ol class="steps">' + "".join(f"<li><b>{name}</b><em>{when}</em><span>{text}</span></li>" for name, when, text in steps) + "</ol>"


def score_picture():
    scores = pd.read_csv(sc.RESULTS / "model_comparison.csv")
    scores = scores[scores.test == "winter 2024-25, both cities"].sort_values("MAE")
    chosen = json.loads((sc.RESULTS / "settings.json").read_text(encoding="utf-8"))["chosen"]
    return bars([(f"{row.model} (used here)" if row.model == chosen else "Guess: same as today" if row.model == sc.BASELINE else row.model,
                  row.MAE, row.model == chosen) for row in scores.itertuples()])


def alarm_picture():
    """One square for each very polluted day: warned of or missed, then the false alarms."""
    scores = pd.read_csv(sc.RESULTS / "hazard_alarm.csv")
    scores = scores[scores.data == "winter 2024-25"].set_index(["city", "level", "rule"])
    picture = ""
    for city, level in (("Lahore", "Hazardous"), ("Islamabad", "Very unhealthy or worse")):
        row = scores.loc[(city, level, f"chance of {sc.ALARM_FROM:.0%} or more")]
        missed = row.bad_days - row.caught
        squares = "<i class=caught></i>" * row.caught + "<i class=missed></i>" * missed + "<i class=false></i>" * row.false_alarms
        picture += (f'<div><h3>{city}: {level.lower()} days</h3><p class="squares" aria-hidden="true">{squares}</p>'
                    f"<p>Warned of <b>{row.caught} of {row.bad_days}</b>, missed {missed}, and gave {row.false_alarms} false alarms.</p></div>")
    return ('<div class="key"><span><i class="caught"></i>Warned</span><span><i class="missed"></i>Missed</span>'
            f'<span><i class="false"></i>False alarm</span></div><div class="pair">{picture}</div>')


def range_picture():
    scores = pd.read_csv(sc.RESULTS / "forecast_range.csv")
    scores = scores[(scores.data == "winter 2024-25") & (scores.range == "from past misses")].set_index("city")
    return '<ul class="bars wide">' + "".join(part_of(city, scores.held[city], scores.days[city], "days", aim=0.8) for city in sc.CITIES) + "</ul>"


def times_picture():
    scores = pd.read_csv(sc.RESULTS / "time_of_day_live.csv").groupby("city")[["MAE", "MAE_same_as_today"]].mean()
    return bars([row for city in sc.CITIES for row in ((f"{city}: forecast", scores.MAE[city], True),
                                                       (f"{city}: same as today", scores.MAE_same_as_today[city], False))])


def fog_picture():
    scores = pd.read_csv(sc.RESULTS / "time_of_day.csv")
    fog = scores[(scores.forecast == "Fog") & (scores.time == "Morning")].set_index("city")
    return '<ul class="bars wide">' + "".join(part_of(city, fog.fog_days_warned[city], fog.fog_days[city], "mornings") for city in sc.CITIES) + "</ul>"


def saved_chance(row):
    chance = getattr(row, ALARMS[row.city][0])
    return "not saved" if pd.isna(chance) else chance_text(chance)


def details_page():
    top("How it works")
    about_forecast = more("""<p>Each evening the model estimates tomorrow's average PM2.5, the fine dust that makes up most of the smog. We show that
as an AQI number.</p><p>The weather forecast it uses was made by the end of yesterday. Tomorrow's real weather is never used.</p>""")
    about_warnings = more(f"""<p>The forecast tends to be too low on the worst days. So we also look at how far off past forecasts were, and work out
the chance that the day passes a dangerous level. From {sc.ALARM_FROM:.0%} we show a warning.</p><p>In Islamabad the warning is for
very unhealthy days, because it has had too few hazardous ones to learn from.</p>""")
    about_times = more("""<p>In Lahore, four more models split tomorrow into night, morning, afternoon and evening. In Islamabad, the day's
forecast follows the pattern of the last seven days. The air errors are from a replay, worked out afterwards.</p>
<p>The fog forecast learned from airport reports since 2019. When the page shows no fog, fog can still happen.</p>""")
    html(f"""<main class="more"><section><h1>How SmogCast works</h1>{flow_picture()}
{about_forecast}
<p class="links"><a href="{REPO}" target="_blank">Code on GitHub</a>
<a href="{REPO}/blob/main/notebooks/SmogCast.ipynb" target="_blank">Notebook with the data and charts</a>
<a href="{REPO}/blob/main/EXPERIMENTS.md" target="_blank">What we tried, and what failed</a></p></section>
<section><h2>How we tested it</h2>{test_picture()}
{more("<p>We looked at the winter days several times while building this, so those results are slightly optimistic.</p>")}</section>
<section><h2>How far off is it?</h2><p>Average error in winter 2024-25, both cities, in µg/m³ of PM2.5. Shorter is better.</p>{score_picture()}
{more("<p>The same comparison for each city, on days the models had not learned from.</p>" + score_table())}</section>
<section><h2>Does it warn of the worst days?</h2><p>Winter 2024-25. Each square is one day.</p>{alarm_picture()}
{about_warnings}</section>
<section><h2>Does the likely range hold?</h2><p>Days in winter 2024-25 when the real air was inside the range. The line marks our
aim, 8 days in 10.</p>{range_picture()}</section>
<section><h2>Times of day and fog</h2><div class="pair"><div><h3>Air: average error</h3><p>In µg/m³, September to December 2026.
Shorter is better.</p>{times_picture()}</div><div><h3>Foggy mornings we warned of</h3><p>In testing on later winters.</p>{fog_picture()}</div></div>
{about_times}</section></main>""")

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
<section><h2>What to be careful about</h2><ul>
<li>This is a student project, not an official warning.</li>
<li>The live sensors are low-cost. After our correction they are typically off by about 30%.</li>
<li>The worst smog days in Lahore tend to be forecast too low.</li></ul></section>
<section><h2>Sources and photos</h2><details><summary>Read more</summary><div><ul>
<li>PM2.5 now: Pakistan Air Quality Initiative sensors, through <a href="https://openaq.org" target="_blank">OpenAQ</a></li>
<li>PM2.5 history: US diplomatic monitors in Lahore and Islamabad, through OpenAQ</li>
<li>Weather: <a href="https://open-meteo.com" target="_blank">Open-Meteo.com</a> (CC BY 4.0), from Copernicus ERA5, the Japan
Meteorological Agency and other weather services</li>
<li>Fog: airport weather reports from Lahore and Islamabad, through the
<a href="https://mesonet.agron.iastate.edu" target="_blank">Iowa Environmental Mesonet</a> and
<a href="https://aviationweather.gov" target="_blank">aviationweather.gov</a></li>
<li>AQI scale: US EPA 2024, for PM2.5 only. Other apps may use other scales, sensors or hours.</li>
<li>Photos: <a href="https://unsplash.com/photos/a-large-white-and-red-building-surrounded-by-trees-qme-nmhIZA8" target="_blank">Badshahi
Mosque</a> by Malik Tayyab and <a href="https://unsplash.com/photos/modern-mosque-with-tall-minarets-against-mountains-deA84YktS-c"
target="_blank">Faisal Mosque</a> by ekrem osmanoglu, under the <a href="https://unsplash.com/license" target="_blank">Unsplash
License</a></li></ul></div></details></section></main>""")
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
