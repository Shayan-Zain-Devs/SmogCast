"""Download PM2.5 history for the Lahore and Islamabad areas from OpenAQ.

Needs OPENAQ_API_KEY in .env. Finished sensors are kept in data/raw/pm25, so
an interrupted run resumes. Delete that folder to download everything again.

Writes:
  data/pm25_sensors.csv    one row per sensor
  data/pm25_daily.csv      daily means for every sensor
  data/pm25_us_hourly.csv  hourly values for the US diplomatic monitors
"""
import csv
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "pm25"
API = "https://api.openaq.org/v3/"
# min lon, min lat, max lon, max lat. The Islamabad box includes Rawalpindi.
AREAS = {
    "Lahore": "74.10,31.30,74.60,31.75",
    "Islamabad": "72.80,33.45,73.35,33.85",
}
US_SENSORS = {25135, 25066, 1343270}
PAGE = 1000
SECONDS_BETWEEN_REQUESTS = 1.05  # stay under OpenAQ's per-minute limit
SENSOR_FIELDS = ["sensor_id", "location_id", "city", "name", "provider", "owner",
                 "is_reference", "lat", "lon", "first_utc", "last_utc"]
ROW_FIELDS = ["sensor_id", "time_local", "pm25", "hours"]

_lock = threading.Lock()
_next_slot = 0.0


def load_key():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENAQ_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("OPENAQ_API_KEY is missing from .env")


KEY = load_key()


def get(path, **query):
    global _next_slot
    url = API + path + "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(
        url, headers={"X-API-Key": KEY, "User-Agent": "python-client"})
    for attempt in range(6):
        with _lock:
            slot = max(time.monotonic(), _next_slot)
            _next_slot = slot + SECONDS_BETWEEN_REQUESTS
        time.sleep(max(0, slot - time.monotonic()))
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)["results"]
        except urllib.error.HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"HTTP {error.code} for {path}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 5:
                raise RuntimeError(f"No response for {path}") from None
        time.sleep(10 * (attempt + 1))


def pages(path, **query):
    page = 1
    while True:
        results = get(path, limit=PAGE, page=page, **query)
        yield from results
        if len(results) < PAGE:
            return
        page += 1


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with partial.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_sensors():
    sensors = []
    for city, bbox in AREAS.items():
        for loc in pages("locations", bbox=bbox, parameters_id=2):
            if not loc["datetimeFirst"]:
                continue  # registered but never reported
            for sensor in loc["sensors"]:
                if sensor["parameter"]["name"] == "pm25":
                    sensors.append({
                        "sensor_id": sensor["id"],
                        "location_id": loc["id"],
                        "city": city,
                        "name": loc["name"].strip(),
                        "provider": loc["provider"]["name"],
                        "owner": loc["owner"]["name"],
                        "is_reference": loc["isMonitor"],
                        "lat": loc["coordinates"]["latitude"],
                        "lon": loc["coordinates"]["longitude"],
                        "first_utc": loc["datetimeFirst"]["utc"],
                        "last_utc": loc["datetimeLast"]["utc"],
                    })
    return sensors


def fetch(job):
    """Save one sensor's days, or one year of its hours, to its own file."""
    sensor_id, kind, year = job
    path = RAW / f"{kind}_{sensor_id}{f'_{year}' if year else ''}.csv"
    if path.exists():
        return path, None
    query = {}
    if year:
        query = {"datetime_from": f"{year}-01-01T00:00:00Z",
                 "datetime_to": f"{year + 1}-01-01T00:00:00Z"}
    try:
        rows = [{
            "sensor_id": sensor_id,
            "time_local": r["period"]["datetimeFrom"]["local"],
            "pm25": r["value"],
            "hours": r["coverage"]["observedCount"],
        } for r in pages(f"sensors/{sensor_id}/{kind}", **query)]
    except RuntimeError as error:
        return path, str(error)
    write_csv(path, ROW_FIELDS, rows)
    return path, None


def combine(paths, target):
    rows = {}
    for path in paths:
        for row in read_csv(path):
            rows[int(row["sensor_id"]), row["time_local"]] = row
    write_csv(target, ROW_FIELDS, [rows[key] for key in sorted(rows)])
    return len(rows)


def main():
    sensors = find_sensors()
    write_csv(DATA / "pm25_sensors.csv", SENSOR_FIELDS, sensors)
    this_year = datetime.now(timezone.utc).year
    jobs = [(s["sensor_id"], "days", None) for s in sensors]
    for s in sensors:
        if s["sensor_id"] in US_SENSORS:
            first, last = int(s["first_utc"][:4]), int(s["last_utc"][:4])
            jobs += [(s["sensor_id"], "hours", year)
                     for year in range(first, min(last, this_year) + 1)]
    print(f"{len(sensors)} sensors, {len(jobs)} downloads", flush=True)

    done = {"days": [], "hours": []}
    failures = []
    with ThreadPoolExecutor(8) as pool:
        for n, (job, (path, error)) in enumerate(zip(jobs, pool.map(fetch, jobs)), 1):
            if error:
                failures.append(f"{job}: {error}")
            else:
                done[job[1]].append(path)
            if n % 20 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    if failures:
        raise SystemExit("Incomplete, run again to resume:\n" + "\n".join(failures))
    print("daily rows:", combine(done["days"], DATA / "pm25_daily.csv"))
    print("US hourly rows:", combine(done["hours"], DATA / "pm25_us_hourly.csv"))


if __name__ == "__main__":
    main()
