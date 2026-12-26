"""Download archived CAMS PM2.5 forecasts with their issue times.

    python experiments/cams_download.py

Needs a free Atmosphere Data Store account, its CC-BY licence accepted, and
ADS_API_KEY in .env. Forecasts are those issued at 00 UTC, up to 42 hours ahead.
Requests go one at a time, as the service asks. Each covers up to a year, because
almost all the time is spent in the queue. Files already in data/cams are skipped.
"""
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smogcast as sc

FOLDER = sc.DATA / "cams"
API = "https://ads.atmosphere.copernicus.eu/api/retrieve/v1"
DATASET = "cams-global-atmospheric-composition-forecasts"
# Tuning years first, so the test can run before the last file arrives.
PERIODS = [("2023-10-01", "2024-09-30"), ("2022-10-01", "2023-09-30"), ("2021-10-01", "2022-09-30"),
           ("2020-10-01", "2021-09-30"), ("2019-10-01", "2020-09-30"), ("2019-06-01", "2019-09-30"), ("2024-10-01", "2025-02-28")]


def api_key():
    lines = (sc.ROOT / ".env").read_text(encoding="utf-8").splitlines()
    return next(line.split("=", 1)[1].strip() for line in lines if line.startswith("ADS_API_KEY="))


def ask(path, key, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"{API}/{path}", data=data, headers={
        "PRIVATE-TOKEN": key, "Content-Type": "application/json", "User-Agent": "python-client"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def fetch(start, end, key):
    job = ask(f"processes/{DATASET}/execution", key, {"inputs": {
        "variable": ["particulate_matter_2.5um"], "date": [f"{start}/{end}"],
        "time": ["00:00"], "leadtime_hour": [str(h) for h in range(0, 43, 3)], "type": ["forecast"],
        "data_format": "netcdf_zip", "area": [34.2, 73.0, 31.2, 74.8]}})["jobID"]
    while (status := ask(f"jobs/{job}", key)["status"]) in ("accepted", "running"):
        time.sleep(20)
    if status != "successful":
        raise RuntimeError(f"{start}: request {status}")
    link = ask(f"jobs/{job}/results", key)["asset"]["value"]["href"]
    with urllib.request.urlopen(link, timeout=120) as response:
        archive = zipfile.ZipFile(BytesIO(response.read()))
    (FOLDER / f"{start}.nc").write_bytes(archive.read(archive.namelist()[0]))


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    key, failures = api_key(), 0
    for start, end in PERIODS:
        if (FOLDER / f"{start}.nc").exists():
            continue
        try:
            started = time.time()
            fetch(start, end, key)
            print(f"{start}: {time.time() - started:.0f} s", flush=True)
            failures = 0
        except (urllib.error.URLError, TimeoutError, RuntimeError, KeyError) as error:
            failures += 1
            print(f"{start}: {type(error).__name__} {error}", flush=True)
            if failures == 3:
                raise SystemExit("Three failures in a row, stopping. Run again to continue.")
            time.sleep(30)


if __name__ == "__main__":
    main()
