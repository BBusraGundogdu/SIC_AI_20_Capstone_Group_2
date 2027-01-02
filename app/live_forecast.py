"""HelioCast TR - daily live forecast (run every day at 10:00 Türkiye time by GitHub Actions).

1. Trains the compact model of plant.py on the national example data (12 locations, no recent-output lags).
2. Downloads today's DWD ICON forecast from Open-Meteo and forecasts D+1, D+2, D+3.
3. Appends the forecast to data/live/forecast_log.csv.
4. If EPIAS_USERNAME / EPIAS_PASSWORD are set (GitHub Secrets), downloads the last days of the actual
   YEKDEM licensed solar output and writes data/live/actuals.csv, so the demo can score past forecasts.
No password is ever written to a file.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plant  # noqa: E402

DATA = HERE / "data"
LIVE = DATA / "live"
TR_TZ = "Europe/Istanbul"


def train_models():
    ex = pd.read_parquet(DATA / "example_weather_features.parquet")
    ex["time_utc"] = pd.to_datetime(ex["time_utc"], utc=True)
    nat = pd.read_parquet(DATA / "example_national.parquet")
    nat["time_utc"] = pd.to_datetime(nat["time_utc"], utc=True)
    nat = nat.set_index("time_utc")
    cf = (nat.power_mw / nat.capacity_mw).clip(0, 1.1)
    frames = {h: plant.calendar_and_lags(g.drop(columns="horizon").set_index("time_utc"), cf, h)
              for h, g in ex.groupby("horizon")}
    out, models = plant.train_and_test(frames, cf, live_lags=False)
    return out, models, cf, float(nat.capacity_mw.iloc[-1])


def epias_actuals(days=10):
    user, pwd = os.environ.get("EPIAS_USERNAME"), os.environ.get("EPIAS_PASSWORD")
    if not user or not pwd:
        print("EPİAŞ secrets not set: actuals skipped")
        return None
    s = requests.Session()
    r = s.post("https://giris.epias.com.tr/cas/v1/tickets", data={"username": user, "password": pwd},
               headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "text/plain"}, timeout=30)
    r.raise_for_status()
    tgt = r.text.strip()
    end = pd.Timestamp.now(tz=TR_TZ).normalize()
    start = end - pd.Timedelta(days=days)
    iso = lambda ts: ts.strftime("%Y-%m-%dT%H:%M:%S") + "+03:00"
    js = s.post("https://seffaflik.epias.com.tr/electricity-service/v1/renewables/data/licensed-realtime-generation",
                json={"startDate": iso(start), "endDate": iso(end + pd.Timedelta(hours=23))},
                headers={"TGT": tgt, "Accept": "application/json"}, timeout=60)
    js.raise_for_status()
    df = pd.DataFrame(js.json().get("items", []))
    if df.empty:
        return None
    t = pd.to_datetime(df["date"])
    t = t.dt.tz_localize(TR_TZ) if t.dt.tz is None else t
    return pd.DataFrame({"time_utc": t.dt.tz_convert("UTC"), "actual_mw": pd.to_numeric(df["gunes"], errors="coerce")})


def main():
    LIVE.mkdir(parents=True, exist_ok=True)
    out, models, cf, cap = train_models()
    locs = pd.read_csv(DATA / "weather_points.csv")
    raws = []
    for r in locs.itertuples():
        raws.append(plant.fetch_forecast(float(r.lat), float(r.lon)))
        time.sleep(0.3)
    fc = plant.forecast_next_days(models, {h: o["Q"] for h, o in out.items()}, raws, locs, cf)
    issue = pd.Timestamp.now(tz=TR_TZ)
    fc.insert(0, "issue_date", issue.strftime("%Y-%m-%d"))
    fc["issue_time_tr"] = issue.strftime("%Y-%m-%d %H:%M")
    fc["capacity_mw"] = cap
    for q in ["q10", "q50", "q90"]:
        fc[q] = fc[q].round(4)
    fc["time_utc"] = pd.to_datetime(fc["time_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    log = LIVE / "forecast_log.csv"
    if log.exists():
        old = pd.read_csv(log)
        old = old[old.issue_date != fc.issue_date.iloc[0]]          # re-running the same day replaces that day
        fc = pd.concat([old, fc], ignore_index=True)
    fc.to_csv(log, index=False)
    print(f"forecast written: {log} ({len(fc)} rows)")

    try:
        act = epias_actuals()
        if act is not None:
            path = LIVE / "actuals.csv"
            if path.exists():
                old = pd.read_csv(path)
                old["time_utc"] = pd.to_datetime(old["time_utc"], utc=True)
                act = pd.concat([old, act]).drop_duplicates("time_utc", keep="last")
            act.sort_values("time_utc").to_csv(path, index=False)
            print(f"actuals written: {path} ({len(act)} rows)")
    except Exception as e:  # the forecast is still saved
        print("actuals failed:", str(e)[:200])


if __name__ == "__main__":
    main()
