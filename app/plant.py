"""HelioCast TR - "try your own plant" prototype.

Same recipe as the main project, in a compact form that runs inside the Streamlit demo:
  * weather: archived DWD ICON forecasts from Open-Meteo (previous-runs API),
    D+1 -> previous_day2, D+2 -> previous_day3, D+3 -> previous_day4 (no leakage);
  * target: hourly capacity factor = power / capacity;
  * model: LightGBM quantile regression (q10, q50, q90) per horizon,
    80% band widened with split conformal calibration;
  * check: last 20% of the days are held out and compared with persistence.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

try:                                   # LightGBM as in the project; scikit-learn if it cannot load on the server
    import lightgbm as lgb
    ENGINE = "LightGBM"
except Exception:                      # e.g. missing libgomp on the host
    lgb = None
    from sklearn.ensemble import HistGradientBoostingRegressor
    ENGINE = "HistGradientBoosting"

PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MODEL = "icon_seamless"
ARCHIVE_START = pd.Timestamp("2024-01-22", tz="UTC")   # ICON archive is complete from here
TR_TZ = "Europe/Istanbul"
HORIZON_TO_DAY = {1: 2, 2: 3, 3: 4}
PRECEDING = {"shortwave_radiation": "ghi", "direct_normal_irradiance": "dni",
             "diffuse_radiation": "dhi", "snowfall": "snowfall"}
INSTANT = {"temperature_2m": "t2m", "cloud_cover": "cc"}
OM_VARS = list(PRECEDING) + list(INSTANT)
QUANTILES = (0.1, 0.5, 0.9)
PARAMS = dict(num_leaves=15, learning_rate=0.05, n_estimators=300, min_child_samples=30,
              colsample_bytree=0.8, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
              objective="quantile", verbose=-1, random_state=42)
FEATURES_WX = ["ghi", "dni", "dhi", "cc", "t2m", "snowfall", "snow72", "elev", "cs_ghi", "csi",
               "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
FEATURES = FEATURES_WX + ["lag_same_hour", "lag_day_mean"]


# --------------------------------------------------------------------------- Open-Meteo
def _get(url, params, tries=3):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.RequestException as e:   # network hiccup: wait and retry
            last = type(e).__name__
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"Open-Meteo request failed ({last})")


def fetch_history(lat, lon, start, end):
    """Archived forecasts (previous_day2/3/4) for one point, hourly UTC, in yearly chunks."""
    hourly = [f"{v}_previous_day{d}" for d in sorted(HORIZON_TO_DAY.values()) for v in OM_VARS]
    parts, s = [], pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    while s <= end:
        e = min(s + pd.DateOffset(years=1) - pd.Timedelta(days=1), end)
        js = _get(PREV_RUNS_URL, {"latitude": float(lat), "longitude": float(lon), "start_date": f"{s:%Y-%m-%d}",
                                  "end_date": f"{e:%Y-%m-%d}", "hourly": ",".join(hourly), "models": MODEL,
                                  "timezone": "GMT"})
        parts.append(pd.DataFrame(js["hourly"]))
        s = e + pd.Timedelta(days=1)
    raw = pd.concat(parts, ignore_index=True)
    raw["time_utc"] = pd.to_datetime(raw.pop("time"), utc=True)
    return raw.drop_duplicates("time_utc").sort_values("time_utc").reset_index(drop=True)


def fetch_forecast(lat, lon):
    """Latest ICON forecast for one point (today and the next 4 days), renamed to the archive's day-4 columns
    so the same feature code can read it."""
    js = _get(FORECAST_URL, {"latitude": float(lat), "longitude": float(lon), "hourly": ",".join(OM_VARS),
                             "models": MODEL, "forecast_days": 5, "past_days": 3, "timezone": "GMT"})
    raw = pd.DataFrame(js["hourly"])
    raw["time_utc"] = pd.to_datetime(raw.pop("time"), utc=True)
    return raw


# --------------------------------------------------------------------------- features
def solar_elevation(t_utc, lat, lon):
    """Sun elevation in degrees (NOAA approximation), at the middle of each hour."""
    t = pd.DatetimeIndex(t_utc) + pd.Timedelta(minutes=30)
    doy = t.dayofyear.to_numpy()
    hour = t.hour.to_numpy() + t.minute.to_numpy() / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    ha = np.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    sin_e = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(sin_e, -1, 1)))


def _align(raw, suffix, target_times):
    """Project rule: hour h gets the preceding-hour value stamped h+1, and the mean of h and h+1 for instant values."""
    idx = pd.date_range(target_times.min(), target_times.max() + pd.Timedelta(hours=1), freq="h")
    r = raw.set_index("time_utc").reindex(idx)
    out = {}
    for om, short in PRECEDING.items():
        out[short] = pd.to_numeric(r[f"{om}{suffix}"], errors="coerce").shift(-1).reindex(target_times).to_numpy()
    for om, short in INSTANT.items():
        s = pd.to_numeric(r[f"{om}{suffix}"], errors="coerce")
        out[short] = (0.5 * (s + s.shift(-1))).reindex(target_times).to_numpy()
    return pd.DataFrame(out, index=target_times)


def weather_features(raws, locs, target_times, suffix_for_h):
    """Capacity-weighted mean of the weather over the locations, plus sun geometry.
    raws: list of raw frames (same order as locs); suffix_for_h: dict horizon -> column suffix."""
    w = np.asarray(locs["weight"], dtype=float)
    w = w / w.sum()
    frames = {}
    for h, suffix in suffix_for_h.items():
        acc, elev, cs = None, 0.0, 0.0
        for (_, loc), raw, wi in zip(locs.iterrows(), raws, w):
            a = _align(raw, suffix, target_times)
            acc = a * wi if acc is None else acc.add(a * wi)     # NaN if one location is missing
            e = solar_elevation(target_times, loc["lat"], loc["lon"])
            elev = elev + wi * e
            se = np.sin(np.radians(np.clip(e, 0.5, 90)))
            cs = cs + wi * np.where(e > 0, 1098 * se * np.exp(-0.057 / se), 0.0)   # Haurwitz clear sky
        f = acc.copy()
        f["elev"], f["cs_ghi"] = elev, cs
        f["csi"] = np.where(f["cs_ghi"] > 20, f["ghi"] / np.maximum(f["cs_ghi"], 1), np.nan).clip(0, 1.5)
        f["snow72"] = f["snowfall"].fillna(0).rolling(72, min_periods=1).sum()
        f["horizon"] = h
        frames[h] = f
    return frames


def calendar_and_lags(f, cf, h):
    """Calendar features and lags that respect the issue time (day D 10:00; output known up to D-1 23:00)."""
    t = f.index.tz_convert(TR_TZ)
    hr = t.hour.to_numpy()
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    doy = t.dayofyear.to_numpy()
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    lag = cf.reindex(f.index - pd.Timedelta(days=h + 1))          # same hour on day D-1
    f["lag_same_hour"] = lag.to_numpy()
    day_mean = cf.tz_convert(TR_TZ)
    day_mean = day_mean[day_mean > 0.001].groupby(day_mean[day_mean > 0.001].index.normalize()).mean()
    d_issue = (t.normalize() - pd.Timedelta(days=h + 1))
    f["lag_day_mean"] = day_mean.reindex(d_issue).to_numpy()
    return f


# --------------------------------------------------------------------------- model
def _fit(X, y, q):
    if lgb is not None:
        m = lgb.LGBMRegressor(**{**PARAMS, "alpha": q})
    else:
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_leaf_nodes=15, learning_rate=0.05,
                                          max_iter=300, min_samples_leaf=30, l2_regularization=1.0, random_state=42)
    m.fit(X, y)
    return m


def _predict(models, X):
    if "features" in models:
        X = X[models["features"]]
    p = np.column_stack([np.clip(models[q].predict(X), 0, 1.05) for q in QUANTILES])
    return np.sort(p, axis=1)


def train_and_test(frames, cf, test_share=0.2, live_lags=True):
    """Per horizon: train on the first 80% of days (last 20% of those for calibration), test on the rest."""
    out, models_all = {}, {}
    for h, f in frames.items():
        d = f.assign(cf=cf.reindex(f.index).to_numpy()).dropna(subset=["cf"])
        d = d[d.elev > 0]
        days = np.sort(d.index.tz_convert(TR_TZ).normalize().unique())
        if len(days) < 120:
            raise ValueError("at least 120 days of data are needed")
        cut = days[int(len(days) * (1 - test_share))]
        cal_cut = days[int(len(days) * (1 - test_share) * 0.8)]
        dn = d.index.tz_convert(TR_TZ).normalize()
        core, cal, test = d[dn < cal_cut], d[(dn >= cal_cut) & (dn < cut)], d[dn >= cut]
        m = {q: _fit(core[FEATURES], core.cf, q) for q in QUANTILES}
        pc = _predict(m, cal[FEATURES])
        s = np.maximum(pc[:, 0] - cal.cf.values, cal.cf.values - pc[:, 2])
        n = len(s)
        Q = float(np.sort(s)[min(int(np.ceil((n + 1) * 0.8)), n) - 1])
        pt = _predict(m, test[FEATURES])
        res = test[["cf", "lag_same_hour"]].copy()
        res["q10"], res["q50"], res["q90"] = np.clip(pt[:, 0] - Q, 0, None), pt[:, 1], pt[:, 2] + Q
        daylight = test.elev > 5
        r = res[daylight]
        mae = lambda a: float(np.nanmean(np.abs(a - r.cf)))
        pers = r.lag_same_hour.fillna(0)
        out[h] = dict(result=res, Q=Q, n_train=len(core) + len(cal), n_test=int(daylight.sum()),
                      test_start=cut, test_end=days[-1],
                      nmae=100 * mae(r.q50), nmae_pers=100 * mae(pers), skill=1 - mae(r.q50) / mae(pers),
                      coverage=100 * float(((r.cf >= r.q10) & (r.cf <= r.q90)).mean()),
                      width=100 * float((r.q90 - r.q10).mean()))
        # final models on all days, for the live forecast (without lags if the data is not up to date)
        feats = FEATURES if live_lags else FEATURES_WX
        models_all[h] = {"features": feats, **{q: _fit(d[feats], d.cf, q) for q in QUANTILES}}
    return out, models_all


def forecast_next_days(models_all, Qs, fc_raws, locs, cf, now_utc=None):
    """Forecast D+1..D+3 from today's ICON forecast (day D = today in Türkiye)."""
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else now_utc
    today = now.tz_convert(TR_TZ).normalize()
    t0 = max(r.time_utc.min() for r in fc_raws)
    t1 = min(r.time_utc.max() for r in fc_raws) - pd.Timedelta(hours=1)
    tt_all = pd.date_range(t0, t1, freq="h")
    rows = []
    for h, models in models_all.items():
        day = today + pd.Timedelta(days=h)
        tt = pd.date_range(day, day + pd.Timedelta(hours=23), freq="h").tz_convert("UTC")
        f_all = weather_features(fc_raws, locs, tt_all, {h: ""})[h]       # long window so snow72 is right
        f = calendar_and_lags(f_all.reindex(tt), cf, h)
        p = _predict(models, f[FEATURES])
        night = f.elev.to_numpy() <= 0
        p[night] = 0
        rows.append(pd.DataFrame({"time_utc": tt, "horizon": h, "q10": np.clip(p[:, 0] - Qs[h], 0, None),
                                  "q50": p[:, 1], "q90": np.where(night, 0, p[:, 2] + Qs[h])}))
    return pd.concat(rows, ignore_index=True)


def read_user_csv(file, capacity_default):
    """Flexible reader: first column = time (Türkiye local), a power column in MW, optional capacity column."""
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    text = raw.decode("utf-8-sig", errors="replace")
    sep = ";" if text.count(";") > text.count(",") else ","
    from io import StringIO
    df = pd.read_csv(StringIO(text), sep=sep, decimal="," if sep == ";" else ".")
    cols = {c.lower().strip(): c for c in df.columns}
    tcol = next((cols[c] for c in cols if c in ("time", "time_tr", "zaman", "tarih", "datetime", "date")), df.columns[0])
    pcol = next((cols[c] for c in cols if c in ("power_mw", "uretim_mw", "üretim_mw", "generation_mw", "mw", "power")), None)
    if pcol is None:
        num = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])]
        if not num:
            raise ValueError("no numeric power column found")
        pcol = num[0]
    ccol = next((cols[c] for c in cols if c in ("capacity_mw", "kapasite_mw", "kurulu_guc_mw")), None)
    t = pd.to_datetime(df[tcol], dayfirst=sep == ";", errors="coerce")
    if t.dt.tz is None:
        t = t.dt.tz_localize(TR_TZ, ambiguous="NaT", nonexistent="NaT")
    s = pd.DataFrame({"t": t.dt.tz_convert("UTC"), "p": pd.to_numeric(df[pcol], errors="coerce"),
                      "c": pd.to_numeric(df[ccol], errors="coerce") if ccol else float(capacity_default)}).dropna(subset=["t"])
    s = s.set_index("t").sort_index().resample("h").mean()
    cap = s["c"].ffill().bfill()
    ratio = s["p"] / cap
    if (ratio > 1.05).mean() > 0.01:        # output above capacity in many hours: capacity is probably wrong
        raise ValueError(f"capacity:{s['p'].quantile(0.999):.1f}")
    cf = ratio.clip(0, 1.1)
    return cf.dropna(), cap
