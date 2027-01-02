"""Builds the example files of the "try your own plant" tab from the project Drive.
Usage: python prep_example_data.py <HelioCast Drive folder> <app folder>"""
import sys, time
sys.path.insert(0, sys.argv[2] + "")
import numpy as np, pandas as pd
import plant
BASE = sys.argv[1]
locs = pd.read_csv(sys.argv[2] + "/data/weather_points.csv")
tg = pd.read_parquet(f"{BASE}/data/processed/target_cf.parquet")
tg["time_utc"] = pd.to_datetime(tg.time_utc, utc=True)
tg = tg[tg.time_utc >= plant.ARCHIVE_START]
raws = [pd.read_parquet(f"{BASE}/data/raw/weather/icon_seamless_{l}.parquet") for l in locs.loc_id]
tt = pd.DatetimeIndex(tg.time_utc)
t = time.time()
frames = plant.weather_features(raws, locs, tt, {h: f"_previous_day{d}" for h, d in plant.HORIZON_TO_DAY.items()})
print("features", round(time.time() - t, 1), "s")
ex = pd.concat([f.reset_index(names="time_utc") for f in frames.values()], ignore_index=True)
ex[ex.columns.difference(["time_utc", "horizon"])] = ex[ex.columns.difference(["time_utc", "horizon"])].astype("float32")
ex.to_parquet(sys.argv[2] + "/data/example_weather_features.parquet", index=False)
pd.DataFrame({"time_utc": tg.time_utc, "power_mw": tg.gen_mw.round(2), "capacity_mw": tg.capacity_mw.round(2)}).to_parquet(
    sys.argv[2] + "/data/example_national.parquet", index=False)
# compare with master features (sanity): weighted ghi mean
m = pd.read_parquet(f"{BASE}/data/processed/master_dataset.parquet", columns=["time_utc", "horizon", "ghi_mean", "csi_mean", "cc_mean"])
m["time_utc"] = pd.to_datetime(m.time_utc, utc=True)
j = ex.merge(m, on=["time_utc", "horizon"])
print("corr ghi vs master ghi_mean:", round(j.ghi.corr(j.ghi_mean), 4), " mean ratio:", round(j.ghi.mean() / j.ghi_mean.mean(), 4))
print("corr cc:", round(j.cc.corr(j.cc_mean), 4), " csi:", round(j.csi.corr(j.csi_mean), 3))
