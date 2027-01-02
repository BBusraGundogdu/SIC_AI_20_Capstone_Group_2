"""Build the small extra files the demo needs (flags, zero-price profile, weather points).
Reproduces the definitions of notebook 09_error_analysis (Hilal)."""
import sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
BASE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
PROC, RES = BASE / "data/processed", BASE / "results"
TR_TZ = "Europe/Istanbul"

pred = pd.read_parquet(OUT / "predictions_d1_d2_d3.parquet")
prices = pd.read_parquet(OUT / "prices_test.parquet")
m = pd.read_parquet(PROC / "master_dataset.parquet",
                    columns=["time_utc", "horizon", "ghi_mean", "snowfall_mean", "csi_mean", "elev_max", "hour_tr", "is_holiday", "dow"])
for d in (pred, prices, m): d["time_utc"] = pd.to_datetime(d["time_utc"], utc=True)
m = m.sort_values(["horizon", "time_utc"]).reset_index(drop=True)
m["snow72"] = m.groupby("horizon")["snowfall_mean"].transform(lambda s: s.fillna(0).rolling(72, min_periods=1).sum())
df = (pred[["time_utc", "horizon", "is_night", "cf_true", "cf_pred_lgbm"]]
      .merge(m, on=["time_utc", "horizon"], how="left", validate="one_to_one")
      .merge(prices[["time_utc", "ptf_tl_mwh"]], on="time_utc", how="left", validate="many_to_one"))
day = ~df.is_night.astype(bool)
df["no_weather"] = day & df.ghi_mean.isna()
df["zero_price"] = day & (df.ptf_tl_mwh <= 0)
df["off_day"] = df.is_holiday.astype(bool) | (df.dow == 6)
t = df.time_utc.dt.tz_convert(TR_TZ); month = t.dt.month
df["snow_flag"] = day & month.isin([12, 1, 2]) & (df.snow72 > 2)
flags = df[["time_utc", "horizon", "no_weather", "zero_price", "off_day", "snow_flag"]]
flags.to_parquet(OUT / "demo_flags.parquet", index=False)
print("flags:", flags[["no_weather", "zero_price", "snow_flag"]].sum().to_dict())

# Midday profile on forecast-clear hours, March-June 2026, D+1 (same filter as Figure 8)
c = df[(df.horizon == 1) & day & ~df.no_weather & (df.csi_mean > .85) & month.between(3, 6) & df.hour_tr.between(8, 16)]
c = c.assign(group=np.where(c.zero_price & c.off_day, "zero_off", np.where(~c.zero_price, "price_pos", "other")))
prof = c[c.group != "other"].groupby(["group", "hour_tr"])[["cf_pred_lgbm", "cf_true"]].mean().reset_index()
prof.to_csv(OUT / "demo_zero_price_profile.csv", index=False)
print("profile rows:", len(prof), c.groupby("group").size().to_dict())

for f in ["error_by_weather_type", "error_after_snow", "error_missing_weather", "error_zero_price_matched",
          "error_zero_price_shares", "error_worst_days_d1", "error_by_horizon_season"]:
    shutil.copy(RES / f"{f}.csv", OUT / f"{f}.csv")

pts = """loc_id,name,region,lat,lon,weight,notes
kny,Konya (Karapınar),central,37.71,33.55,0.25,Main YEKA-1 hub
nig,Niğde (Bor),central,37.89,34.56,0.14,G4-BOR-1/2/3 (+300 MWe)
urf,Şanlıurfa (Viranşehir),southeast,37.23,39.76,0.14,G4-VİRANŞEHİR (+200 MWe)
ank,Ankara (Polatlı),central,39.58,32.14,0.08,Central-NW cluster
agr,Ağrı,east,39.72,43.05,0.04,G3-AĞRI (+30 MWe)
kys,Kayseri,central,38.72,35.48,0.07,Central-East hub
krm,Karaman,central,37.18,33.22,0.06,Konya-Karaman basin
gaz,Gaziantep,southeast,37.07,37.38,0.06,G3-GAZİANTEP (+50 MWe)
aks,Aksaray,central,38.37,34.03,0.04,Central basin
mlt,Malatya,east,38.35,38.31,0.04,Eastern transition
afn,Afyonkarahisar,aegean,38.75,30.54,0.04,Inner Aegean
ant,Antalya (Korkuteli),mediterranean,37.06,30.20,0.04,Mediterranean belt
"""
(OUT / "weather_points.csv").write_text(pts, encoding="utf-8")
