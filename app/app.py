"""HelioCast TR — Streamlit demo.

Replays the test year (Nov 2025 – Oct 2026) from saved result files:
no EPİAŞ login and no live API calls are needed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
TR_TZ = "Europe/Istanbul"
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"

st.set_page_config(page_title="HelioCast TR", page_icon="☀️", layout="wide")

# --------------------------------------------------------------------------- texts
T = {
    "tr": dict(
        lang="Dil", title="HelioCast TR — Güneş üretimi tahmini",
        subtitle="YEKDEM kapsamındaki lisanslı güneş santrallerinin saatlik üretimi, 1–3 gün öncesinden, belirsizlik aralığıyla. "
                 "Test yılı: Kasım 2025 – Ekim 2026 (model bu yılı eğitimde hiç görmedi).",
        k_err="D+1 ortalama hata", k_err_d="CLIPER: {v:.1f}%", k_skill="Beceri skoru (D+1)", k_skill_d="0 = CLIPER kadar iyi",
        k_save="Yıllık maliyet tasarrufu (D+1)", k_save_d="−{v:.1f}% (yaklaşık)", k_months="CLIPER'dan iyi olduğu ay",
        tabs=["📈 Tahmin", "🎯 Başarı", "🔍 Neden bu tahmin?", "💰 Maliyet ve etki", "ℹ️ Hakkında"],
        day="Başlangıç günü", days="Gösterilecek gün sayısı", horizon="Vade", unit="Birim",
        unit_cf="Kapasite faktörü", unit_mw="MW", actual="Gerçek", band="%80 aralık (kalibre)",
        f_title="Gerçek üretim ve tahminler", hour_axis="Tarih ve saat (Türkiye saati)",
        sel_err="Seçilen günlerde ortalama hata", sel_cost="Seçilen günlerde yaklaşık dengesizlik maliyeti",
        band_note="Mavi bant %80 aralık: split conformal yöntemle kalibre edildi. Test yılında gerçek üretim saatlerin %81–82'sinde bu bandın içinde kaldı (hedef %80).",
        by_h="Vadeye göre sonuçlar (test yılı, gündüz saatleri)", by_m="Aylara göre beceri skoru (CLIPER'a göre)",
        by_s="Mevsime göre hata (nMAE)", model="Model", skill="Beceri", cov="%80 kapsama (%)", width="%80 genişlik (kapasitenin %'si)",
        seasons={"Winter": "Kış", "Spring": "İlkbahar", "Summer": "Yaz", "Autumn": "Sonbahar"},
        nmae_axis="nMAE (kurulu gücün %'si)", skill_axis="Beceri skoru", month_axis="Test ayı",
        why_intro="Bir saat seçin: model önce ortalama bir değerle başlar, sonra her bilgi grubu tahmini yukarı ya da aşağı iter. "
                  "Katkıların toplamı modelin tahminidir (SHAP).",
        why_period="Dönem", why_day="Gün", why_hour="Saat (TR)", why_title="Bu tahmin nasıl oluştu? (D+1 medyan model)",
        why_base="Ortalama tahmin", why_pred="Tahmin", why_act="Gerçek", why_contrib="Tahmine katkı (kapasite faktörü)",
        why_up="yukarı iten", why_down="aşağı çeken",
        why_sum="**{t}** için model ortalama **{b:.2f}** ile başladı. En büyük etki **{g}** grubundan geldi ({d} {v:+.2f}). "
                "Sonuç tahmin **{p:.2f}**, gerçek değer **{a:.2f}**.",
        why_global="Genel tablo: model ortalamada en çok neye bakıyor?", why_share="Payı (%)",
        why_limit="SHAP yalnızca kaydedilen modellerin ayları için hesaplandı: Ekim 2026 (D+1, D+2, D+3) ve Ocak 2026 (D+1).",
        groups={"Global radiation (GHI)": "Toplam ışınım (GHI)", "Direct radiation (DNI)": "Doğrudan ışınım (DNI)",
                "Diffuse radiation (DHI)": "Yayınık ışınım (DHI)", "Clear-sky index": "Açık gök indeksi",
                "Cloud cover": "Bulutluluk", "Temperature": "Sıcaklık", "Snowfall": "Kar yağışı",
                "Past output (lags)": "Geçmiş üretim", "Sun geometry": "Güneş konumu", "Calendar": "Takvim"},
        c_title="Yaklaşık dengesizlik maliyeti, CLIPER ve LightGBM", c_axis="Milyon TL (test yılı)",
        c_month="Aylara göre tasarruf (D+1)", c_save="Tasarruf (M TL)", plant="100 MWe'lik bir santral için yıllık tasarruf",
        energy="Önlenen dengesizlik enerjisi (D+1)", co2="Yaklaşık CO₂ etkisi (D+1, SKA 13)",
        homes="≈ {v:,.0f} hanenin yıllık tüketimi", co2_d="muhafazakâr aralık",
        c_note="Maliyet = |gerçek − tahmin| × kapasite × birim dengesizlik fiyatı, birim fiyat = |PTF − SMF| + 0,03 × max(PTF, SMF). "
               "Bu bir uzlaştırma tutarı değil, yaklaşık bir göstergedir.",
        about="""
**Ne yapıyor?** Türkiye'deki YEKDEM kapsamındaki lisanslı güneş santrallerinin (≈1,5–2,1 GW) toplam saatlik üretimini,
kurulu gücün oranı (kapasite faktörü) olarak 1, 2 ve 3 gün öncesinden tahmin ediyor.

**Nasıl?** Açık veriler: EPİAŞ (üretim, fiyat), Open-Meteo arşivlenmiş DWD ICON hava tahminleri (12 lokasyon), pvlib (güneş konumu).
Model: quantile LightGBM (her vade ve %10/%50/%90 için ayrı model), 126 özellik, her test ayı için yeniden eğitim.
Karşılaştırma: persistence, klimatoloji ve CLIPER.
%80 belirsizlik aralığı split conformal yöntemle (CQR) kalibre edildi; nokta tahmini değişmedi.

**Sızıntı yok:** Her tahmin, D günü saat 10:00'da gerçekten bilinen bilgilerle yapılır (2–4 gün önceki hava tahminleri, D−1 23:00'e kadarki üretim).

**Ekip:** Hilal Yiğit, Resul Argın, Barış Uyğun, Büşra Gündoğdu · SIC AI Capstone, Grup 2 · Eğitmen: Eda Nur Saruhan.
""",
    ),
    "en": dict(
        lang="Language", title="HelioCast TR — Solar output forecast",
        subtitle="Hourly output of licensed YEKDEM solar plants in Türkiye, 1–3 days ahead, with an uncertainty interval. "
                 "Test year: November 2025 – October 2026 (never seen in training).",
        k_err="D+1 mean error", k_err_d="CLIPER: {v:.1f}%", k_skill="Skill score (D+1)", k_skill_d="0 = as good as CLIPER",
        k_save="Yearly cost saving (D+1)", k_save_d="−{v:.1f}% (approximate)", k_months="Months better than CLIPER",
        tabs=["📈 Forecast", "🎯 Accuracy", "🔍 Why this forecast?", "💰 Cost and impact", "ℹ️ About"],
        day="Start day", days="Days to show", horizon="Horizon", unit="Unit",
        unit_cf="Capacity factor", unit_mw="MW", actual="Actual", band="80% interval (calibrated)",
        f_title="Actual output and forecasts", hour_axis="Date and hour (Türkiye time)",
        sel_err="Mean error over the selected days", sel_cost="Approximate imbalance cost over the selected days",
        band_note="The blue band is the 80% interval, calibrated with split conformal prediction. In the test year actual output fell inside it in 81–82% of hours (target 80%).",
        by_h="Results by horizon (test year, daylight hours)", by_m="Skill score by month (vs CLIPER)",
        by_s="Error by season (nMAE)", model="Model", skill="Skill", cov="80% coverage (%)", width="80% width (% of capacity)",
        seasons={"Winter": "Winter", "Spring": "Spring", "Summer": "Summer", "Autumn": "Autumn"},
        nmae_axis="nMAE (% of capacity)", skill_axis="Skill score", month_axis="Test month",
        why_intro="Pick an hour: the model starts from an average value, then each group of inputs pushes the forecast up or down. "
                  "The contributions add up to the forecast (SHAP).",
        why_period="Period", why_day="Day", why_hour="Hour (TR)", why_title="How was this forecast built? (D+1 median model)",
        why_base="Average forecast", why_pred="Forecast", why_act="Actual", why_contrib="Contribution to forecast (capacity factor)",
        why_up="pushing up", why_down="pulling down",
        why_sum="For **{t}** the model started from the average **{b:.2f}**. The biggest effect came from **{g}** ({d} {v:+.2f}). "
                "Final forecast **{p:.2f}**, actual value **{a:.2f}**.",
        why_global="Overall: what does the model look at most?", why_share="Share (%)",
        why_limit="SHAP is computed only for the months of the saved models: October 2026 (D+1, D+2, D+3) and January 2026 (D+1).",
        groups={g: g for g in ["Global radiation (GHI)", "Direct radiation (DNI)", "Diffuse radiation (DHI)", "Clear-sky index",
                               "Cloud cover", "Temperature", "Snowfall", "Past output (lags)", "Sun geometry", "Calendar"]},
        c_title="Approximate imbalance cost, CLIPER vs LightGBM", c_axis="Million TL (test year)",
        c_month="Saving by month (D+1)", c_save="Saving (M TL)", plant="Yearly saving for a 100 MWe plant",
        energy="Avoided imbalance energy (D+1)", co2="Approximate CO₂ effect (D+1, SDG 13)",
        homes="≈ yearly use of {v:,.0f} homes", co2_d="conservative range",
        c_note="Cost = |actual − forecast| × capacity × unit imbalance price, with unit price = |PTF − SMF| + 0.03 × max(PTF, SMF). "
               "This is an approximate indicator, not a settlement amount.",
        about="""
**What it does:** forecasts the total hourly output of licensed YEKDEM solar plants in Türkiye (≈1.5–2.1 GW) as a share of
installed capacity (capacity factor), 1, 2 and 3 days ahead.

**How:** open data from EPİAŞ (generation, prices), archived DWD ICON weather forecasts from Open-Meteo (12 locations) and
pvlib (sun position). Model: quantile LightGBM (separate models per horizon and for 10% / 50% / 90%), 126 features,
retrained for every test month. Compared against persistence, climatology and CLIPER.
The 80% uncertainty interval is calibrated with split conformal prediction (CQR); the point forecast is unchanged.

**No leakage:** every forecast uses only what was known at 10:00 on the issue day (weather forecasts made 2–4 days earlier,
generation up to 23:00 the day before).

**Team:** Hilal Yiğit, Resul Argın, Barış Uyğun, Büşra Gündoğdu · SIC AI Capstone, Group 2 · Instructor: Eda Nur Saruhan.
""",
    ),
}


# --------------------------------------------------------------------------- data
@st.cache_data
def load():
    pred = pd.read_parquet(DATA / "predictions_d1_d2_d3.parquet")
    pred["time_utc"] = pd.to_datetime(pred["time_utc"], utc=True)
    pred["t"] = pred["time_utc"].dt.tz_convert(TR_TZ)
    prices = pd.read_parquet(DATA / "prices_test.parquet")
    prices["time_utc"] = pd.to_datetime(prices["time_utc"], utc=True)
    pred = pred.merge(prices, on="time_utc", how="left")
    shap_df = pd.read_parquet(DATA / "shap_group_contrib.parquet")
    shap_df["time_utc"] = pd.to_datetime(shap_df["time_utc"], utc=True)
    shap_df["t"] = shap_df["time_utc"].dt.tz_convert(TR_TZ)
    m_h = pd.read_csv(DATA / "metrics_lgbm_by_horizon.csv")
    m_m = pd.read_csv(DATA / "metrics_lgbm_by_horizon_month.csv")
    m_s = pd.read_csv(DATA / "metrics_lgbm_by_horizon_season.csv")
    c_h = pd.read_csv(DATA / "cost_impact_by_horizon.csv")
    c_m = pd.read_csv(DATA / "cost_impact_by_horizon_month.csv")
    sdg = json.loads((DATA / "sdg_impact_summary.json").read_text())
    cal = pd.read_csv(DATA / "calibration_by_horizon.csv")
    cal = cal[cal.method == "split"]          # chosen calibration method
    return pred, shap_df, m_h, m_m, m_s, c_h, c_m, sdg, cal


pred, shap_df, m_h, m_m, m_s, c_h, c_m, sdg, cal = load()

lang = st.sidebar.radio("Dil / Language", ["Türkçe", "English"], horizontal=True)
L = T["tr" if lang == "Türkçe" else "en"]


def fmt(x, nd=1):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") if L is T["tr"] else s


def kpi(col, label, value, sub=None):
    col.metric(label, value)
    if sub:
        col.caption(sub)


def style(fig, h=420):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.18), font=dict(color=INK))
    fig.update_xaxes(showgrid=False, linecolor="#bbbbbb")
    fig.update_yaxes(gridcolor="#e6e6e6", zeroline=False)
    return fig


# --------------------------------------------------------------------------- header
st.title(L["title"])
st.caption(L["subtitle"])
d1 = m_h[m_h.horizon == 1].iloc[0]
cd1 = c_h[(c_h.horizon == 1) & (c_h.model == "lgbm")].iloc[0]
k = st.columns(4)
kpi(k[0], L["k_err"], f"{fmt(d1['LightGBM nMAE %'])}%", f"CLIPER: {fmt(d1['CLIPER nMAE %'])}%")
kpi(k[1], L["k_skill"], fmt(d1["LightGBM skill"], 2), L["k_skill_d"])
kpi(k[2], L["k_save"], f"{fmt(cd1['savings_vs_cliper_m_tl'])} M TL", L["k_save_d"].replace("{v:.1f}", fmt(cd1["savings_vs_cliper_pct"])))
k[3].metric(L["k_months"], f"{int((m_m[m_m.horizon == 1]['LightGBM skill'] > 0).sum())} / 12")

tab1, tab2, tab3, tab4, tab5 = st.tabs(L["tabs"])

# --------------------------------------------------------------------------- tab 1: forecast
with tab1:
    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
    dmin, dmax = pred["t"].min().date(), pred["t"].max().date()
    start = c1.date_input(L["day"], value=pd.Timestamp("2026-01-12").date(), min_value=dmin, max_value=dmax)
    ndays = c2.slider(L["days"], 1, 14, 7)
    h = c3.radio(L["horizon"], [1, 2, 3], format_func=lambda x: f"D+{x}", horizontal=True)
    unit = c4.radio(L["unit"], [L["unit_cf"], L["unit_mw"]], horizontal=True)

    lo = pd.Timestamp(start, tz=TR_TZ)
    w = pred[(pred.horizon == h) & (pred.t >= lo) & (pred.t < lo + pd.Timedelta(days=ndays))].sort_values("t")
    mult = w["capacity_mw"] if unit == L["unit_mw"] else 1.0
    y = lambda col: w[col] * mult

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.t, y=y("cf_q90"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=w.t, y=y("cf_q10"), fill="tonexty", fillcolor="rgba(37,125,224,0.18)",
                             line=dict(width=0), name=L["band"], hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=w.t, y=y("cf_pred_lgbm"), line=dict(color=BLUE, width=2.5), name="LightGBM"))
    fig.add_trace(go.Scatter(x=w.t, y=y("cf_pred_cliper"), line=dict(color=ORANGE, width=1.8, dash="dash"), name="CLIPER"))
    fig.add_trace(go.Scatter(x=w.t, y=y("cf_true"), mode="markers", marker=dict(color=INK, size=5), name=L["actual"]))
    fig.update_layout(title=f"{L['f_title']} · D+{h}", hovermode="x unified")
    fig.update_xaxes(title=L["hour_axis"])
    fig.update_yaxes(title=unit)
    st.plotly_chart(style(fig, 460), width="stretch")

    day_rows = w[~w.is_night]
    if len(day_rows):
        def cost(col):
            return float((np.abs(day_rows.cf_true - day_rows[col]) * day_rows.capacity_mw * day_rows.unit_imbalance_tl_mwh).sum() / 1e6)
        e_l = 100 * np.mean(np.abs(day_rows.cf_true - day_rows.cf_pred_lgbm))
        e_c = 100 * np.mean(np.abs(day_rows.cf_true - day_rows.cf_pred_cliper))
        m1, m2 = st.columns(2)
        kpi(m1, L["sel_err"] + " (LightGBM)", f"{fmt(e_l)}%", f"CLIPER: {fmt(e_c)}%")
        kpi(m2, L["sel_cost"] + " (LightGBM)", f"{fmt(cost('cf_pred_lgbm'), 2)} M TL",
            f"CLIPER: {fmt(cost('cf_pred_cliper'), 2)} M TL")
    st.caption(L["band_note"])

# --------------------------------------------------------------------------- tab 2: accuracy
with tab2:
    st.subheader(L["by_h"])
    models = ["Persistence", "Climatology", "CLIPER", "LightGBM"]
    fig = go.Figure()
    for mname, col in zip(models, [GRAY, "#f2a600", ORANGE, BLUE]):
        fig.add_trace(go.Bar(x=[f"D+{x}" for x in m_h.horizon], y=m_h[f"{mname} nMAE %"], name=mname, marker_color=col,
                             text=[fmt(v) for v in m_h[f"{mname} nMAE %"]], textposition="outside", cliponaxis=False))
    fig.update_yaxes(title=L["nmae_axis"])
    st.plotly_chart(style(fig, 380), width="stretch")

    tbl = pd.DataFrame({L["horizon"]: [f"D+{x}" for x in m_h.horizon],
                        "CLIPER nMAE %": m_h["CLIPER nMAE %"].round(1), "LightGBM nMAE %": m_h["LightGBM nMAE %"].round(1),
                        L["skill"]: m_h["LightGBM skill"].round(2), L["cov"]: cal.set_index("horizon").loc[m_h.horizon, "coverage"].round(1).values,
                        L["width"]: cal.set_index("horizon").loc[m_h.horizon, "width"].round(1).values})
    st.dataframe(tbl, hide_index=True, width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader(L["by_m"])
        fig = go.Figure()
        for hh, col in zip([1, 2, 3], [BLUE, ORANGE, AQUA]):
            g = m_m[m_m.horizon == hh]
            fig.add_trace(go.Scatter(x=g.ym, y=g["LightGBM skill"], mode="lines+markers", name=f"D+{hh}", line=dict(color=col, width=2)))
        fig.add_hline(y=0, line_color=GRAY)
        fig.update_yaxes(title=L["skill_axis"]); fig.update_xaxes(title=L["month_axis"])
        st.plotly_chart(style(fig, 360), width="stretch")
    with b:
        st.subheader(L["by_s"])
        order = ["Winter", "Spring", "Summer", "Autumn"]
        fig = go.Figure()
        for hh, col in zip([1, 2, 3], [BLUE, ORANGE, AQUA]):
            g = m_s[m_s.horizon == hh].set_index("season").loc[order]
            fig.add_trace(go.Bar(x=[L["seasons"][s] for s in order], y=g["LightGBM nMAE %"], name=f"LightGBM D+{hh}", marker_color=col))
        g1 = m_s[m_s.horizon == 1].set_index("season").loc[order]
        fig.add_trace(go.Scatter(x=[L["seasons"][s] for s in order], y=g1["CLIPER nMAE %"], mode="markers",
                                 marker=dict(color=INK, size=10, symbol="diamond"), name="CLIPER D+1"))
        fig.update_yaxes(title=L["nmae_axis"])
        st.plotly_chart(style(fig, 360), width="stretch")

# --------------------------------------------------------------------------- tab 3: SHAP
with tab3:
    st.write(L["why_intro"])
    gcols = [c for c in shap_df.columns if c.startswith("shap_") and c != "shap_base"]
    c1, c2, c3 = st.columns(3)
    period = c1.selectbox(L["why_period"], ["2026-10", "2026-01"],
                          format_func=lambda p: {"2026-10": "Ekim 2026" if L is T["tr"] else "October 2026",
                                                 "2026-01": "Ocak 2026" if L is T["tr"] else "January 2026"}[p])
    sp = shap_df[(shap_df.period == period) & (shap_df.horizon == 1)]
    days = sorted(sp.t.dt.date.unique())
    day = c2.selectbox(L["why_day"], days, index=min(9, len(days) - 1))
    hours = sorted(sp[sp.t.dt.date == day].t.dt.hour.unique())
    hour = c3.selectbox(L["why_hour"], hours, index=hours.index(12) if 12 in hours else len(hours) // 2,
                        format_func=lambda x: f"{x:02d}:00")
    row = sp[(sp.t.dt.date == day) & (sp.t.dt.hour == hour)].iloc[0]

    contrib = pd.Series({c.replace("shap_", ""): row[c] for c in gcols}).sort_values(key=np.abs, ascending=False)
    base, pred_v, act = row["shap_base"], row["shap_base"] + contrib.sum(), row["cf_true"]

    shown = contrib.iloc[::-1]
    fig = go.Figure(go.Bar(y=[L["groups"][g] for g in shown.index], x=shown.values, orientation="h",
                           marker_color=[BLUE if v >= 0 else ORANGE for v in shown.values],
                           text=[fmt(v, 3) if v < 0 else "+" + fmt(v, 3) for v in shown.values], textposition="outside", cliponaxis=False))
    fig.add_vline(x=0, line_color=GRAY)
    span = max(abs(shown.min()), abs(shown.max()))
    fig.update_xaxes(range=[min(shown.min(), 0) - 0.35 * span, max(shown.max(), 0) + 0.35 * span])
    fig.update_layout(title=L["why_title"], showlegend=False)
    fig.update_xaxes(title=L["why_contrib"])
    a, b = st.columns([2, 1])
    a.plotly_chart(style(fig, 440), width="stretch")
    with b:
        st.metric(L["why_base"], fmt(base, 2))
        st.metric(L["why_pred"], fmt(pred_v, 2))
        st.metric(L["why_act"], fmt(act, 2))
    top_g, top_v = contrib.index[0], contrib.iloc[0]
    st.markdown(L["why_sum"].format(t=f"{row.t:%d.%m.%Y %H:%M}", b=base, g=L["groups"][top_g],
                                    d=L["why_up"] if top_v >= 0 else L["why_down"], v=top_v, p=pred_v, a=act))

    st.subheader(L["why_global"])
    allp = shap_df[(shap_df.period == period) & (shap_df.horizon == 1)][gcols].abs().mean()
    share = (100 * allp / allp.sum()).sort_values()
    fig = go.Figure(go.Bar(y=[L["groups"][g.replace("shap_", "")] for g in share.index], x=share.values, orientation="h",
                           marker_color=BLUE, text=[fmt(v) for v in share.values], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title=L["why_share"], range=[0, share.max() * 1.15])
    st.plotly_chart(style(fig, 380), width="stretch")
    st.caption(L["why_limit"])

# --------------------------------------------------------------------------- tab 4: cost
with tab4:
    st.subheader(L["c_title"])
    cc = c_h[c_h.model.isin(["cliper", "lgbm"])]
    fig = go.Figure()
    for mname, col, lab in [("cliper", ORANGE, "CLIPER"), ("lgbm", BLUE, "LightGBM")]:
        g = cc[cc.model == mname]
        fig.add_trace(go.Bar(x=g.horizon_label, y=g.cost_m_tl, name=lab, marker_color=col,
                             text=[fmt(v) for v in g.cost_m_tl], textposition="outside"))
    fig.update_yaxes(title=L["c_axis"])
    a, b = st.columns(2)
    a.plotly_chart(style(fig, 380), width="stretch")

    g = c_m[c_m.horizon == 1]
    fig = go.Figure(go.Bar(x=g.ym_tr, y=g.savings_m_tl, marker_color=AQUA, text=[fmt(v) for v in g.savings_m_tl], textposition="outside"))
    fig.update_layout(title=L["c_month"]); fig.update_yaxes(title=L["c_save"])
    b.plotly_chart(style(fig, 380), width="stretch")

    s1 = sdg["by_horizon"]["D+1"]
    k = st.columns(3)
    k[0].metric(L["plant"], f"{fmt(s1['savings_100mw_plant_m_tl'])} M TL")
    kpi(k[1], L["energy"], f"{fmt(s1['avoided_imbalance_gwh'])} GWh", L["homes"].format(v=s1["equivalent_households_year"]).replace(",", "." if L is T["tr"] else ","))
    kpi(k[2], L["co2"], f"{fmt(s1['sdg13_co2_avoided_ton_low'] / 1000, 0)}–{fmt(s1['sdg13_co2_avoided_ton_high'] / 1000, 0)} kt CO₂", L["co2_d"])
    st.caption(L["c_note"])

# --------------------------------------------------------------------------- tab 5: about
with tab5:
    st.markdown(L["about"])
