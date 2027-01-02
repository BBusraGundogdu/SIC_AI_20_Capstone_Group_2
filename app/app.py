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

CSS = """<style>
.block-container {padding-top: 3.2rem; max-width: 1350px;}
.hc-kicker {display:inline-block; font-size:0.85rem; font-weight:600; letter-spacing:.02em; color:#1a5fb4;
            background:#e8f1fc; padding:.25rem .7rem; border-radius:999px; margin-bottom:.2rem;}
div[data-testid="stMetric"] {background:#f7f9fc; border:1px solid #e3e8ef; border-radius:12px; padding:.8rem 1rem .6rem;}
div[data-testid="stMetricValue"] {color:#14324f;}
.hc-card {background:#f7f9fc; border:1px solid #e3e8ef; border-radius:12px; padding:.75rem 1rem .7rem; margin-bottom:.6rem; min-height:122px;}
.hc-label {font-size:.9rem; color:#3d4a5c;}
.hc-value {font-size:2rem; font-weight:600; color:#14324f; line-height:1.25; margin:.15rem 0;}
.hc-sub {font-size:.82rem; color:#6b7685;}
button[data-baseweb="tab"] p {font-size:1rem;}
h1 {letter-spacing:-.01em;}
</style>"""

# --------------------------------------------------------------------------- texts
T = {
    "tr": dict(
        lang="Dil", title="HelioCast TR — Güneş üretimi tahmini",
        subtitle="YEKDEM kapsamındaki lisanslı güneş santrallerinin saatlik üretimi, 1–3 gün öncesinden, belirsizlik aralığıyla. "
                 "Test yılı: Kasım 2025 – Ekim 2026 (model bu yılı eğitimde hiç görmedi).",
        k_err="D+1 ortalama hata", k_err_d="CLIPER: {v:.1f}%", k_skill="Beceri skoru (D+1)", k_skill_d="0 = CLIPER kadar iyi",
        k_save="Yıllık maliyet tasarrufu (D+1)", k_save_d="−{v:.1f}% (yaklaşık)", k_months="CLIPER'dan iyi olduğu ay",
        tabs=["📈 Tahmin", "🎯 Başarı", "⚠️ Nerede zorlanıyor?", "🔍 Neden bu tahmin?", "💰 Maliyet ve etki", "🗺️ Proje ve veri"],
        kicker="SIC AI Capstone · Grup 2 · HelioCast TR",
        fl_snow="Kar sonrası (>2 cm, son 72 saat)", fl_zero="Sıfır fiyat", fl_miss="Eksik hava verisi",
        fl_note="Bu günlerde: {z} sıfır fiyatlı saat, {s} kar sonrası saat, {m} eksik hava verisi saati. Bu saatler grafikte renkli arka planla işaretli.",
        fl_none="Bu günlerde özel bir zor saat yok (sıfır fiyat, kar ya da eksik veri).",
        dl="⬇️ Seçilen günlerin tahminlerini indir (CSV)", dl_help="Excel ile açılabilir: saat, gerçek üretim, tahmin, %80 aralık (MW ve kapasite faktörü).",
        hard_intro="Model her durumda aynı başarıda değil. Bu sekme, hatanın nerede büyüdüğünü ve nedenini gösteriyor (Hilal, `09_error_analysis`).",
        hk_cloud="En zor hava: parçalı bulutlu", hk_cloud_v="%{v}", hk_cloud_d="D+1 hata; CLIPER %{c}",
        hk_miss="Eksik hava verisi", hk_miss_v="21 saat", hk_miss_d="10–11 Nisan 2026; yedek kuralla beceri 0,34 → 0,37",
        hk_zero="Sıfır fiyatlı tatil öğleleri", hk_zero_v="+{v} puan", hk_zero_d="fazla tahmin (olası üretim kısıtı)",
        hk_snow="Kardan sonra (>2 cm)", hk_snow_v="+{v} puan", hk_snow_d="fazla tahmin (panel karla kaplı)",
        h_wt="Hava tipine göre hata", h_wt_note="Tahmin edilen açık gök indeksine göre; güneş 15°'nin üstünde.",
        wt={"Cloudy (<0.6)": "Bulutlu", "Partly cloudy (0.6–0.85)": "Parçalı bulutlu", "Mostly clear (0.85–0.95)": "Çoğunlukla açık", "Clear (≥0.95)": "Açık"},
        h_zero="Sıfır fiyatlı Pazar ve tatillerde öğlen farkı (D+1)", z_a="Sıfır fiyat, Pazar/tatil", z_b="Fiyat sıfırdan büyük, tüm günler",
        z_fc="Tahmin", z_act="Gerçek", z_hour="Saat (Türkiye)", z_cf="Ortalama kapasite faktörü",
        z_note="Mart–Haziran 2026, açık hava tahmin edilen saatler. Sıfır fiyatlı tatil öğlelerinde gerçek üretim tahminin altına düşüyor; bu, üretim kısıtına (curtailment) uyuyor. Bu saatler hata enerjisinin %{e}'ini, maliyetin ise yalnızca %{c}'sini taşıyor.",
        h_snow="Kardan sonra fazla tahmin", s_axis="Son 72 saatte tahmin edilen kar", s_bias="Tahmin − gerçek (kapasitenin %'si)",
        s_buckets={"none": "yok", "0–0.5 cm": "0–0,5 cm", "0.5–2 cm": "0,5–2 cm", "> 2 cm": "> 2 cm"}, s_days="gün",
        s_note="Açık hava beklenen kış saatleri, %95 güven aralığıyla. >2 cm kardan sonra panel karla kaplı kalıyor; kar derinliği tahmin arşivinde yok. Az sayıda güne dayanıyor.",
        h_miss="Eksik hava verisi: yedek kuralın etkisi (D+1)", m_without="Şu anki model", m_with="Basit yedek kuralla",
        m_note="Arşivde 10–11 Nisan 2026'nın 21 gündüz saati için D+1 ve D+3 hava tahmini yok. Basit bir yedek kural (bir gün önceki D+2 tahmini) yıllık hatayı düşürürdü; ana sonuçlarda bu kural yok.",
        h_worst="En kötü 10 gün (D+1)", w_day="Gün", w_err="Hata (%)", w_bias="Sapma (puan)", w_cond="Olası neden",
        cond={"missing weather data": "eksik hava verisi", "zero-price hours, over-forecast": "sıfır fiyat, fazla tahmin",
              "recent snow, over-forecast": "yakın zamanda kar, fazla tahmin", "cloud forecast / other": "bulut tahmini / diğer", "dusty day": "tozlu gün"},
        hard_limit="Sıfır fiyat ve kar örüntüleri test yılında bulundu; yeni veriyle doğrulanmalı.",
        map_title="12 hava lokasyonu ve ağırlıkları", map_w="Ağırlık", map_note="Balon büyüklüğü = lokasyonun ulusal özetteki ağırlığı (kurulu güce göre). Her lokasyon için DWD ICON tahmini kullanılıyor.",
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
        why_sum="**{t}** için model ortalama **{b}** ile başladı. En büyük etki **{g}** grubundan geldi ({d} {v}). "
                "Sonuç tahmin **{p}**, gerçek değer **{a}**.",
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
        tabs=["📈 Forecast", "🎯 Accuracy", "⚠️ Where is it hard?", "🔍 Why this forecast?", "💰 Cost and impact", "🗺️ Project and data"],
        kicker="SIC AI Capstone · Group 2 · HelioCast TR",
        fl_snow="After snow (>2 cm, last 72 h)", fl_zero="Zero price", fl_miss="Missing weather data",
        fl_note="In these days: {z} zero-price hours, {s} after-snow hours, {m} hours with missing weather data. They are shaded in the chart.",
        fl_none="No special hard hours in these days (zero price, snow or missing data).",
        dl="⬇️ Download the forecasts for these days (CSV)", dl_help="Opens in Excel: hour, actual output, forecast, 80% interval (MW and capacity factor).",
        hard_intro="The model is not equally good in every situation. This tab shows where the error grows and why (Hilal, `09_error_analysis`).",
        hk_cloud="Hardest weather: partly cloudy", hk_cloud_v="{v}%", hk_cloud_d="D+1 error; CLIPER {c}%",
        hk_miss="Missing weather data", hk_miss_v="21 hours", hk_miss_d="10–11 April 2026; a fallback lifts skill 0.34 → 0.37",
        hk_zero="Zero-price holiday middays", hk_zero_v="+{v} points", hk_zero_d="over-forecast (likely curtailment)",
        hk_snow="After snow (>2 cm)", hk_snow_v="+{v} points", hk_snow_d="over-forecast (snow-covered panels)",
        h_wt="Error by weather type", h_wt_note="By forecast clear-sky index; sun above 15°.",
        wt={"Cloudy (<0.6)": "Cloudy", "Partly cloudy (0.6–0.85)": "Partly cloudy", "Mostly clear (0.85–0.95)": "Mostly clear", "Clear (≥0.95)": "Clear"},
        h_zero="Midday gap on zero-price Sundays and holidays (D+1)", z_a="Zero price, Sunday/holiday", z_b="Price above zero, all days",
        z_fc="Forecast", z_act="Actual", z_hour="Hour (Türkiye)", z_cf="Mean capacity factor",
        z_note="March–June 2026, forecast-clear hours. On zero-price holidays actual output drops below the forecast at midday, which fits curtailment. These hours carry {e}% of the error energy but only {c}% of the cost.",
        h_snow="Over-forecast after snow", s_axis="Forecast snowfall in the last 72 h", s_bias="Forecast − actual (% of capacity)",
        s_buckets={"none": "none", "0–0.5 cm": "0–0.5 cm", "0.5–2 cm": "0.5–2 cm", "> 2 cm": "> 2 cm"}, s_days="days",
        s_note="Forecast-clear winter hours, with 95% intervals. After >2 cm of snow the panels stay covered; snow depth is not in the forecast archive. Based on few days.",
        h_miss="Missing weather data: effect of a fallback (D+1)", m_without="Current model", m_with="With a simple fallback",
        m_note="The archive has no D+1 and D+3 weather forecast for 21 daylight hours on 10–11 April 2026. A simple fallback (the D+2 forecast issued a day earlier) would lower the yearly error; the headline results do not use it.",
        h_worst="10 worst days (D+1)", w_day="Day", w_err="Error (%)", w_bias="Bias (points)", w_cond="Likely cause",
        cond={"missing weather data": "missing weather data", "zero-price hours, over-forecast": "zero price, over-forecast",
              "recent snow, over-forecast": "recent snow, over-forecast", "cloud forecast / other": "cloud forecast / other", "dusty day": "dusty day"},
        hard_limit="The zero-price and snow patterns were found on the test year and should be confirmed on new data.",
        map_title="12 weather locations and their weights", map_w="Weight", map_note="Bubble size = the location's weight in the national summary (by installed capacity). Each location uses the DWD ICON forecast.",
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
        why_sum="For **{t}** the model started from the average **{b}**. The biggest effect came from **{g}** ({d} {v}). "
                "Final forecast **{p}**, actual value **{a}**.",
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
    flags = pd.read_parquet(DATA / "demo_flags.parquet")
    flags["time_utc"] = pd.to_datetime(flags["time_utc"], utc=True)
    pred = pred.merge(flags, on=["time_utc", "horizon"], how="left", validate="one_to_one")
    err = {k: pd.read_csv(DATA / f"{k}.csv") for k in ["error_by_weather_type", "error_after_snow", "error_missing_weather",
                                                       "error_zero_price_matched", "error_zero_price_shares", "error_worst_days_d1"]}
    err["profile"] = pd.read_csv(DATA / "demo_zero_price_profile.csv")
    pts = pd.read_csv(DATA / "weather_points.csv")
    outline = json.loads((DATA / "turkey_outline.json").read_text())
    return pred, shap_df, m_h, m_m, m_s, c_h, c_m, sdg, cal, err, pts, outline


pred, shap_df, m_h, m_m, m_s, c_h, c_m, sdg, cal, err, pts, outline = load()

lang = st.sidebar.radio("Dil / Language", ["Türkçe", "English"], horizontal=True)
L = T["tr" if lang == "Türkçe" else "en"]


def fmt(x, nd=1):
    x = float(x)
    x = x + (1e-9 if x >= 0 else -1e-9)      # round half up, so 81.55 -> 81.6 as in the reports
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") if L is T["tr"] else s


def kpi(col, label, value, sub=None):
    """KPI card: label, big value and a small line under it, all inside one box."""
    sub_html = f'<div class="hc-sub">{sub}</div>' if sub else ""
    col.markdown(f'<div class="hc-card"><div class="hc-label">{label}</div>'
                 f'<div class="hc-value">{value}</div>{sub_html}</div>', unsafe_allow_html=True)


def style(fig, h=420):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.26), font=dict(color=INK))
    fig.update_xaxes(showgrid=False, linecolor="#bbbbbb")
    fig.update_yaxes(gridcolor="#e6e6e6", zeroline=False)
    return fig


# --------------------------------------------------------------------------- header
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(f'<div class="hc-kicker">☀️ {L["kicker"]}</div>', unsafe_allow_html=True)
st.title(L["title"])
st.caption(L["subtitle"])
d1 = m_h[m_h.horizon == 1].iloc[0]
cd1 = c_h[(c_h.horizon == 1) & (c_h.model == "lgbm")].iloc[0]
k = st.columns(4)
kpi(k[0], L["k_err"], f"{fmt(d1['LightGBM nMAE %'])}%", f"CLIPER: {fmt(d1['CLIPER nMAE %'])}%")
kpi(k[1], L["k_skill"], fmt(d1["LightGBM skill"], 2), L["k_skill_d"])
kpi(k[2], L["k_save"], f"{fmt(cd1['savings_vs_cliper_m_tl'])} M TL", L["k_save_d"].replace("{v:.1f}", fmt(cd1["savings_vs_cliper_pct"])))
kpi(k[3], L["k_months"], f"{int((m_m[m_m.horizon == 1]['LightGBM skill'] > 0).sum())} / 12", "D+1")

tab1, tab2, tab_hard, tab3, tab4, tab5 = st.tabs(L["tabs"])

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
    FLAGS = [("zero_price", L["fl_zero"], "rgba(242,166,0,0.18)"), ("snow_flag", L["fl_snow"], "rgba(0,184,148,0.18)"),
             ("no_weather", L["fl_miss"], "rgba(214,48,49,0.20)")]
    for col, lab, colr in FLAGS:
        on = w[col].fillna(False).to_numpy(bool)
        if not on.any():
            continue
        tt = w.t.to_numpy()
        starts = np.where(on & ~np.r_[False, on[:-1]])[0]
        ends = np.where(on & ~np.r_[on[1:], False])[0]
        for a0, a1 in zip(starts, ends):
            fig.add_vrect(x0=tt[a0] - pd.Timedelta(minutes=30), x1=tt[a1] + pd.Timedelta(minutes=30),
                          fillcolor=colr, line_width=0, layer="below")
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=lab,
                                 marker=dict(symbol="square", size=12, color=colr.replace("0.18", "0.6").replace("0.20", "0.6"))))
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
    nz, ns, nm = (int(w[c].fillna(False).sum()) for c in ["zero_price", "snow_flag", "no_weather"])
    st.caption(L["fl_note"].format(z=nz, s=ns, m=nm) if nz + ns + nm else L["fl_none"])

    tr = L is T["tr"]
    out = pd.DataFrame({
        "time_tr": w.t.dt.strftime("%Y-%m-%d %H:%M"), "horizon": f"D+{h}",
        "capacity_mw": w.capacity_mw.round(1),
        "actual_cf": w.cf_true.round(4), "forecast_cf": w.cf_pred_lgbm.round(4),
        "q10_cf": w.cf_q10.round(4), "q90_cf": w.cf_q90.round(4), "cliper_cf": w.cf_pred_cliper.round(4),
        "actual_mw": (w.cf_true * w.capacity_mw).round(1), "forecast_mw": (w.cf_pred_lgbm * w.capacity_mw).round(1),
        "q10_mw": (w.cf_q10 * w.capacity_mw).round(1), "q90_mw": (w.cf_q90 * w.capacity_mw).round(1),
        "zero_price": w.zero_price.fillna(False), "after_snow": w.snow_flag.fillna(False), "missing_weather": w.no_weather.fillna(False)})
    csv = out.to_csv(index=False, sep=";" if tr else ",", decimal="," if tr else ".").encode("utf-8-sig")
    st.download_button(L["dl"], csv, file_name=f"heliocast_D{h}_{start:%Y%m%d}_{ndays}d.csv", mime="text/csv", help=L["dl_help"])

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
                        "CLIPER nMAE %": [fmt(v) for v in m_h["CLIPER nMAE %"]], "LightGBM nMAE %": [fmt(v) for v in m_h["LightGBM nMAE %"]],
                        L["skill"]: [fmt(v, 2) for v in m_h["LightGBM skill"]],
                        L["cov"]: [fmt(v) for v in cal.set_index("horizon").loc[m_h.horizon, "coverage"]],
                        L["width"]: [fmt(v) for v in cal.set_index("horizon").loc[m_h.horizon, "width"]]})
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


# --------------------------------------------------------------------------- tab: where is it hard?
with tab_hard:
    st.write(L["hard_intro"])
    wt_t, sn_t, zm_t = err["error_by_weather_type"], err["error_after_snow"], err["error_zero_price_matched"]
    pc = wt_t[(wt_t.horizon == 1) & wt_t.weather_type.str.startswith("Partly")].iloc[0]
    zz = zm_t[(zm_t.horizon == 1) & (zm_t.group == "Zero price, Sunday/holiday")].iloc[0]
    sb = sn_t[(sn_t.horizon == 1) & (sn_t.snow_last72h == "> 2 cm")].iloc[0]
    k = st.columns(4)
    kpi(k[0], L["hk_cloud"], L["hk_cloud_v"].replace("{v}", fmt(pc.nMAE)), L["hk_cloud_d"].replace("{c}", fmt(pc.CLIPER_nMAE)))
    kpi(k[1], L["hk_miss"], L["hk_miss_v"], L["hk_miss_d"])
    kpi(k[2], L["hk_zero"], L["hk_zero_v"].replace("{v}", fmt(zz.difference)), L["hk_zero_d"])
    kpi(k[3], L["hk_snow"], L["hk_snow_v"].replace("{v}", fmt(sb.bias)), L["hk_snow_d"])

    hh = st.radio(L["horizon"], [1, 2, 3], format_func=lambda x: f"D+{x}", horizontal=True, key="hard_h")
    a, b = st.columns(2)
    with a:
        st.subheader(L["h_wt"])
        g = wt_t[wt_t.horizon == hh]
        xl = [L["wt"][v] for v in g.weather_type]
        fig = go.Figure([go.Bar(x=xl, y=g.CLIPER_nMAE, name="CLIPER", marker_color=GRAY, text=[fmt(v) for v in g.CLIPER_nMAE], textposition="outside", cliponaxis=False),
                         go.Bar(x=xl, y=g.nMAE, name="LightGBM", marker_color=BLUE, text=[fmt(v) for v in g.nMAE], textposition="outside", cliponaxis=False)])
        fig.update_yaxes(title=L["nmae_axis"])
        st.plotly_chart(style(fig, 360), width="stretch")
        st.caption(L["h_wt_note"])
    with b:
        st.subheader(L["h_snow"])
        g = sn_t[sn_t.horizon == hh]
        xl = [f"{L['s_buckets'][v]}<br>({int(d)} {L['s_days']})" for v, d in zip(g.snow_last72h, g.days)]
        fig = go.Figure(go.Scatter(x=xl, y=g.bias, mode="markers", marker=dict(color=BLUE, size=13),
                                   error_y=dict(type="data", symmetric=False, array=g.bias_ci_high - g.bias,
                                                arrayminus=g.bias - g.bias_ci_low, color=BLUE, thickness=2, width=0),
                                   showlegend=False))
        fig.add_hline(y=0, line_color=GRAY)
        fig.update_yaxes(title=L["s_bias"]); fig.update_xaxes(title=L["s_axis"])
        st.plotly_chart(style(fig, 360), width="stretch")
        st.caption(L["s_note"])

    st.subheader(L["h_zero"])
    prof = err["profile"]
    c1, c2 = st.columns(2)
    for col, grp, ttl in [(c1, "zero_off", L["z_a"]), (c2, "price_pos", L["z_b"])]:
        g = prof[prof.group == grp]
        fig = go.Figure([go.Scatter(x=g.hour_tr, y=g.cf_true, name=L["z_act"], line=dict(color=ORANGE, width=3), mode="lines+markers"),
                         go.Scatter(x=g.hour_tr, y=g.cf_pred_lgbm, name=L["z_fc"], line=dict(color=BLUE, width=3), mode="lines+markers",
                                    fill="tonexty", fillcolor="rgba(150,150,150,0.15)")])
        fig.update_layout(title=ttl)
        fig.update_yaxes(title=L["z_cf"], range=[0, 1]); fig.update_xaxes(title=L["z_hour"], dtick=1)
        col.plotly_chart(style(fig, 330), width="stretch")
    zs = err["error_zero_price_shares"]; z1 = zs[zs.horizon == 1].iloc[0]
    st.caption(L["z_note"].replace("{e}", fmt(z1["error_energy_%"])).replace("{c}", fmt(z1["imbalance_cost_%"])))

    a, b = st.columns([1, 1.3])
    with a:
        st.subheader(L["h_miss"])
        mw = err["error_missing_weather"]; m1 = mw[mw.horizon == 1].iloc[0]
        fig = go.Figure(go.Bar(x=[L["m_without"], L["m_with"]], y=[m1.nMAE_without_fallback, m1.nMAE_with_fallback],
                               marker_color=[BLUE, AQUA], text=[f"{fmt(m1.nMAE_without_fallback, 2)}%", f"{fmt(m1.nMAE_with_fallback, 2)}%"],
                               textposition="outside", cliponaxis=False))
        fig.update_yaxes(title=L["nmae_axis"], range=[0, 7.5])
        st.plotly_chart(style(fig, 320), width="stretch")
        st.caption(L["m_note"])
    with b:
        st.subheader(L["h_worst"])
        wd = err["error_worst_days_d1"].head(10)
        st.dataframe(pd.DataFrame({L["w_day"]: wd.day, L["w_err"]: [fmt(v) for v in wd.nMAE], L["w_bias"]: [fmt(v) for v in wd.bias],
                                   L["w_cond"]: [L["cond"].get(c, c) for c in wd.condition]}),
                     hide_index=True, width="stretch")
    st.caption(L["hard_limit"])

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
    st.markdown(L["why_sum"].format(t=f"{row.t:%d.%m.%Y %H:%M}", b=fmt(base, 2), g=L["groups"][top_g],
                                    d=L["why_up"] if top_v >= 0 else L["why_down"],
                                    v=("+" if top_v >= 0 else "") + fmt(top_v, 2), p=fmt(pred_v, 2), a=fmt(act, 2)))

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
    kpi(k[0], L["plant"], f"{fmt(s1['savings_100mw_plant_m_tl'])} M TL", "D+1")
    kpi(k[1], L["energy"], f"{fmt(s1['avoided_imbalance_gwh'])} GWh", L["homes"].format(v=s1["equivalent_households_year"]).replace(",", "." if L is T["tr"] else ","))
    kpi(k[2], L["co2"], f"{fmt(s1['sdg13_co2_avoided_ton_low'] / 1000, 0)}–{fmt(s1['sdg13_co2_avoided_ton_high'] / 1000, 0)} kt CO₂", L["co2_d"])
    st.caption(L["c_note"])

# --------------------------------------------------------------------------- tab 5: about
LABEL_POS = {"kny": "top left", "krm": "bottom left", "aks": "top center", "nig": "bottom right", "kys": "top right",
             "ank": "top center", "afn": "bottom center", "ant": "bottom center", "gaz": "bottom center",
             "urf": "bottom right", "mlt": "top center", "agr": "top center"}
with tab5:
    a, b = st.columns([1.35, 1])
    with a:
        st.subheader(L["map_title"])
        fig = go.Figure()
        for poly in outline:
            xs, ys = zip(*poly)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor="#f3f5f8",
                                     line=dict(color="#aab4c0", width=1.2), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=pts.lon, y=pts.lat, mode="markers+text", text=[n.split(" (")[0] for n in pts.name],
            textposition=[LABEL_POS.get(i, "top center") for i in pts.loc_id], textfont=dict(size=12, color=INK),
            marker=dict(size=12 + 110 * pts.weight, color=BLUE, opacity=0.75, line=dict(color="white", width=1.5)),
            customdata=np.c_[pts.name, pts.weight * 100, pts.notes],
            hovertemplate="<b>%{customdata[0]}</b><br>" + L["map_w"] + ": %{customdata[1]:.0f}%<br>%{customdata[2]}<extra></extra>",
            showlegend=False))
        fig.update_xaxes(visible=False, range=[25.5, 45.2])
        fig.update_yaxes(visible=False, range=[35.6, 42.4], scaleanchor="x", scaleratio=1.25)
        st.plotly_chart(style(fig, 380), width="stretch")
        st.caption(L["map_note"])
    with b:
        st.markdown(L["about"])
