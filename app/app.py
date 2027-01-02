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

import plant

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
        tabs=["📈 Tahmin", "🎯 Başarı", "⚠️ Nerede zorlanıyor?", "🔍 Neden bu tahmin?", "💰 Maliyet ve etki", "💹 Teklif stratejisi", "📡 Canlı tahmin", "🗺️ Proje ve veri", "🏭 Kendi santralini dene"],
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
        pl_intro="**Prototip:** kendi santralinin (ya da portföyünün) saatlik üretim verisini yükle. Uygulama o konumun arşivlenmiş "
                 "DWD ICON hava tahminlerini indirir, projedeki yöntemle **santrale özel bir model** eğitir, son %20'lik dönemde "
                 "başarısını ölçer ve **önümüzdeki 3 günü** tahmin eder.",
        pl_note="Bu bir prototiptir: yüklenen veri kaydedilmez, yalnızca bu oturumda kullanılır. Hava verisi Open-Meteo'nun ücretsiz API'sinden "
                "gelir; bu API yalnızca ticari olmayan kullanım içindir, ticari bir üründe ücretli plan gerekir.",
        pl_mode="Veri", pl_ex="Örnek veri: Türkiye YEKDEM güneş toplamı (12 lokasyon)", pl_csv="Kendi CSV dosyam",
        pl_ex_note="Örnek: projenin hedef serisi (EPİAŞ, Ocak 2024 – Ekim 2026) ve 12 hava lokasyonu. Geçmiş hava verisi hazır olduğu için eğitim birkaç saniye sürer.",
        pl_upload="Saatlik üretim dosyası (CSV)", pl_up_help="Sütunlar: time (Türkiye saati), power_mw, isteğe bağlı capacity_mw. En az 120 gün, 22 Ocak 2024 sonrası.",
        pl_tpl="⬇️ Şablon CSV", pl_cap="Kurulu güç (MWe)", pl_cap_help="CSV'de capacity_mw sütunu varsa o kullanılır.",
        pl_locs="Santral konumları (portföy için birden fazla satır ekleyebilirsin; ağırlık = kurulu güç payı)",
        pl_run="▶️ Modeli eğit ve tahmin et", pl_need="Önce bir CSV dosyası yükle.",
        pl_s_load="Üretim verisi okunuyor…", pl_s_wx="Geçmiş hava tahminleri indiriliyor (Open-Meteo)…", pl_s_train="Modeller eğitiliyor (3 vade × 3 yüzdelik)…",
        pl_s_fc="Güncel hava tahmini indiriliyor…", pl_done="Tamamlandı", pl_fail="Bir hata oldu",
        pl_fc_fail="Güncel tahmin indirilemedi ({e}); geçmiş başarı sonuçları aşağıda.",
        pl_res="Sonuçlar", pl_k_test="Test dönemi", pl_k_test_d="verinin son %20'si · {n} gündüz saati", pl_k_err="D+1 hata (LightGBM)", pl_k_err_d="persistence: %{v}",
        pl_k_skill="Beceri (persistence'a göre)", pl_k_cov="%80 aralık kapsaması (D+1)", pl_k_cov_d="hedef %80",
        pl_tbl_h="Vade", pl_tbl_n="Test saatleri", pl_tbl_e="LightGBM hata (%)", pl_tbl_p="Persistence hata (%)", pl_tbl_s="Beceri",
        pl_tbl_c="%80 kapsama (%)", pl_tbl_w="%80 genişlik (%)",
        pl_chart="Test döneminin son 14 günü (D+1)", pl_fc_title="Önümüzdeki 3 gün için tahmin", pl_fc_dl="⬇️ 3 günlük tahmini indir (CSV)",
        pl_nolag="Veri güncel değil (son değer {d}); bu yüzden canlı tahmin geçmiş üretim bilgisi olmadan, yalnızca hava tahminiyle yapıldı.",
        pl_method="Yöntem: hedef = üretim / kurulu güç; D+1/D+2/D+3 için sırasıyla 2/3/4 gün önceki ICON tahminleri (sızıntı yok); "
                  "her vade için LightGBM q10/q50/q90; %80 bant split conformal ile kalibre; persistence = bir gün önceki aynı saat.",
        pl_err_days="Yeterli veri yok: 22 Ocak 2024 sonrasında en az 120 gün gerekli.",
        pl_err_cap="Üretim birçok saatte kurulu gücün üstünde; kurulu güç yanlış girilmiş olabilir (en yüksek üretim ≈ {v} MW).",
        pl_err_csv="CSV okunamadı: {e}",
        ev_title="Standart değerlendirme (11_evaluation)", ev_h="Vade", ev_rmse="RMSE beceri (CLIPER'a göre)",
        ev_rmse_p="RMSE beceri (persistence'a göre)", ev_crps="CRPS beceri (CLIPER'a göre)", ev_dm="Diebold–Mariano p (CLIPER'a karşı)",
        ev_days="LightGBM'in daha iyi olduğu gün (%)",
        ev_rel="Yüzdeliklerin güvenilirliği (D+1)", ev_nom="Nominal yüzdelik", ev_obs="Gerçek değerin altında kaldığı pay",
        ev_ideal="ideal", ev_raw="ham", ev_cal="kalibre",
        ev_note="RMSE beceri skoru Yang ve ark. (2020) önerisi. CRPS, q10/q50/q90'dan interpolasyonla 19 yüzdelikle yaklaşık hesaplandı. "
                "Diebold–Mariano: günlük kayıp farkı, Newey–West varyansı; p < 0,001 = fark istatistiksel olarak anlamlı.",
        bid_intro="Gün öncesi piyasasına D+1 için **ne kadar teklif etmeli?** Türkiye'de dengesizlik fiyatı asimetrik (eksik üretim "
                  "max(PTF, SMF) × 1,03, fazla üretim min(PTF, SMF) × 0,97) ve %10'u aşan sapmaya ek bedel var. Bu sekme, medyan teklif ile "
                  "bu kurallara göre \"en iyi\" yüzdeliği seçen stratejileri test yılında karşılaştırıyor (12_bidding).",
        bid_k_med="Medyan teklifin maliyeti", bid_k_best="En iyi uygulanabilir strateji", bid_k_up="Fiyat bilinseydi (üst sınır)",
        bid_k_tol="%10 tolerans içinde kalan saat", bid_sub_med="D+1, test yılı, yaklaşık", bid_sub_up="tasarruf: %{v}",
        bid_strat={"Median (q50)": "Medyan (q50)", "Newsvendor": "Newsvendor", "Tolerance-aware": "Tolerans duyarlı",
                   "Tolerance-aware (ML prices)": "Tolerans duyarlı (ML fiyat)", "Upper bound (true prices)": "Üst sınır (gerçek fiyat)"},
        bid_c_strat="Strateji", bid_c_cost="Toplam maliyet (M TL)", bid_c_save="Medyana göre tasarruf (%)", bid_c_tol="Tolerans içi saat (%)",
        bid_c_short="Eksik kalınan saat (%)",
        bid_month="Aylara göre maliyet (M TL)", bid_day="Bir günün teklifleri", bid_pick="Gün", bid_act="Gerçek",
        bid_find="**Bulgu:** 10:00'da bilinen bilgiyle medyan teklif zaten neredeyse en iyisi; yüzdeliğe kaydırmak medyanı geçemiyor. "
                 "Asıl değer, sistemin açık mı fazla mı vereceğini (SMF'nin PTF'ye göre yönünü) bilmekte: fiyatlar bilinseydi maliyet "
                 "yaklaşık %{up} düşerdi. Bu, D+1 sistem yönü tahmininin ve Gün İçi Piyasası'nda düzeltmenin değerini gösteriyor.",
        bid_note="Varsayımlar: saatlik uzlaştırma, her saat teklifin %10'u tolerans, YEKDEM ödemeleri yok. Maliyet = mükemmel tahmine göre kayıp; "
                 "Maliyet ve etki sekmesindeki simetrik yaklaşımdan farklı bir tanım.",
        live_intro="Her gün **10:05'te** (Türkiye saati) GitHub Actions ile otomatik çalışan gerçek tahmin: Open-Meteo'dan güncel ICON "
                   "tahmini indirilir, D+1, D+2 ve D+3 üretilir ve kaydedilir. EPİAŞ verisi geldikçe geçmiş tahminler gerçekleşenle karşılaştırılır.",
        live_none="Henüz canlı tahmin kaydı yok. GitHub'da **Actions → Daily HelioCast forecast → Run workflow** ile ilk çalıştırmayı başlatın.",
        live_last="Son tahmin", live_issued="Yayın zamanı", live_chart="Güncel tahmin: önümüzdeki 3 gün (MW)",
        live_score="Canlı karne (D+1)", live_noact="Gerçekleşen üretim henüz eklenmedi (EPİAŞ bilgileri GitHub Secrets'ta tanımlanınca otomatik gelir).",
        live_c_day="Gün", live_c_err="Hata (% kapasite)", live_c_cov="%80 aralık kapsaması (%)", live_c_fc="Tahmin (MWh)", live_c_act="Gerçek (MWh)",
        live_model="Canlı model, \"Kendi santralini dene\" sekmesindeki kompakt yöntemle (12 lokasyon, ICON, LightGBM q10/q50/q90) ulusal veride eğitilir. "
                   "Güncel üretim verisi olmadığı için geçmiş üretim özellikleri kullanılmaz.",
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
        tabs=["📈 Forecast", "🎯 Accuracy", "⚠️ Where is it hard?", "🔍 Why this forecast?", "💰 Cost and impact", "💹 Bidding strategy", "📡 Live forecast", "🗺️ Project and data", "🏭 Try your own plant"],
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
        pl_intro="**Prototype:** upload the hourly output of your own plant (or portfolio). The app downloads the archived DWD ICON "
                 "forecasts for that location, trains a **plant-specific model** with the project's method, measures it on the last 20% "
                 "of the period and forecasts **the next 3 days**.",
        pl_note="This is a prototype: uploaded data is not stored and is used only in this session. Weather comes from Open-Meteo's free API, "
                "which is for non-commercial use only; a commercial product needs a paid plan.",
        pl_mode="Data", pl_ex="Example: Türkiye YEKDEM solar total (12 locations)", pl_csv="My own CSV file",
        pl_ex_note="Example: the project's target series (EPİAŞ, January 2024 – October 2026) and its 12 weather locations. The weather history is ready, so training takes a few seconds.",
        pl_upload="Hourly output file (CSV)", pl_up_help="Columns: time (Türkiye time), power_mw, optional capacity_mw. At least 120 days after 22 January 2024.",
        pl_tpl="⬇️ Template CSV", pl_cap="Installed capacity (MWe)", pl_cap_help="If the CSV has a capacity_mw column, that is used.",
        pl_locs="Plant locations (add several rows for a portfolio; weight = share of installed capacity)",
        pl_run="▶️ Train the model and forecast", pl_need="Upload a CSV file first.",
        pl_s_load="Reading output data…", pl_s_wx="Downloading archived weather forecasts (Open-Meteo)…", pl_s_train="Training models (3 horizons × 3 quantiles)…",
        pl_s_fc="Downloading the latest weather forecast…", pl_done="Done", pl_fail="Something went wrong",
        pl_fc_fail="The latest forecast could not be downloaded ({e}); the back-test results are below.",
        pl_res="Results", pl_k_test="Test period", pl_k_test_d="last 20% of the data · {n} daylight hours", pl_k_err="D+1 error (LightGBM)", pl_k_err_d="persistence: {v}%",
        pl_k_skill="Skill (vs persistence)", pl_k_cov="80% interval coverage (D+1)", pl_k_cov_d="target 80%",
        pl_tbl_h="Horizon", pl_tbl_n="Test hours", pl_tbl_e="LightGBM error (%)", pl_tbl_p="Persistence error (%)", pl_tbl_s="Skill",
        pl_tbl_c="80% coverage (%)", pl_tbl_w="80% width (%)",
        pl_chart="Last 14 days of the test period (D+1)", pl_fc_title="Forecast for the next 3 days", pl_fc_dl="⬇️ Download the 3-day forecast (CSV)",
        pl_nolag="The data is not up to date (last value {d}), so the live forecast uses the weather forecast only, without recent output.",
        pl_method="Method: target = output / installed capacity; D+1/D+2/D+3 use ICON forecasts made 2/3/4 days earlier (no leakage); "
                  "LightGBM q10/q50/q90 per horizon; 80% band calibrated with split conformal; persistence = same hour one day earlier.",
        pl_err_days="Not enough data: at least 120 days after 22 January 2024 are needed.",
        pl_err_cap="Output is above the installed capacity in many hours; the capacity may be wrong (highest output ≈ {v} MW).",
        pl_err_csv="The CSV could not be read: {e}",
        ev_title="Standard evaluation (11_evaluation)", ev_h="Horizon", ev_rmse="RMSE skill (vs CLIPER)",
        ev_rmse_p="RMSE skill (vs persistence)", ev_crps="CRPS skill (vs CLIPER)", ev_dm="Diebold–Mariano p (vs CLIPER)",
        ev_days="Days LightGBM better (%)",
        ev_rel="Reliability of the quantiles (D+1)", ev_nom="Nominal quantile level", ev_obs="Share of actuals below the quantile",
        ev_ideal="ideal", ev_raw="raw", ev_cal="calibrated",
        ev_note="RMSE skill score as recommended by Yang et al. (2020). CRPS approximated with 19 quantiles interpolated from q10/q50/q90. "
                "Diebold–Mariano: daily loss differential, Newey–West variance; p < 0.001 = the difference is statistically significant.",
        bid_intro="**How much should be offered** in the day-ahead market for D+1? In Türkiye the imbalance price is asymmetric (shortfall "
                  "max(PTF, SMF) × 1.03, surplus min(PTF, SMF) × 0.97) and deviations beyond 10% pay an extra charge. This tab compares the "
                  "median bid with strategies that pick the \"best\" quantile under these rules, over the test year (12_bidding).",
        bid_k_med="Cost of the median bid", bid_k_best="Best feasible strategy", bid_k_up="If prices were known (upper bound)",
        bid_k_tol="Hours within the 10% tolerance", bid_sub_med="D+1, test year, approximate", bid_sub_up="saving: {v}%",
        bid_strat={"Median (q50)": "Median (q50)", "Newsvendor": "Newsvendor", "Tolerance-aware": "Tolerance-aware",
                   "Tolerance-aware (ML prices)": "Tolerance-aware (ML prices)", "Upper bound (true prices)": "Upper bound (true prices)"},
        bid_c_strat="Strategy", bid_c_cost="Total cost (M TL)", bid_c_save="Saving vs median (%)", bid_c_tol="Hours within tolerance (%)",
        bid_c_short="Short hours (%)",
        bid_month="Cost by month (M TL)", bid_day="Bids for one day", bid_pick="Day", bid_act="Actual",
        bid_find="**Finding:** with the information available at 10:00, the median bid is already close to the best; shifting to another quantile "
                 "does not beat it. The real value lies in knowing whether the system will be short or long (the direction of SMF vs PTF): "
                 "with known prices the cost would fall by about {up}%. This shows the value of a D+1 system-direction forecast and of intraday correction.",
        bid_note="Assumptions: hourly settlement, tolerance 10% of the bid in every hour, no YEKDEM payments. Cost = loss vs a perfect forecast; "
                 "a different definition from the symmetric one in the Cost and impact tab.",
        live_intro="A real forecast that runs automatically **every day at 10:05** (Türkiye time) with GitHub Actions: the latest ICON forecast is "
                   "downloaded from Open-Meteo, D+1, D+2 and D+3 are produced and saved. As EPİAŞ data arrives, past forecasts are scored.",
        live_none="No live forecast yet. Start the first run on GitHub: **Actions → Daily HelioCast forecast → Run workflow**.",
        live_last="Latest forecast", live_issued="Issued", live_chart="Current forecast: the next 3 days (MW)",
        live_score="Live scorecard (D+1)", live_noact="Actual output not added yet (it arrives automatically once the EPİAŞ details are set as GitHub Secrets).",
        live_c_day="Day", live_c_err="Error (% of capacity)", live_c_cov="80% interval coverage (%)", live_c_fc="Forecast (MWh)", live_c_act="Actual (MWh)",
        live_model="The live model uses the compact method of the \"Try your own plant\" tab (12 locations, ICON, LightGBM q10/q50/q90), trained on the "
                   "national data. Recent output is not available, so no past-output features are used.",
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
    for k in ["eval_rmse_skill", "eval_crps", "eval_diebold_mariano", "eval_reliability", "bidding_summary_d1", "bidding_by_month_d1"]:
        err[k] = pd.read_csv(DATA / f"{k}.csv")
    err["bid_hourly"] = pd.read_parquet(DATA / "bidding_hourly_d1.parquet")
    err["bid_hourly"]["time_utc"] = pd.to_datetime(err["bid_hourly"]["time_utc"], utc=True)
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

tab1, tab2, tab_hard, tab3, tab4, tab_bid, tab_live, tab5, tab_plant = st.tabs(L["tabs"])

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

    st.subheader(L["ev_title"])
    sk, cr, dm = err["eval_rmse_skill"], err["eval_crps"], err["eval_diebold_mariano"]
    crc = cr[cr.interval == "calibrated"].set_index("horizon")
    dmc = dm[(dm.reference == "cliper") & (dm.loss == "absolute")].set_index("horizon")
    pfmt = lambda v: "< 0,001" if (v < 0.001 and L is T["tr"]) else ("< 0.001" if v < 0.001 else fmt(v, 3))
    st.dataframe(pd.DataFrame({L["ev_h"]: sk.horizon, L["ev_rmse"]: [fmt(v, 2) for v in sk["RMSE skill vs CLIPER"]],
                              L["ev_rmse_p"]: [fmt(v, 2) for v in sk["RMSE skill vs persistence"]],
                              L["ev_crps"]: [fmt(crc.loc[h, "CRPS skill vs CLIPER"], 2) for h in sk.horizon],
                              L["ev_dm"]: [pfmt(dmc.loc[h, "p-value"]) for h in sk.horizon],
                              L["ev_days"]: [fmt(dmc.loc[h, "days LightGBM better %"]) for h in sk.horizon]}),
                hide_index=True, width="stretch")
    a, b = st.columns([1, 1])
    a.caption(L["ev_note"])
    rl = err["eval_reliability"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GRAY, dash="dash", width=1), name=L["ev_ideal"]))
    for name, col, lab in [("raw", ORANGE, L["ev_raw"]), ("calibrated", BLUE, L["ev_cal"])]:
        g = rl[(rl.interval == name) & (rl.horizon == 1)]
        fig.add_trace(go.Scatter(x=g.nominal, y=g.observed, mode="lines+markers", line=dict(color=col, width=2), name=lab))
    fig.update_layout(title=L["ev_rel"]); fig.update_xaxes(title=L["ev_nom"], range=[0, 1]); fig.update_yaxes(title=L["ev_obs"], range=[0, 1])
    b.plotly_chart(style(fig, 340), width="stretch")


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

# --------------------------------------------------------------------------- tab: bidding strategy
with tab_bid:
    st.markdown(L["bid_intro"])
    bs = err["bidding_summary_d1"].set_index("strategy")
    feas = bs.drop(index="Upper bound (true prices)")
    best = feas["total cost M TL"].idxmin()
    k = st.columns(4)
    kpi(k[0], L["bid_k_med"], f"{fmt(bs.loc['Median (q50)', 'total cost M TL'])} M TL", L["bid_sub_med"])
    kpi(k[1], L["bid_k_best"], f"{fmt(feas.loc[best, 'total cost M TL'])} M TL",
        L["bid_strat"][best] + " · " + L["bid_sub_up"].replace("{v}", fmt(feas.loc[best, "saving vs median %"], 2)))
    kpi(k[2], L["bid_k_up"], f"{fmt(bs.loc['Upper bound (true prices)', 'total cost M TL'])} M TL",
        L["bid_sub_up"].replace("{v}", fmt(bs.loc["Upper bound (true prices)", "saving vs median %"])))
    kpi(k[3], L["bid_k_tol"], f"{fmt(bs.loc['Median (q50)', 'hours within 10% tolerance %'])}%", L["bid_strat"]["Median (q50)"])
    st.markdown(L["bid_find"].replace("{up}", fmt(bs.loc["Upper bound (true prices)", "saving vs median %"], 0)))
    st.dataframe(pd.DataFrame({L["bid_c_strat"]: [L["bid_strat"][s_] for s_ in bs.index],
                               L["bid_c_cost"]: [fmt(v) for v in bs["total cost M TL"]],
                               L["bid_c_save"]: [fmt(v) for v in bs["saving vs median %"]],
                               L["bid_c_tol"]: [fmt(v) for v in bs["hours within 10% tolerance %"]],
                               L["bid_c_short"]: [fmt(v) for v in bs["short hours %"]]}), hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        bm = err["bidding_by_month_d1"]
        fig = go.Figure()
        for s_, col in [("Median (q50)", GRAY), ("Tolerance-aware (ML prices)", BLUE), ("Upper bound (true prices)", AQUA)]:
            fig.add_trace(go.Bar(x=bm.ym, y=bm[s_] if s_ in bm else None, name=L["bid_strat"][s_], marker_color=col))
        fig.update_layout(title=L["bid_month"], barmode="group"); fig.update_yaxes(title="M TL")
        st.plotly_chart(style(fig, 360), width="stretch")
    with b:
        bh = err["bid_hourly"].copy(); bh["t"] = bh.time_utc.dt.tz_convert(TR_TZ)
        days_b = sorted(bh.t.dt.date.unique())
        dsel = st.selectbox(L["bid_pick"], days_b, index=days_b.index(pd.Timestamp("2026-05-24").date()) if pd.Timestamp("2026-05-24").date() in days_b else 0, key="bid_day")
        g = bh[bh.t.dt.date == dsel]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=g.t, y=g.cf_true * g.capacity_mw, mode="markers", marker=dict(color=INK, size=6), name=L["bid_act"]))
        for s_, col, dash in [("Median (q50)", GRAY, "solid"), ("Tolerance-aware (ML prices)", BLUE, "solid"), ("Upper bound (true prices)", AQUA, "dot")]:
            fig.add_trace(go.Scatter(x=g.t, y=g[f"bid_{s_}"] * g.capacity_mw, mode="lines", line=dict(color=col, dash=dash, width=2), name=L["bid_strat"][s_]))
        fig.update_layout(title=L["bid_day"], hovermode="x unified"); fig.update_yaxes(title="MW")
        st.plotly_chart(style(fig, 360), width="stretch")
    st.caption(L["bid_note"])

# --------------------------------------------------------------------------- tab: live forecast
with tab_live:
    st.markdown(L["live_intro"])
    logp, actp = DATA / "live" / "forecast_log.csv", DATA / "live" / "actuals.csv"
    if not logp.exists():
        st.info(L["live_none"])
    else:
        lg = pd.read_csv(logp); lg["time_utc"] = pd.to_datetime(lg.time_utc, utc=True); lg["t"] = lg.time_utc.dt.tz_convert(TR_TZ)
        last = lg[lg.issue_date == lg.issue_date.max()].sort_values("t")
        k = st.columns(3)
        kpi(k[0], L["live_last"], str(last.issue_date.iloc[0]), f"{L['live_issued']}: {last.issue_time_tr.iloc[0]}")
        for i, h in enumerate([1, 2, 3][:2], start=1):
            gh = last[last.horizon == h]
            kpi(k[i], f"D+{h} (MWh)", fmt((gh.q50 * gh.capacity_mw).sum(), 0), f"{gh.t.iloc[0]:%d.%m.%Y}")
        fig = go.Figure()
        mw = lambda c: last[c] * last.capacity_mw
        fig.add_trace(go.Scatter(x=last.t, y=mw("q90"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=last.t, y=mw("q10"), fill="tonexty", fillcolor="rgba(37,125,224,0.18)", line=dict(width=0), name=L["band"]))
        fig.add_trace(go.Scatter(x=last.t, y=mw("q50"), line=dict(color=BLUE, width=2.5), name="LightGBM"))
        if actp.exists():
            ac = pd.read_csv(actp); ac["time_utc"] = pd.to_datetime(ac.time_utc, utc=True)
            acl = ac[ac.time_utc >= last.time_utc.min()]
            if len(acl):
                fig.add_trace(go.Scatter(x=acl.time_utc.dt.tz_convert(TR_TZ), y=acl.actual_mw, mode="markers", marker=dict(color=INK, size=5), name=L["actual"]))
        fig.update_layout(title=L["live_chart"], hovermode="x unified"); fig.update_yaxes(title="MW")
        st.plotly_chart(style(fig, 380), width="stretch")
        st.subheader(L["live_score"])
        if not actp.exists():
            st.caption(L["live_noact"])
        else:
            j = lg[lg.horizon == 1].merge(ac, on="time_utc", how="inner")
            j = j[j.q50 > 0]
            if j.empty:
                st.caption(L["live_noact"])
            else:
                j["day"] = j.t.dt.strftime("%Y-%m-%d")
                j["fc"] = j.q50 * j.capacity_mw
                sc = j.groupby("day").apply(lambda g: pd.Series({
                    L["live_c_err"]: fmt(100 * (g.fc - g.actual_mw).abs().mean() / g.capacity_mw.mean()),
                    L["live_c_cov"]: fmt(100 * ((g.actual_mw >= g.q10 * g.capacity_mw) & (g.actual_mw <= g.q90 * g.capacity_mw)).mean()),
                    L["live_c_fc"]: fmt(g.fc.sum(), 0), L["live_c_act"]: fmt(g.actual_mw.sum(), 0)}))
                st.dataframe(sc.sort_index(ascending=False).reset_index().rename(columns={"day": L["live_c_day"]}), hide_index=True, width="stretch")
    st.caption(L["live_model"])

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


# --------------------------------------------------------------------------- tab: try your own plant
@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600, max_entries=50)
def cached_history(lat, lon, start, end):
    return plant.fetch_history(lat, lon, start, end)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def cached_forecast(lat, lon, hour_key):
    return plant.fetch_forecast(lat, lon)


@st.cache_data(show_spinner=False)
def example_inputs():
    ex = pd.read_parquet(DATA / "example_weather_features.parquet")
    ex["time_utc"] = pd.to_datetime(ex["time_utc"], utc=True)
    nat = pd.read_parquet(DATA / "example_national.parquet")
    nat["time_utc"] = pd.to_datetime(nat["time_utc"], utc=True)
    nat = nat.set_index("time_utc")
    return ex, (nat.power_mw / nat.capacity_mw).clip(0, 1.1), nat.capacity_mw


def run_plant(mode, up, cap_in, locs, status):
    tr = L is T["tr"]
    status.write(L["pl_s_load"])
    if mode == "example":
        ex, cf, cap = example_inputs()
        wx = {h: g.drop(columns="horizon").set_index("time_utc") for h, g in ex.groupby("horizon")}
        locs = pts.copy()
    else:
        try:
            cf, cap = plant.read_user_csv(up, cap_in)
        except ValueError as e:
            if str(e).startswith("capacity:"):
                raise ValueError(L["pl_err_cap"].replace("{v}", fmt(float(str(e).split(":")[1])))) from None
            raise
        cf = cf[cf.index >= plant.ARCHIVE_START]
        if cf.index.normalize().nunique() < 120:
            raise ValueError(L["pl_err_days"])
        status.write(L["pl_s_wx"])
        end = min(cf.index.max(), pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=5)) + pd.Timedelta(days=1)
        raws = [cached_history(float(r.lat), float(r.lon), f"{cf.index.min():%Y-%m-%d}", f"{end:%Y-%m-%d}") for r in locs.itertuples()]
        wx = plant.weather_features(raws, locs, pd.DatetimeIndex(cf.index),
                                    {h: f"_previous_day{d}" for h, d in plant.HORIZON_TO_DAY.items()})
    status.write(L["pl_s_train"])
    frames = {h: plant.calendar_and_lags(f.copy(), cf, h) for h, f in wx.items()}
    recent = cf.index.max() >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3)
    out, models = plant.train_and_test(frames, cf, live_lags=recent)
    status.write(L["pl_s_fc"])
    fc, fc_err = None, None
    try:
        key = pd.Timestamp.now(tz="UTC").floor("h").isoformat()
        fc_raws = [cached_forecast(float(r.lat), float(r.lon), key) for r in locs.itertuples()]
        fc = plant.forecast_next_days(models, {h: o["Q"] for h, o in out.items()}, fc_raws, locs, cf)
        fc["capacity_mw"] = float(cap.iloc[-1])
    except Exception as e:  # keep the back-test even if the live call fails
        fc_err = str(e)[:160]
    return dict(out=out, fc=fc, fc_err=fc_err, recent=recent, last=cf.index.max(), cap=float(cap.iloc[-1]))


with tab_plant:
    st.markdown(L["pl_intro"])
    st.caption(L["pl_note"])
    mode = st.radio(L["pl_mode"], ["example", "csv"], format_func=lambda m: L["pl_ex"] if m == "example" else L["pl_csv"],
                    horizontal=True, key="pl_mode")
    up, cap_in, locs_in = None, 10.0, None
    if mode == "example":
        st.caption(L["pl_ex_note"])
    else:
        c1, c2 = st.columns([1.4, 1])
        up = c1.file_uploader(L["pl_upload"], type=["csv"], help=L["pl_up_help"])
        tpl = pd.DataFrame({"time": pd.date_range("2025-06-01", periods=48, freq="h").strftime("%Y-%m-%d %H:%M"),
                            "power_mw": np.round(np.clip(np.sin(np.linspace(0, 4 * np.pi, 48) - np.pi / 2) * 6 + 3, 0, None), 2),
                            "capacity_mw": 10.0})
        c1.download_button(L["pl_tpl"], tpl.to_csv(index=False).encode("utf-8-sig"), "heliocast_template.csv", "text/csv")
        cap_in = c2.number_input(L["pl_cap"], min_value=0.1, value=10.0, step=0.5, help=L["pl_cap_help"])
        st.caption(L["pl_locs"])
        locs_in = st.data_editor(pd.DataFrame([{"name": "Santral 1" if L is T["tr"] else "Plant 1", "lat": 37.71, "lon": 33.55, "weight": 1.0}]),
                                 num_rows="dynamic", key="pl_locs", width="stretch",
                                 column_config={"lat": st.column_config.NumberColumn(min_value=35.5, max_value=42.5, format="%.3f"),
                                                "lon": st.column_config.NumberColumn(min_value=25.5, max_value=45.0, format="%.3f"),
                                                "weight": st.column_config.NumberColumn(min_value=0.0, format="%.2f")})
    if st.button(L["pl_run"], type="primary"):
        if mode == "csv" and up is None:
            st.warning(L["pl_need"])
        else:
            with st.status(L["pl_run"].replace("▶️ ", ""), expanded=True) as status:
                try:
                    locs = None if locs_in is None else locs_in.dropna(subset=["lat", "lon"]).assign(
                        weight=lambda d: d.weight.fillna(1.0)).reset_index(drop=True)
                    st.session_state["plant_res"] = run_plant(mode, up, cap_in, locs, status)
                    st.session_state["plant_mode"] = mode
                    status.update(label=L["pl_done"], state="complete", expanded=False)
                except Exception as e:
                    st.session_state.pop("plant_res", None)
                    status.update(label=L["pl_fail"], state="error")
                    st.error(str(e) if isinstance(e, ValueError) else L["pl_err_csv"].format(e=str(e)[:200]))

    res = st.session_state.get("plant_res")
    if res is not None and st.session_state.get("plant_mode") == mode:
        out = res["out"]; o1 = out[1]
        st.subheader(L["pl_res"])
        k = st.columns(4)
        kpi(k[0], L["pl_k_test"], f"{o1['test_start']:%m/%y}–{o1['test_end']:%m/%y}", L["pl_k_test_d"].replace("{n}", f"{o1['n_test']:,}".replace(",", ".")))
        kpi(k[1], L["pl_k_err"], f"{fmt(o1['nmae'])}%", L["pl_k_err_d"].replace("{v}", fmt(o1["nmae_pers"])))
        kpi(k[2], L["pl_k_skill"], fmt(o1["skill"], 2), "D+1")
        kpi(k[3], L["pl_k_cov"], f"{fmt(o1['coverage'])}%", L["pl_k_cov_d"])
        st.dataframe(pd.DataFrame({L["pl_tbl_h"]: [f"D+{h}" for h in out], L["pl_tbl_n"]: [o["n_test"] for o in out.values()],
                                   L["pl_tbl_e"]: [fmt(o["nmae"]) for o in out.values()], L["pl_tbl_p"]: [fmt(o["nmae_pers"]) for o in out.values()],
                                   L["pl_tbl_s"]: [fmt(o["skill"], 2) for o in out.values()], L["pl_tbl_c"]: [fmt(o["coverage"]) for o in out.values()],
                                   L["pl_tbl_w"]: [fmt(o["width"]) for o in out.values()]}), hide_index=True, width="stretch")

        r = o1["result"]; r = r[r.index >= r.index.max() - pd.Timedelta(days=14)]
        r = r.reindex(pd.date_range(r.index.min(), r.index.max(), freq="h"))      # gaps at night, no lines across them
        tt = r.index.tz_convert(TR_TZ)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tt, y=r.q90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=tt, y=r.q10, fill="tonexty", fillcolor="rgba(37,125,224,0.18)", line=dict(width=0), name=L["band"]))
        fig.add_trace(go.Scatter(x=tt, y=r.q50, line=dict(color=BLUE, width=2.5), name="LightGBM"))
        fig.add_trace(go.Scatter(x=tt, y=r.lag_same_hour, line=dict(color=GRAY, width=1.5, dash="dot"), name="Persistence"))
        fig.add_trace(go.Scatter(x=tt, y=r.cf, mode="markers", marker=dict(color=INK, size=4), name=L["actual"]))
        fig.update_layout(title=L["pl_chart"], hovermode="x unified"); fig.update_yaxes(title=L["unit_cf"])
        st.plotly_chart(style(fig, 400), width="stretch")

        if res["fc"] is not None:
            f = res["fc"].copy(); f["t"] = pd.to_datetime(f.time_utc, utc=True).dt.tz_convert(TR_TZ)
            f = f.sort_values("t").drop_duplicates("t", keep="first")       # each hour from its own horizon
            mw = lambda c: f[c] * f.capacity_mw
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=f.t, y=mw("q90"), line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=f.t, y=mw("q10"), fill="tonexty", fillcolor="rgba(37,125,224,0.18)", line=dict(width=0), name=L["band"]))
            fig.add_trace(go.Scatter(x=f.t, y=mw("q50"), line=dict(color=BLUE, width=2.5), name="LightGBM", mode="lines",
                                     customdata=f.horizon, hovertemplate="%{y:.1f} MW (D+%{customdata})<extra></extra>"))
            fig.update_layout(title=L["pl_fc_title"], hovermode="x unified"); fig.update_yaxes(title="MW")
            st.plotly_chart(style(fig, 380), width="stretch")
            if not res["recent"]:
                st.caption(L["pl_nolag"].format(d=f"{res['last'].tz_convert(TR_TZ):%d.%m.%Y}"))
            tr = L is T["tr"]
            dl = pd.DataFrame({"time_tr": f.t.dt.strftime("%Y-%m-%d %H:%M"), "horizon": "D+" + f.horizon.astype(str),
                               "forecast_mw": mw("q50").round(2), "q10_mw": mw("q10").round(2), "q90_mw": mw("q90").round(2),
                               "forecast_cf": f.q50.round(4)})
            st.download_button(L["pl_fc_dl"], dl.to_csv(index=False, sep=";" if tr else ",", decimal="," if tr else ".").encode("utf-8-sig"),
                               "heliocast_next3days.csv", "text/csv")
        elif res["fc_err"]:
            st.warning(L["pl_fc_fail"].format(e=res["fc_err"]))
        st.caption(L["pl_method"] + f" ({plant.ENGINE})")
