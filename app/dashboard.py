"""Interactive Bilingual (EN/HE) Streamlit Control Center for AquaVoltaics Hybrid Multi-Loop RAS DSS."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aquavoltaics.climate_solar import fetch_open_meteo_hourly
from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)
from aquavoltaics.features import create_early_warning_targets, engineer_features
from aquavoltaics.models import train_anomaly_detector, train_early_warning_model
from aquavoltaics.real_data_loader import inject_stress_test_event, load_real_pond_csv
from aquavoltaics.simulator import simulate_multiloop_pond

st.set_page_config(
    page_title="AquaVoltaics DSS — Hybrid Multi-Loop RAS Control Center",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="auto",
)

TEXT = {
    "en": {
        "title": "🐟 AquaVoltaics — Hybrid Multi-Loop RAS Decision Support System",
        "csv_title": "🐟 AquaVoltaics — Real Pond CSV Analyzer & Stress-Tester",
        "controls_header": "☀️ AquaVoltaics Controls",
        "mode_label": "Data Mode (Hybrid Architecture)",
        "modes": [
            "Hybrid: Real Arava Solar (Open-Meteo) + Multi-Loop Sim",
            "Real Pond CSV Upload (Kaggle / Field) + Stress-Test",
            "Offline Synthetic Multi-Loop Simulator",
        ],
        "shading": "Solar Panel Shading (%)",
        "salinity": "Water Salinity (ppt)",
        "mullet": "Mullet Biomass (kg)",
        "prawn": "Macrobrachium Biomass (kg)",
        "days": "Simulation Horizon (days)",
        "inject": "Inject Stress & Sensor Fault Events",
        "weather_live": "Live Open-Meteo Arava Climate (30.77°N, 35.24°E)",
        "weather_offline": "Synthetic Arava Summer Profile (Offline Mode)",
        "caption_prefix": "Weather & Solar Source",
        "caption_chem": "Water Chemistry: Benson & Krause (1984) + Emerson (1975)",
        "tabs": [
            "🎛️ Live Control Center",
            "☀️ Solar Shading & PV Yield",
            "🤖 AI Early Warning (DO & TAN)",
            "🧪 Multi-Loop Nitrogen Cycle",
        ],
        "hour_slider": "Inspect Operating Hour (Chronological Holdout Window)",
        "kpi_do": "Dissolved Oxygen",
        "kpi_temp": "Water Temperature",
        "kpi_tan": "TAN (KPI < 1.5)",
        "kpi_risk": "6h Hypoxia Risk (AI)",
        "kpi_pv": "Solar PV Yield",
        "sat": "sat",
        "shade_short": "Shade",
        "now": "Now",
        "decisions_title": "Biological Control Decisions",
        "status_label": "Status",
        "severity_map": {"OK": "OK", "INFO": "INFO", "WARNING": "WARNING", "CRITICAL": "CRITICAL"},
        "feed_ctrl": "Feeding Controller",
        "recirc_ctrl": "Multi-Loop Recirculation Controller",
        "chart_do_temp": "Dissolved Oxygen (mg/L) & Temperature (°C)",
        "chart_tan_kpi": "TAN (mg/L) vs. 1.5 mg/L KPI",
        "solar_sub": "Solar-Covered vs. Open Pond (0% Shade) + Clean PV Output",
        "peak_cool": "Peak Water Cooling",
        "vs_open": "vs. Open Pond",
        "ph_swing": "Algae pH Swing Reduction",
        "suppressed": "Suppressed Blooms",
        "pv_yield": "Estimated Solar PV Yield",
        "peak": "Peak",
        "chart_temp_cmp": "Water Temperature (°C): Shaded vs. Open Pond",
        "chart_pv_kw": "Hourly Solar PV Power Generation (kW)",
        "ai_sub": "Leakage-Free Time-Series ML Evaluation (Chronological Holdout)",
        "hyp_pr": "Hypoxia 6h PR-AUC",
        "hyp_roc": "Hypoxia 6h ROC-AUC",
        "tan_pr": "TAN >= 1.5 (6h) PR-AUC",
        "iso_kpi": "Sensor Fault IsoForest",
        "chart_ai_do": "Actual DO (mg/L) on Unseen Holdout Period",
        "chart_ai_prob": "Predicted 6-Hour Hypoxia Risk Probability",
        "feat_imp_title": "Top Predictive Features (Permutation Importance)",
        "n_sub": "Multi-Loop Biological Filtration: TAN → NO3 & Toxic NH3",
        "chart_n_top": "TAN (mg/L) & Nitrate NO3 (mg/L)",
        "chart_n_bot": "Biofilter Health Ratio (NO3 / TAN)",
        "csv_upload": "Upload Pond Sensor CSV (Kaggle / AquaSustain / Field Log)",
        "csv_stress": "Optional Stress-Test Injection on Real Data",
        "stress_opts": ["None", "night_hypoxia", "biofilter_failure", "sensor_spike"],
        "csv_info": "Upload any CSV containing pond sensor columns (e.g., `temperature`, `dissolved_oxygen`, `ph`, `ammonia`, `nitrate`) to run causal cleaning, Emerson NH₃ toxicity calculation, biological control decisions, and stress-testing.",
        "csv_chart_title": "Uploaded Telemetry + Causal Cleaning & NH₃ Toxicity",
        "unit_kg_day": "kg/day",
        "unit_m3_hr": "m³/hr",
    },
    "he": {
        "title": "🐟 אקווה-וולטאיקס — מערכת בקרה וחיזוי לבריכות דגים סולאריות",
        "csv_title": "🐟 אקווה-וולטאיקס — ניתוח נתוני בריכות אמיתיים ובדיקות עומס",
        "controls_header": "☀️ פאנל שליטה ובקרה",
        "mode_label": "מקור נתונים (ארכיטקטורה היברידית)",
        "modes": [
            "מצב היברידי: אקלים חי מהערבה + סימולטור בריכה",
            "העלאת קובץ נתונים אמיתי (CSV) + בדיקת עומס",
            "סימולטור קיץ מלא (מצב אופליין)",
        ],
        "shading": "אחוז הצללה סולארית (%)",
        "salinity": "מליחות מים (ppt)",
        "mullet": "ביומסת בורי (ק״ג)",
        "prawn": "ביומסת סרטני מים מתוקים (ק״ג)",
        "days": "אופק סימולציה (ימים)",
        "inject": "הזרקת אירועי עקה ותקלות חיישן",
        "weather_live": "אקלים וקרינה חיים מהערבה (Open-Meteo)",
        "weather_offline": "פרופיל קיץ ערבה סינתטי (אופליין)",
        "caption_prefix": "מקור נתוני אקלים",
        "caption_chem": "משוואות כימיית מים תקניות (מסיסות חמצן ואמוניה רעילה)",
        "tabs": [
            "🎛️ חדר בקרה חי",
            "☀️ קירוי סולארי וחשמל",
            "🤖 תחזית סיכון והתרעות",
            "🧪 מעגל החנקן והפילטר",
        ],
        "hour_slider": "בחר שעת תפעול לבדיקה (חלון מבחן כרונולוגי)",
        "kpi_do": "חמצן מומס במים",
        "kpi_temp": "טמפרטורת מים",
        "kpi_tan": "אמוניה כללית (יעד < 1.5)",
        "kpi_risk": "סיכון היפוקסיה (6 שעות)",
        "kpi_pv": "ייצור חשמל סולארי",
        "sat": "רוויה",
        "shade_short": "הצללה",
        "now": "כרגע",
        "decisions_title": "החלטות בקרה ביולוגית",
        "status_label": "סטטוס מערכת",
        "severity_map": {"OK": "תקין", "INFO": "לידיעה", "WARNING": "אזהרה", "CRITICAL": "קריטי"},
        "feed_ctrl": "בקר האכלה אוטומטי",
        "recirc_ctrl": "בקר סחרור מים",
        "chart_do_temp": "חמצן מומס וטמפרטורת מים לאורך 72 שעות",
        "chart_tan_kpi": "אמוניה כללית מול יעד 1.5 מ״ג/ליטר",
        "solar_sub": "השוואת בריכה מקורה מול בריכה פתוחה ותפוקת חשמל סולארי",
        "peak_cool": "קירור שיא במים",
        "vs_open": "מול בריכה פתוחה",
        "ph_swing": "צמצום תנודות חומציות מאצות",
        "suppressed": "דיכוי פריחת אצות",
        "pv_yield": "ייצור חשמל סולארי יומי",
        "peak": "שיא",
        "chart_temp_cmp": "טמפרטורת מים: קירוי סולארי מול בריכה פתוחה",
        "chart_pv_kw": "הספק חשמל סולארי שעתי (קילוואט)",
        "ai_sub": "ביצועי מודלי חיזוי לסדרות זמן ללא דליפת מידע",
        "hyp_pr": "דיוק חיזוי היפוקסיה (PR-AUC)",
        "hyp_roc": "מדד הבחנה היפוקסיה (ROC-AUC)",
        "tan_pr": "דיוק חיזוי חריגת אמוניה (PR-AUC)",
        "iso_kpi": "זיהוי תקלות חיישן אוטומטי",
        "chart_ai_do": "חמצן מומס בפועל בתקופת המבחן",
        "chart_ai_prob": "הסתברות סיכון להיפוקסיה 6 שעות מראש",
        "feat_imp_title": "המשתנים המשפיעים ביותר על תחזית המודל",
        "n_sub": "ביצועי מערכת הסינון הביולוגי ומעגל החנקן",
        "chart_n_top": "אמוניה כללית וחנקות לאורך המחזור",
        "chart_n_bot": "מדד בריאות הפילטר הביולוגי (יחס חנקות לאמוניה)",
        "csv_upload": "העלאת קובץ מדידות חיישנים (CSV)",
        "csv_stress": "הזרקת תקלת בדיקה על הנתונים האמיתיים",
        "stress_opts": ["ללא תקלה", "נפילת חמצן לילית", "תקלת פילטר ביולוגי", "קפיצת חיישן"],
        "csv_info": "העלה כל קובץ CSV עם מדידות חיישנים (טמפרטורה, חמצן, חומציות, אמוניה וחנקות) כדי להריץ ניקוי נתונים, חישוב אמוניה רעילה והמלצות האכלה וסחרור.",
        "csv_chart_title": "נתוני החיישנים לאחר ניקוי וחישוב אמוניה רעילה",
        "unit_kg_day": "ק״ג/יום",
        "unit_m3_hr": "מ״ק/שעה",
    },
}

STRESS_KEY_MAP = {
    "None": "None",
    "ללא תקלה": "None",
    "night_hypoxia": "night_hypoxia",
    "נפילת חמצן לילית": "night_hypoxia",
    "biofilter_failure": "biofilter_failure",
    "תקלת פילטר ביולוגי": "biofilter_failure",
    "sensor_spike": "sensor_spike",
    "קפיצת חיישן": "sensor_spike",
}

if "lang" not in st.session_state:
    st.session_state["lang"] = "en"

# macOS-style Flag Toggle in sidebar
with st.sidebar:
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        if st.button(
            "🇺🇸 EN",
            use_container_width=True,
            type="primary" if st.session_state["lang"] == "en" else "secondary",
        ):
            st.session_state["lang"] = "en"
            st.rerun()
    with f_col2:
        if st.button(
            "🇮🇱 עב",
            use_container_width=True,
            type="primary" if st.session_state["lang"] == "he" else "secondary",
        ):
            st.session_state["lang"] = "he"
            st.rerun()

lang = st.session_state["lang"]
T = TEXT[lang]

# Shared responsive & mobile-first CSS (works cleanly on iOS/Android & desktop)
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.7rem 0.85rem;
    }
    @media (max-width: 768px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.1rem 0.75rem 2.5rem 0.75rem !important;
        }
        h1 {
            font-size: 1.42rem !important;
            line-height: 1.28 !important;
            margin-bottom: 0.35rem !important;
        }
        h2, h3 {
            font-size: 1.12rem !important;
            line-height: 1.3 !important;
        }
        /* 2-column KPI card grid on mobile instead of tall single-column stack */
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: wrap !important;
            gap: 0.55rem !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {
            flex: 1 1 calc(50% - 0.55rem) !important;
            min-width: calc(50% - 0.55rem) !important;
            width: calc(50% - 0.55rem) !important;
        }
        [data-testid="stMetric"] {
            padding: 0.55rem 0.65rem !important;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
            white-space: normal !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.28rem !important;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.75rem !important;
        }
        /* Swipeable horizontal tab bar on mobile */
        .stTabs [role="tablist"] {
            overflow-x: auto !important;
            overflow-y: hidden !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
            gap: 0.35rem !important;
            padding-bottom: 0.2rem !important;
        }
        .stTabs [role="tablist"]::-webkit-scrollbar {
            display: none !important;
        }
        .stTabs [role="tab"] {
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            font-size: 0.86rem !important;
            padding: 0.45rem 0.6rem !important;
        }
        /* Keep top-corner flag toggle compact on mobile */
        .st-key-corner_flag_toggle button {
            width: auto !important;
            padding: 0.25rem 0.7rem !important;
            min-height: 2.1rem !important;
            font-size: 0.85rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Modern Streamlit 1.38+ RTL CSS: keep stAppViewContainer & stSidebar in native LTR so mobile sidebar collapse never breaks
if lang == "he":
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"],
        [data-testid="stSidebarContent"],
        [data-testid="stMarkdownContainer"],
        [data-testid="stAlert"],
        .stTabs [role="tablist"],
        .stTabs [role="tab"] {
            direction: rtl !important;
            text-align: right !important;
        }
        [data-testid="stSidebar"][aria-expanded="false"] {
            visibility: hidden !important;
            pointer-events: none !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"] {
            direction: ltr !important;
            text-align: right !important;
            justify-content: flex-end !important;
        }
        [data-testid="stPlotlyChart"] {
            direction: ltr !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# Compact top-corner macOS-style flag switch in main header
h_main, h_flag = st.columns([11, 1.5])
with h_flag:
    next_label = "🇮🇱 עב" if lang == "en" else "🇺🇸 EN"
    if st.button(next_label, key="corner_flag_toggle", help="Switch Language / החלף שפה"):
        st.session_state["lang"] = "he" if lang == "en" else "en"
        st.rerun()

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def style_fig(fig: go.Figure, height: int = 440) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=48, b=22),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1, font=dict(size=11)),
    )
    return fig


@st.cache_data(show_spinner=False, ttl=3600)
def load_arava_weather(past_days: int):
    return fetch_open_meteo_hourly(past_days=past_days, forecast_days=3)


@st.cache_data(show_spinner=False)
def run_simulated_pipeline(
    days: int,
    shading_pct: float,
    salinity_ppt: float,
    mullet_kg: float,
    prawn_kg: float,
    inject_events: bool,
    use_real_weather: bool,
):
    cfg = PondConfig(
        shading_pct=shading_pct,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
    )
    weather_df = load_arava_weather(min(days, 90)) if use_real_weather else None
    used_live_weather = weather_df is not None

    raw = simulate_multiloop_pond(
        days=days, config=cfg, inject_events=inject_events, seed=42, external_weather=weather_df
    )
    feat = engineer_features(raw)
    labeled = create_early_warning_targets(feat, horizon_hours=6)

    anomaly_res = train_anomaly_detector(raw)
    ew_hypoxia = train_early_warning_model(labeled, target_col="target_hypoxia_6h")
    ew_tan = train_early_warning_model(labeled, target_col="target_tan_breach_6h")

    unshaded_cfg = PondConfig(
        shading_pct=0.0,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
    )
    unshaded_raw = simulate_multiloop_pond(
        days=days, config=unshaded_cfg, inject_events=False, seed=42, external_weather=weather_df
    )
    unshaded_feat = engineer_features(unshaded_raw)

    return cfg, raw, feat, labeled, anomaly_res, ew_hypoxia, ew_tan, unshaded_feat, used_live_weather


# Sidebar Controls
st.sidebar.title(T["controls_header"])
mode_idx = st.sidebar.radio(
    T["mode_label"],
    options=[0, 1, 2],
    format_func=lambda i: T["modes"][i],
)

shading_pct = st.sidebar.slider(T["shading"], 0, 90, 75, step=5)
salinity_ppt = st.sidebar.slider(T["salinity"], 0.5, 15.0, 2.5, step=0.5)
mullet_kg = st.sidebar.slider(T["mullet"], 500, 5000, 2500, step=250)
prawn_kg = st.sidebar.slider(T["prawn"], 50, 1000, 350, step=50)

thresholds = WaterQualityThresholds()

# MODE 1: Real CSV Upload
if mode_idx == 1:
    uploaded = st.sidebar.file_uploader(T["csv_upload"], type=["csv"])
    stress_label = st.sidebar.selectbox(T["csv_stress"], T["stress_opts"])
    stress_choice = STRESS_KEY_MAP[stress_label]
    with h_main:
        st.title(T["csv_title"])
    if uploaded is None:
        st.info(T["csv_info"])
        st.stop()

    cfg = PondConfig(
        shading_pct=shading_pct,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=float(mullet_kg),
        prawn_biomass_kg=float(prawn_kg),
    )
    raw = load_real_pond_csv(uploaded, default_salinity_ppt=salinity_ppt, shading_pct=shading_pct)
    if stress_choice != "None":
        raw = inject_stress_test_event(raw, scenario=stress_choice)
    feat = engineer_features(raw)

    latest = feat.iloc[-1]
    status = evaluate_pond_status(latest, thresholds, lang=lang)
    decision = recommend_feeding_and_recirculation(latest, cfg, thresholds, lang=lang)
    sev_display = T["severity_map"][status["severity"]]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(T["kpi_do"], f"{latest['do_mg_l']:.2f} mg/L", f"{latest['do_pct_sat']:.0f}% {T['sat']}")
    c2.metric(T["kpi_temp"], f"{latest['temp_c']:.1f} °C")
    c3.metric(T["kpi_tan"], f"{latest['tan_mg_l']:.2f} mg/L", f"NH3: {latest['nh3_mg_l']:.3f}")
    c4.metric(T["feed_ctrl"], f"{decision['recommended_daily_feed_kg']:.1f} {T['unit_kg_day']}", sev_display)

    st.subheader(T["csv_chart_title"])
    fig_csv = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("DO & TAN (mg/L)", "NH3 (mg/L)"))
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["do_mg_l"], name="DO (mg/L)"), row=1, col=1)
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)"), row=1, col=1)
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["nh3_mg_l"], name="NH3 (mg/L)", line=dict(color="#ef4444")), row=2, col=1)
    fig_csv.add_hline(y=thresholds.nh3_critical_mg_l, line_dash="dash", line_color="#ef4444", row=2, col=1)
    st.plotly_chart(style_fig(fig_csv, 440), use_container_width=True, config=PLOTLY_CONFIG)
    st.stop()

# MODE 0 (Hybrid Live Weather) or MODE 2 (Offline Synthetic)
days = st.sidebar.slider(T["days"], 30, 90, 60, step=15)
inject_events = st.sidebar.checkbox(T["inject"], value=True)
use_real_weather = mode_idx == 0

cfg, raw, feat, labeled, anomaly_res, ew_hypoxia, ew_tan, unshaded_feat, used_live = run_simulated_pipeline(
    days, shading_pct, salinity_ppt, float(mullet_kg), float(prawn_kg), inject_events, use_real_weather
)

weather_label = T["weather_live"] if used_live else T["weather_offline"]
with h_main:
    st.title(T["title"])
    st.caption(f"{T['caption_prefix']}: **{weather_label}** • {T['caption_chem']}")

tab1, tab2, tab3, tab4 = st.tabs(T["tabs"])

with tab1:
    test_preds = ew_hypoxia["test_predictions"]
    merged_tail = feat.merge(
        test_preds[["timestamp", "predicted_risk_prob"]], on="timestamp", how="inner"
    )
    hour_idx = st.slider(
        T["hour_slider"],
        0,
        max(len(merged_tail) - 1, 1),
        max(len(merged_tail) - 1, 0),
    )
    current_row = merged_tail.iloc[hour_idx]
    current_risk = float(current_row["predicted_risk_prob"])

    status = evaluate_pond_status(current_row, thresholds, lang=lang)
    decision = recommend_feeding_and_recirculation(
        current_row, cfg, thresholds, hypoxia_prob_6h=current_risk, lang=lang
    )
    sev_display = T["severity_map"][status["severity"]]
    avg_daily_kwh = float(feat["pv_power_kw"].sum() / max(len(feat) / 24.0, 1.0))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(T["kpi_do"], f"{current_row['do_mg_l']:.2f} mg/L", f"{current_row['do_pct_sat']:.0f}% {T['sat']}")
    c2.metric(T["kpi_temp"], f"{current_row['temp_c']:.1f} °C", f"{T['shade_short']}: {shading_pct}%")
    c3.metric(T["kpi_tan"], f"{current_row['tan_mg_l']:.2f} mg/L", f"NH3: {current_row['nh3_mg_l']:.3f}")
    c4.metric(T["kpi_risk"], f"{current_risk * 100:.1f}%", sev_display)
    c5.metric(T["kpi_pv"], f"{avg_daily_kwh:.0f} kWh/d", f"{T['now']}: {current_row['pv_power_kw']:.1f} kW")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        window_start = max(0, hour_idx - 72)
        window_df = merged_tail.iloc[window_start : hour_idx + 1]
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=(T["chart_do_temp"], T["chart_tan_kpi"]),
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        )
        fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["do_mg_l"], name="DO (mg/L)", line=dict(color="#38bdf8", width=2.5)), row=1, col=1, secondary_y=False)
        fig.add_hline(y=thresholds.do_critical_mg_l, line_dash="dash", line_color="#ef4444", row=1, col=1)
        fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["temp_c"], name="Temp (°C)", line=dict(color="#fb923c", width=1.8, dash="dot")), row=1, col=1, secondary_y=True)
        fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#34d399", width=2.2)), row=2, col=1)
        fig.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="#ef4444", row=2, col=1)
        st.plotly_chart(style_fig(fig, 430), use_container_width=True, config=PLOTLY_CONFIG)

    with col_right:
        st.subheader(T["decisions_title"])
        if status["severity"] == "CRITICAL":
            st.error(f"**{T['status_label']}: {sev_display}**")
        elif status["severity"] == "WARNING":
            st.warning(f"**{T['status_label']}: {sev_display}**")
        else:
            st.success(f"**{T['status_label']}: {sev_display}**")
        for alert in status["alerts"]:
            st.write(f"- {alert}")
        st.markdown(f"**{T['feed_ctrl']}**")
        st.info(f"**{decision['recommended_daily_feed_kg']} {T['unit_kg_day']}** ({decision['feed_multiplier_pct']}%)\n\n{decision['feed_reason']}")
        st.markdown(f"**{T['recirc_ctrl']}**")
        st.info(f"**{decision['recommended_recirc_m3_hr']} {T['unit_m3_hr']}** ({decision['recirc_multiplier_pct']}%)\n\n{decision['recirc_reason']}")

with tab2:
    st.subheader(f"{T['solar_sub']} ({shading_pct}%)")
    sample_n = min(14 * 24, len(feat))
    shaded_sample = feat.iloc[:sample_n]
    unshaded_sample = unshaded_feat.iloc[:sample_n]

    peak_temp_drop = unshaded_sample["temp_c"].max() - shaded_sample["temp_c"].max()
    ph_swing_reduction = max(0.0, (1.0 - shaded_sample["ph"].std() / max(unshaded_sample["ph"].std(), 1e-6)) * 100)
    avg_daily_kwh = float(shaded_sample["pv_power_kw"].sum() / max(len(shaded_sample) / 24.0, 1.0))

    m1, m2, m3 = st.columns(3)
    m1.metric(T["peak_cool"], f"-{peak_temp_drop:.1f} °C", T["vs_open"])
    m2.metric(T["ph_swing"], f"{ph_swing_reduction:.0f}%", T["suppressed"])
    m3.metric(T["pv_yield"], f"{avg_daily_kwh:.0f} kWh/day", f"{T['peak']} {shaded_sample['pv_power_kw'].max():.1f} kW")

    fig_shade = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=(T["chart_temp_cmp"], T["chart_pv_kw"]),
    )
    fig_shade.add_trace(go.Scatter(x=unshaded_sample["timestamp"], y=unshaded_sample["temp_c"], name="Open Pond (0%)", line=dict(color="#ef4444", dash="dot")), row=1, col=1)
    fig_shade.add_trace(go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["temp_c"], name=f"Solar-Covered ({shading_pct}%)", line=dict(color="#38bdf8", width=2.5)), row=1, col=1)
    fig_shade.add_trace(go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["pv_power_kw"], name="PV Output (kW)", fill="tozeroy", line=dict(color="#f59e0b")), row=2, col=1)
    st.plotly_chart(style_fig(fig_shade, 450), use_container_width=True, config=PLOTLY_CONFIG)

with tab3:
    st.subheader(T["ai_sub"])
    em = ew_hypoxia["metrics"]
    tm = ew_tan["metrics"]
    am = anomaly_res["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(T["hyp_pr"], f"{em['holdout_pr_auc']:.3f}", f"Recall: {em['holdout_recall']*100:.0f}%")
    k2.metric(T["hyp_roc"], f"{em['holdout_roc_auc']:.3f}", f"Precision: {em['holdout_precision']*100:.0f}%")
    k3.metric(T["tan_pr"], f"{tm['holdout_pr_auc']:.3f}", f"Recall: {tm['holdout_recall']*100:.0f}%")
    k4.metric(T["iso_kpi"], f"{am.get('test_recall', 0)*100:.0f}%", f"Flagged: {am.get('flagged_pct', 0):.1f}%")

    tp = ew_hypoxia["test_predictions"]
    fig_ml = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=(T["chart_ai_do"], T["chart_ai_prob"]),
    )
    fig_ml.add_trace(go.Scatter(x=tp["timestamp"], y=tp["do_mg_l"], name="Actual DO (mg/L)", line=dict(color="#38bdf8")), row=1, col=1)
    fig_ml.add_hline(y=4.3, line_dash="dash", line_color="#ef4444", row=1, col=1)
    fig_ml.add_trace(go.Scatter(x=tp["timestamp"], y=tp["predicted_risk_prob"], name="6h Hypoxia Risk", fill="tozeroy", line=dict(color="#ef4444")), row=2, col=1)
    st.plotly_chart(style_fig(fig_ml, 430), use_container_width=True, config=PLOTLY_CONFIG)

    st.subheader(T["feat_imp_title"])
    top_imp = ew_hypoxia["feature_importances"].head(8).iloc[::-1]
    fig_imp = go.Figure(go.Bar(x=top_imp["importance"], y=top_imp["feature"], orientation="h", marker_color="#14b8a6"))
    st.plotly_chart(style_fig(fig_imp, 290), use_container_width=True, config=PLOTLY_CONFIG)

with tab4:
    st.subheader(T["n_sub"])
    fig_n = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=(T["chart_n_top"], T["chart_n_bot"]),
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    )
    fig_n.add_trace(go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#ef4444")), row=1, col=1, secondary_y=False)
    fig_n.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="#ef4444", row=1, col=1)
    fig_n.add_trace(go.Scatter(x=feat["timestamp"], y=feat["nitrate_mg_l"], name="NO3 (mg/L)", line=dict(color="#34d399")), row=1, col=1, secondary_y=True)
    fig_n.add_trace(go.Scatter(x=feat["timestamp"], y=feat["no3_to_tan_ratio"], name="NO3 / TAN", line=dict(color="#a78bfa")), row=2, col=1)
    st.plotly_chart(style_fig(fig_n, 440), use_container_width=True, config=PLOTLY_CONFIG)
