"""Interactive Bilingual (EN/HE) Streamlit Control Center for AquaVoltaics Hybrid Multi-Loop RAS DSS."""

from __future__ import annotations

import html as html_lib
import json
import re
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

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

LRI = "\u2066"
PDI = "\u2069"
NBSP = "\u00A0"
NBHY = "\u2011"
_LRI_RE = re.compile(r"\u2066([^\u2069]*)\u2069")


def ltr(value: str, nb: bool = True) -> str:
    """Wrap numbers, units, ranges, or English terms with Unicode LTR isolate marks.

    When nb=True, converts regular spaces/hyphens inside the token to non-breaking forms
    so narrow RTL viewports never split parenthesized tokens like (ROC-AUC) across lines.
    """
    clean = value.replace(" ", NBSP).replace("-", NBHY) if nb else value
    return f"{LRI}{clean}{PDI}"


def bidi_html(text: str) -> str:
    """Escape text safely and turn LTR-isolated spans into explicit <span dir="ltr"> tags."""
    escaped = html_lib.escape(text)
    return _LRI_RE.sub(r'<span dir="ltr" class="av-ltr">\1</span>', escaped)


TEXT = {
    "en": {
        "title": "🐟 AquaVoltaics — Multi-Loop RAS Control Center",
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
        "kpi_tan": "TAN (KPI < 1.5 mg/L)",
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
        "recall_lbl": "Recall",
        "precision_lbl": "Precision",
        "flagged_lbl": "Flagged",
        "chart_ai_do": "Actual DO (mg/L) on Unseen Holdout Period",
        "chart_ai_prob": "Predicted 6-Hour Hypoxia Risk Probability",
        "feat_imp_title": "Top Predictive Features (Permutation Importance)",
        "n_sub": "Multi-Loop Biological Filtration: TAN → NO₃ & Toxic NH₃",
        "chart_n_top": "TAN (mg/L) & Nitrate NO₃ (mg/L)",
        "chart_n_bot": "Biofilter Health Ratio (NO₃ / TAN)",
        "csv_upload": "Upload Pond Sensor CSV (Kaggle / AquaSustain / Field Log)",
        "csv_stress": "Optional Stress-Test Injection on Real Data",
        "stress_opts": ["None", "night_hypoxia", "biofilter_failure", "sensor_spike"],
        "csv_info": (
            "Upload any CSV containing pond sensor columns "
            "(temperature, dissolved_oxygen, ph, ammonia, nitrate) "
            "to run causal cleaning, Emerson NH₃ toxicity calculation, biological control decisions, and stress-testing."
        ),
        "csv_chart_title": "Uploaded Telemetry + Causal Cleaning & NH₃ Toxicity",
        "unit_kg_day": "kg/day",
        "unit_m3_hr": "m³/hr",
        "trace_open_pond": "Open Pond (0%)",
        "trace_shaded_pond": "Solar-Covered",
        "trace_pv_kw": "PV Output (kW)",
        "trace_actual_do": "Actual DO (mg/L)",
        "trace_hypoxia_prob": "6h Hypoxia Risk",
        "zoom_btn": "Zoom",
        "zoom_reset": "Reset",
        "zoom_close": "Close",
        "zoom_hint": "Pinch to zoom • Drag to pan • Double-tap to reset",
        "zoom_default_title": "Chart View",
    },
    "he": {
        "title": "🐟 אקווה-וולטאיקס — מערכת בקרה וחיזוי לבריכות סולאריות",
        "csv_title": f"🐟 אקווה-וולטאיקס — ניתוח נתוני בריכות {ltr('(CSV)')} ובדיקות עומס",
        "controls_header": "☀️ פאנל שליטה ובקרה",
        "mode_label": "מקור נתונים (ארכיטקטורה היברידית)",
        "modes": [
            f"מצב היברידי: אקלים חי מהערבה {ltr('(Open-Meteo)')} + סימולטור",
            f"העלאת קובץ נתונים אמיתי {ltr('(CSV)')} + בדיקת עומס",
            "סימולטור קיץ מלא (מצב אופליין)",
        ],
        "shading": f"אחוז הצללה סולארית {ltr('(%)')}",
        "salinity": f"מליחות מים {ltr('(ppt)')}",
        "mullet": "ביומסת בורי (ק״ג)",
        "prawn": "ביומסת סרטני מים מתוקים (ק״ג)",
        "days": "אופק סימולציה (ימים)",
        "inject": "הזרקת אירועי עקה ותקלות חיישן",
        "weather_live": f"אקלים וקרינה חיים מהערבה — {ltr('Open-Meteo')} · {ltr('30.77°N, 35.24°E')}",
        "weather_offline": "פרופיל קיץ ערבה סינתטי (אופליין)",
        "caption_prefix": "מקור נתוני אקלים",
        "caption_chem": f"כימיית מים תקנית: {ltr('Benson & Krause (1984)')} + {ltr('Emerson (1975)')}",
        "tabs": [
            "🎛️ חדר בקרה חי",
            "☀️ קירוי סולארי וחשמל",
            "🤖 תחזית סיכון והתרעות",
            "🧪 מעגל החנקן והפילטר",
        ],
        "hour_slider": "בחר שעת תפעול לבדיקה (חלון מבחן כרונולוגי)",
        "kpi_do": "חמצן מומס במים",
        "kpi_temp": "טמפרטורת מים",
        "kpi_tan": f"אמוניה כללית {ltr('(TAN < 1.5 mg/L)')}",
        "kpi_risk": f"סיכון היפוקסיה ({ltr('6')} שעות)",
        "kpi_pv": "ייצור חשמל סולארי",
        "sat": "רוויה",
        "shade_short": "הצללה",
        "now": "כרגע",
        "decisions_title": "החלטות בקרה ביולוגית",
        "status_label": "סטטוס מערכת",
        "severity_map": {"OK": "תקין", "INFO": "לידיעה", "WARNING": "אזהרה", "CRITICAL": "קריטי"},
        "feed_ctrl": "בקר האכלה אוטומטי",
        "recirc_ctrl": "בקר סחרור מים",
        "chart_do_temp": f"חמצן מומס {ltr('(DO)')} וטמפרטורת מים {ltr('(72h)')}",
        "chart_tan_kpi": f"אמוניה כללית מול יעד {ltr('1.5 mg/L')}",
        "solar_sub": "השוואת בריכה מקורה מול בריכה פתוחה ותפוקת חשמל סולארי",
        "peak_cool": "קירור שיא במים",
        "vs_open": "מול בריכה פתוחה",
        "ph_swing": f"צמצום תנודות {ltr('pH')} מאצות",
        "suppressed": "דיכוי פריחת אצות",
        "pv_yield": "ייצור חשמל סולארי יומי",
        "peak": "שיא",
        "chart_temp_cmp": f"טמפרטורת מים {ltr('(°C)')}: קירוי סולארי מול בריכה פתוחה",
        "chart_pv_kw": f"הספק חשמל סולארי שעתי {ltr('(kW)')}",
        "ai_sub": "ביצועי מודלי חיזוי לסדרות זמן ללא דליפת מידע",
        "hyp_pr": f"דיוק חיזוי היפוקסיה {ltr('(PR-AUC)')}",
        "hyp_roc": f"מדד הבחנה היפוקסיה {ltr('(ROC-AUC)')}",
        "tan_pr": f"חיזוי חריגת {ltr('TAN')} {ltr('(PR-AUC)')}",
        "iso_kpi": f"זיהוי תקלות חיישן {ltr('(IsoForest)')}",
        "recall_lbl": "רגישות",
        "precision_lbl": "דיוק",
        "flagged_lbl": "חריגות",
        "chart_ai_do": f"חמצן מומס בפועל {ltr('(mg/L)')} בתקופת המבחן",
        "chart_ai_prob": f"הסתברות סיכון להיפוקסיה {ltr('6')} שעות מראש",
        "feat_imp_title": "המשתנים המשפיעים ביותר על תחזית המודל",
        "n_sub": f"ביצועי מערכת הסינון הביולוגי ומעגל החנקן {ltr('(TAN → NO₃ / NH₃)')}",
        "chart_n_top": f"אמוניה כללית {ltr('(TAN)')} וחנקות {ltr('(NO₃)')}",
        "chart_n_bot": f"מדד בריאות הפילטר הביולוגי {ltr('(NO₃ / TAN)')}",
        "csv_upload": f"העלאת קובץ מדידות חיישנים {ltr('(CSV)')}",
        "csv_stress": "הזרקת תקלת בדיקה על הנתונים האמיתיים",
        "stress_opts": ["ללא תקלה", "נפילת חמצן לילית", "תקלת פילטר ביולוגי", "קפיצת חיישן"],
        "csv_info": (
            f"העלה כל קובץ {ltr('CSV')} עם מדידות חיישנים "
            "(טמפרטורה, חמצן, חומציות, אמוניה וחנקות) כדי להריץ ניקוי נתונים סיבתי, "
            f"חישוב אמוניה רעילה {ltr('(NH₃)')} והמלצות האכלה וסחרור."
        ),
        "csv_chart_title": f"נתוני החיישנים לאחר ניקוי וחישוב אמוניה רעילה {ltr('(NH₃)')}",
        "unit_kg_day": "ק״ג/יום",
        "unit_m3_hr": "מ״ק/שעה",
        "trace_open_pond": f"בריכה פתוחה {ltr('(0%)')}",
        "trace_shaded_pond": "קירוי סולארי",
        "trace_pv_kw": f"הספק סולארי {ltr('(kW)')}",
        "trace_actual_do": f"חמצן בפועל {ltr('(mg/L)')}",
        "trace_hypoxia_prob": f"סיכון היפוקסיה {ltr('(6h)')}",
        "zoom_btn": "הגדל",
        "zoom_reset": "איפוס",
        "zoom_close": "סגור",
        "zoom_hint": "צביטה ב-2 אצבעות לזום • גרירה להזזה • לחיצה כפולה לאיפוס",
        "zoom_default_title": "תצוגת גרף מוגדלת",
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

# macOS-style compact segmented language toggle in sidebar
with st.sidebar:
    with st.container(key="av_sidebar_lang"):
        f_col1, f_col2 = st.columns(2, gap="small")
        with f_col1:
            if st.button(
                "🇺🇸 EN",
                key="sidebar_lang_en",
                use_container_width=True,
                type="primary" if st.session_state["lang"] == "en" else "secondary",
            ):
                st.session_state["lang"] = "en"
                st.rerun()
        with f_col2:
            if st.button(
                "🇮🇱 עב",
                key="sidebar_lang_he",
                use_container_width=True,
                type="primary" if st.session_state["lang"] == "he" else "secondary",
            ):
                st.session_state["lang"] = "he"
                st.rerun()

lang = st.session_state["lang"]
is_he = lang == "he"
T = TEXT[lang]


def inject_global_styles(rtl_mode: bool) -> None:
    """Inject responsive desktop/iPad/mobile CSS, V46 sticky header, RTL/LTR scoping, and iOS polish."""
    direction_css = (
        """
        /* Scope RTL strictly to inner content containers so Streamlit chrome & sidebar collapse stay native LTR */
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stSidebar"],
        [data-testid="stHeader"] {
            direction: ltr !important;
        }
        [data-testid="stMainBlockContainer"],
        [data-testid="stSidebarContent"],
        [data-testid="stMarkdownContainer"],
        [data-testid="stAlert"],
        .stTabs [role="tablist"],
        .stTabs [role="tab"],
        [data-testid="stMetric"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricDelta"],
        .av-caption,
        .av-title-block,
        .av-status-banner,
        .av-alert-list,
        .av-decision-card {
            direction: rtl !important;
            text-align: right !important;
        }
        [data-testid="stMetricLabel"] {
            justify-content: flex-start !important;
        }
        [data-testid="stMetricValue"] {
            direction: ltr !important;
            unicode-bidi: isolate !important;
            text-align: right !important;
            justify-content: flex-end !important;
            width: 100% !important;
        }
        [data-testid="stMetricDelta"] {
            justify-content: flex-start !important;
        }
        [data-testid="stPlotlyChart"],
        [data-baseweb="slider"] {
            direction: ltr !important;
        }
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"] {
            direction: rtl !important;
        }
        .st-key-av_sidebar_lang [data-testid="stHorizontalBlock"] {
            direction: ltr !important;
        }
        """
        if rtl_mode
        else """
        /* Explicitly reset LTR on every container so HE -> EN toggle never retains RTL alignment */
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        [data-testid="stSidebar"],
        [data-testid="stSidebarContent"],
        [data-testid="stHeader"],
        [data-testid="stMarkdownContainer"],
        [data-testid="stAlert"],
        .stTabs [role="tablist"],
        .stTabs [role="tab"],
        [data-testid="stMetric"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        .av-caption,
        .av-title-block,
        .av-status-banner,
        .av-alert-list,
        .av-decision-card,
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"] {
            direction: ltr !important;
            text-align: left !important;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"] {
            justify-content: flex-start !important;
        }
        """
    )

    st.markdown(
        f"""
        <style id="av-dashboard-styles">
        :root {{
            --av-st-header-h: 44px;
            --av-tabs-top: 106px;
            --av-hide-dist: 185px;
            --av-border: rgba(148, 163, 184, 0.22);
            --av-surface: rgba(148, 163, 184, 0.07);
            --av-surface-strong: rgba(148, 163, 184, 0.14);
        }}

        /* Use overflow-x: clip (never hidden) on html/body so sticky/fixed positioning never breaks */
        html, body {{
            overflow-x: clip !important;
            max-width: 100% !important;
            -webkit-text-size-adjust: 100%;
        }}

        /* Keep ancestors of sticky header & tab slots overflow-visible */
        [data-testid="stMainBlockContainer"],
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
        [data-testid="stElementContainer"]:has(.stTabs),
        [data-testid="stLayoutWrapper"]:has(.stTabs),
        .stTabs,
        .stTabs [data-baseweb="tabs"] {{
            overflow: visible !important;
        }}

        /* Explicit centering across desktop, iPad (portrait/landscape), and iPhone */
        [data-testid="stMain"] {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            width: 100% !important;
        }}
        [data-testid="stMainBlockContainer"] {{
            width: 100% !important;
            max-width: 1280px !important;
            margin-left: auto !important;
            margin-right: auto !important;
            padding-top: calc(3.05rem + env(safe-area-inset-top, 0px)) !important;
            padding-bottom: calc(2.4rem + env(safe-area-inset-bottom, 0px)) !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            box-sizing: border-box !important;
        }}

        /* Compact translucent Streamlit top bar with iOS safe-area support */
        [data-testid="stHeader"] {{
            height: calc(2.75rem + env(safe-area-inset-top, 0px)) !important;
            min-height: calc(2.75rem + env(safe-area-inset-top, 0px)) !important;
            padding-top: env(safe-area-inset-top, 0px) !important;
            background: var(--background-color, #0e1117) !important;
            background: color-mix(in srgb, var(--background-color, #0e1117) 90%, transparent) !important;
            backdrop-filter: blur(14px) !important;
            -webkit-backdrop-filter: blur(14px) !important;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease !important;
        }}

        /* Always keep collapsed sidebar fully hidden so it never leaks into center screen on mobile/RTL */
        [data-testid="stSidebar"][aria-expanded="false"] {{
            visibility: hidden !important;
            pointer-events: none !important;
            overflow: hidden !important;
        }}

        /* Explicit non-wrapping LTR isolation for numbers, ranges, units, and English tokens in Hebrew */
        .av-ltr,
        span[dir="ltr"] {{
            direction: ltr !important;
            unicode-bidi: isolate !important;
            display: inline-block;
            white-space: nowrap;
        }}

        /* Sticky Header Slot: applied directly to the full-page VerticalBlock child via JS + CSS :has() */
        .av-sticky-header-slot,
        [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.st-key-av_sticky_header),
        [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-av_sticky_header) {{
            position: sticky !important;
            top: var(--av-st-header-h, 44px) !important;
            z-index: 95 !important;
            width: 100% !important;
            margin-left: auto !important;
            margin-right: auto !important;
            background: var(--background-color, #0e1117) !important;
            background: color-mix(in srgb, var(--background-color, #0e1117) 94%, transparent) !important;
            backdrop-filter: blur(14px) !important;
            -webkit-backdrop-filter: blur(14px) !important;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease !important;
        }}

        .st-key-av_sticky_header {{
            width: 100% !important;
            height: auto !important;
            margin: 0 auto !important;
            padding: 0.48rem 0.1rem 0.68rem 0.1rem !important;
            border-bottom: 1px solid var(--av-border) !important;
            box-sizing: border-box !important;
        }}
        .st-key-av_sticky_header [data-testid="stElementContainer"],
        .st-key-av_sticky_header [data-testid="stMarkdownContainer"],
        .st-key-av_sticky_header [data-testid="stColumn"] {{
            margin-top: 0 !important;
            margin-bottom: 0 !important;
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            min-height: 0 !important;
        }}
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"] {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 0.65rem !important;
            width: 100% !important;
        }}
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {{
            flex: 1 1 auto !important;
            min-width: 0 !important;
            width: auto !important;
        }}
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: fit-content !important;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-end !important;
        }}

        .av-title-block {{
            padding: 0.12rem 0 0.22rem 0 !important;
            margin: 0 !important;
        }}
        .av-title-block h1 {{
            margin: 0 !important;
            padding: 0 !important;
            font-size: clamp(1.0rem, 1.9vw, 1.5rem) !important;
            font-weight: 700 !important;
            line-height: 1.28 !important;
            letter-spacing: -0.015em !important;
            overflow-wrap: anywhere;
        }}

        .av-caption {{
            font-size: 0.84rem;
            line-height: 1.55;
            opacity: 0.8;
            margin: 0.35rem 0 0.55rem 0;
        }}

        /* Compact macOS-style language toggle in header corner & sidebar */
        .st-key-corner_flag_toggle {{
            width: auto !important;
        }}
        .st-key-corner_flag_toggle button {{
            width: auto !important;
            min-width: 4.45rem !important;
            min-height: 2.15rem !important;
            padding: 0.24rem 0.72rem !important;
            border-radius: 999px !important;
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
            border: 1px solid var(--av-border) !important;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08) !important;
        }}
        .st-key-av_sidebar_lang [data-testid="stHorizontalBlock"] {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 0.4rem !important;
        }}
        .st-key-av_sidebar_lang [data-testid="stColumn"] {{
            flex: 1 1 50% !important;
            min-width: 0 !important;
        }}
        .st-key-av_sidebar_lang button {{
            border-radius: 999px !important;
            min-height: 2.1rem !important;
            padding: 0.25rem 0.5rem !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
        }}

        /* Sticky Tabs Slot: applied to the direct child of [data-baseweb="tabs"] wrapping [role="tablist"] */
        .av-sticky-tabs-slot,
        .stTabs [data-baseweb="tabs"] > div:first-child {{
            position: sticky !important;
            top: var(--av-tabs-top, 106px) !important;
            z-index: 90 !important;
            width: 100% !important;
            background: var(--background-color, #0e1117) !important;
            background: color-mix(in srgb, var(--background-color, #0e1117) 94%, transparent) !important;
            backdrop-filter: blur(14px) !important;
            -webkit-backdrop-filter: blur(14px) !important;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease !important;
        }}

        .stTabs [role="tablist"] {{
            overflow-x: auto !important;
            overflow-y: hidden !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
            -ms-overflow-style: none !important;
            scroll-snap-type: x proximity !important;
            gap: 0.32rem !important;
            padding: 0.3rem 0.05rem !important;
            margin-bottom: 0.45rem !important;
            border-bottom: 1px solid var(--av-border) !important;
        }}
        .stTabs [role="tablist"]::-webkit-scrollbar {{
            display: none !important;
            width: 0 !important;
            height: 0 !important;
        }}
        .stTabs [role="tab"] {{
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            scroll-snap-align: start;
            border-radius: 10px !important;
            min-height: 2.4rem !important;
            padding: 0.38rem 0.72rem !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
        }}

        /* Clean iOS-inspired KPI cards */
        [data-testid="stMetric"] {{
            background: var(--av-surface) !important;
            border: 1px solid var(--av-border) !important;
            border-radius: 14px !important;
            padding: 0.72rem 0.88rem !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
            height: 100% !important;
            box-sizing: border-box !important;
        }}
        [data-testid="stMetricLabel"] p {{
            font-size: 0.82rem !important;
            line-height: 1.35 !important;
            white-space: normal !important;
            overflow-wrap: break-word !important;
            opacity: 0.84 !important;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.46rem !important;
            font-weight: 700 !important;
            line-height: 1.25 !important;
        }}
        [data-testid="stMetricDelta"] {{
            font-size: 0.8rem !important;
            line-height: 1.3 !important;
        }}

        /* Clean iOS-style status & biological decision cards */
        .av-status-banner {{
            border-radius: 14px;
            padding: 0.72rem 0.92rem;
            font-weight: 700;
            font-size: 0.94rem;
            margin-bottom: 0.65rem;
            border: 1px solid transparent;
        }}
        .av-status-ok {{
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(16, 185, 129, 0.35);
        }}
        .av-status-info {{
            background: rgba(56, 189, 248, 0.14);
            border-color: rgba(56, 189, 248, 0.35);
        }}
        .av-status-warning {{
            background: rgba(245, 158, 11, 0.15);
            border-color: rgba(245, 158, 11, 0.38);
        }}
        .av-status-critical {{
            background: rgba(239, 68, 68, 0.16);
            border-color: rgba(239, 68, 68, 0.42);
        }}
        .av-alert-list {{
            margin: 0 0 0.85rem 0;
            padding-inline-start: 1.15rem;
            font-size: 0.9rem;
            line-height: 1.58;
        }}
        .av-alert-list li {{
            margin-bottom: 0.32rem;
        }}
        .av-decision-card {{
            background: var(--av-surface);
            border: 1px solid var(--av-border);
            border-radius: 14px;
            padding: 0.78rem 0.92rem;
            margin-bottom: 0.65rem;
        }}
        .av-decision-kicker {{
            font-size: 0.78rem;
            font-weight: 600;
            opacity: 0.78;
            margin-bottom: 0.2rem;
        }}
        .av-decision-val {{
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }}
        .av-decision-reason {{
            font-size: 0.88rem;
            line-height: 1.55;
            opacity: 0.92;
        }}

        /* Chart card container & non-overlapping zoom action bar */
        [data-testid="stPlotlyChart"] {{
            background: var(--av-surface);
            border: 1px solid var(--av-border);
            border-radius: 16px;
            padding: 0.45rem 0.45rem 0.3rem 0.45rem;
            margin-bottom: 0.75rem;
            box-sizing: border-box;
        }}
        .av-chart-toolbar {{
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding: 0.05rem 0.25rem 0.25rem 0.25rem;
            direction: ltr;
        }}
        .av-zoom-trigger {{
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            padding: 0.28rem 0.68rem;
            border-radius: 999px;
            border: 1px solid var(--av-border);
            background: var(--av-surface-strong);
            color: inherit;
            font-size: 0.78rem;
            font-weight: 600;
            cursor: pointer;
            line-height: 1.2;
            -webkit-tap-highlight-color: transparent;
            transition: background 0.16s ease, transform 0.12s ease;
        }}
        .av-zoom-trigger:hover {{
            background: rgba(56, 189, 248, 0.18);
            border-color: rgba(56, 189, 248, 0.45);
        }}
        .av-zoom-trigger:active {{
            transform: scale(0.96);
        }}

        /* Full-screen pinch-to-zoom lightbox: sits strictly above Streamlit header (999990) & sidebar (999991) */
        body.av-zoom-open {{
            overflow: hidden !important;
        }}
        body.av-zoom-open [data-testid="stHeader"],
        body.av-zoom-open [data-testid="stSidebar"] {{
            visibility: hidden !important;
            pointer-events: none !important;
        }}
        .av-zoom-overlay {{
            position: fixed !important;
            inset: 0 !important;
            z-index: 2147483647 !important;
            display: flex;
            flex-direction: column;
            background: rgba(10, 14, 22, 0.96);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            color: #f8fafc;
            padding-top: env(safe-area-inset-top, 0px);
            padding-bottom: env(safe-area-inset-bottom, 0px);
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.18s ease;
        }}
        .av-zoom-overlay.av-open {{
            opacity: 1;
            pointer-events: auto;
        }}
        .av-zoom-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.7rem 0.95rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.24);
            flex-shrink: 0;
            direction: ltr;
            position: relative;
            z-index: 2;
        }}
        .av-zoom-title {{
            font-size: 0.9rem;
            font-weight: 600;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            flex: 1 1 auto;
            min-width: 0;
        }}
        .av-zoom-controls {{
            display: flex;
            align-items: center;
            gap: 0.35rem;
            flex-shrink: 0;
        }}
        .av-zbtn {{
            appearance: none;
            border: 1px solid rgba(148, 163, 184, 0.34);
            background: rgba(30, 41, 59, 0.92);
            color: #f8fafc;
            border-radius: 10px;
            min-width: 2.2rem;
            height: 2.2rem;
            padding: 0 0.62rem;
            font-size: 0.88rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            -webkit-tap-highlight-color: transparent;
        }}
        .av-zbtn:hover {{
            background: rgba(51, 65, 85, 0.95);
        }}
        .av-zbtn:active {{
            transform: scale(0.95);
        }}
        .av-zbtn-close {{
            background: rgba(239, 68, 68, 0.28);
            border-color: rgba(239, 68, 68, 0.55);
        }}
        .av-zoom-pct {{
            font-size: 0.82rem;
            font-weight: 600;
            min-width: 3.1rem;
            text-align: center;
            opacity: 0.9;
            direction: ltr;
        }}
        .av-zoom-viewport {{
            flex: 1 1 auto;
            position: relative;
            overflow: hidden;
            touch-action: none;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 0.75rem;
            user-select: none;
            -webkit-user-select: none;
        }}
        .av-zoom-stage {{
            position: relative;
            transform-origin: center center;
            will-change: transform;
            border-radius: 14px;
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
            overflow: hidden;
        }}
        .av-zoom-stage svg {{
            position: absolute;
            inset: 0;
            width: 100% !important;
            height: 100% !important;
            display: block;
            pointer-events: none;
        }}
        .av-zoom-hint {{
            text-align: center;
            font-size: 0.76rem;
            opacity: 0.74;
            padding: 0.45rem 0.75rem 0.65rem 0.75rem;
            flex-shrink: 0;
        }}

        /* iPad tuning (768px - 1024px): keep header + tabs sticky, balanced padding & zero tab clipping */
        @media (min-width: 768px) and (max-width: 1024px) {{
            [data-testid="stMainBlockContainer"] {{
                max-width: 980px !important;
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
            .stTabs [role="tablist"] {{
                gap: 0.22rem !important;
            }}
            .stTabs [role="tab"] {{
                font-size: 0.81rem !important;
                padding: 0.36rem 0.5rem !important;
                min-height: 2.25rem !important;
            }}
            [data-testid="stMetric"] {{
                padding: 0.62rem 0.72rem !important;
            }}
            [data-testid="stMetricValue"] {{
                font-size: 1.24rem !important;
            }}
            [data-testid="stMetricLabel"] p {{
                font-size: 0.75rem !important;
            }}
        }}

        /* Phone layout (<= 767px): V46 smart auto-hide header, 2-col KPI grid, crisp iOS spacing */
        @media (max-width: 767px) {{
            [data-testid="stMainBlockContainer"] {{
                max-width: 100% !important;
                padding-top: calc(2.85rem + env(safe-area-inset-top, 0px)) !important;
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-bottom: calc(2.5rem + env(safe-area-inset-bottom, 0px)) !important;
            }}
            [data-testid="stSidebar"][aria-expanded="false"] {{
                transform: translateX(-105%) !important;
                max-width: 0 !important;
                min-width: 0 !important;
            }}
            .st-key-av_sticky_header {{
                padding: 0.42rem 0.05rem 0.82rem 0.05rem !important;
            }}
            .av-title-block {{
                padding: 0.06rem 0 0.28rem 0 !important;
            }}
            .av-title-block h1 {{
                font-size: 0.98rem !important;
                line-height: 1.28 !important;
            }}
            h2, h3 {{
                font-size: 1.02rem !important;
                line-height: 1.35 !important;
            }}
            .st-key-corner_flag_toggle button {{
                min-width: 4.1rem !important;
                min-height: 2.05rem !important;
                padding: 0.22rem 0.6rem !important;
                font-size: 0.82rem !important;
            }}
            .stTabs [role="tab"] {{
                font-size: 0.84rem !important;
                padding: 0.38rem 0.64rem !important;
                min-height: 2.3rem !important;
            }}
            /* V46 smart auto-hide on phone scroll down (never active when sidebar or zoom is open) */
            html.av-header-hidden [data-testid="stHeader"] {{
                transform: translateY(-110%) !important;
                opacity: 0 !important;
                pointer-events: none !important;
            }}
            html.av-header-hidden .av-sticky-header-slot,
            html.av-header-hidden [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.st-key-av_sticky_header),
            html.av-header-hidden [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-av_sticky_header),
            html.av-header-hidden .av-sticky-tabs-slot,
            html.av-header-hidden .stTabs [data-baseweb="tabs"] > div:first-child {{
                transform: translateY(calc(-1 * var(--av-hide-dist, 185px))) !important;
                opacity: 0 !important;
                pointer-events: none !important;
            }}
            /* 2-column KPI grid on mobile with clean full-width span for odd last card */
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.55rem !important;
                width: 100% !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 0 !important;
                flex: unset !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]:last-child:nth-child(odd) {{
                grid-column: 1 / -1 !important;
            }}
            [data-testid="stMetric"] {{
                padding: 0.6rem 0.72rem !important;
                border-radius: 13px !important;
            }}
            [data-testid="stMetricLabel"] p {{
                font-size: 0.76rem !important;
            }}
            [data-testid="stMetricValue"] {{
                font-size: 1.24rem !important;
            }}
            [data-testid="stMetricDelta"] {{
                font-size: 0.74rem !important;
            }}
            [data-testid="stPlotlyChart"] {{
                padding: 0.35rem 0.25rem 0.2rem 0.25rem !important;
                border-radius: 14px !important;
            }}
            .js-plotly-plot .annotation-text {{
                font-size: 11px !important;
            }}
        }}

        {direction_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


PARENT_RUNTIME_JS = r"""
(function() {
  if (window.__avRuntimeInstalled) return;
  window.__avRuntimeInstalled = true;

  const win = window;
  const doc = document;
  const root = doc.documentElement;

  const state = {
    cfg: win.__AV_CFG || {
      rtl: false,
      zoomBtn: 'Zoom',
      zoomReset: 'Reset',
      zoomClose: 'Close',
      zoomHint: 'Pinch to zoom • Drag to pan • Double-tap to reset',
      zoomDefaultTitle: 'Chart View',
    },
    lastY: 0,
    scale: 1,
    tx: 0,
    ty: 0,
    lastTapTime: 0,
    pinchStartDist: 0,
    pinchStartScale: 1,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    dragOriginTx: 0,
    dragOriginTy: 0,
  };

  function ensureIosPwaMeta() {
    const head = doc.head;
    if (!head) return;

    const setMeta = (name, content) => {
      let el = head.querySelector('meta[name="' + name + '"]');
      if (!el) {
        el = doc.createElement('meta');
        el.setAttribute('name', name);
        head.appendChild(el);
      }
      el.setAttribute('content', content);
    };

    const bgColor = win.getComputedStyle(doc.body).backgroundColor || '#0e1117';
    setMeta('apple-mobile-web-app-capable', 'yes');
    setMeta('mobile-web-app-capable', 'yes');
    setMeta('apple-mobile-web-app-status-bar-style', 'black-translucent');
    setMeta('apple-mobile-web-app-title', 'AquaVoltaics');
    setMeta('theme-color', bgColor);

    let vp = head.querySelector('meta[name="viewport"]');
    if (vp) {
      const cur = vp.getAttribute('content') || 'width=device-width, initial-scale=1';
      if (!cur.includes('viewport-fit=cover')) {
        vp.setAttribute('content', cur + ', viewport-fit=cover');
      }
    } else {
      setMeta('viewport', 'width=device-width, initial-scale=1, viewport-fit=cover');
    }

    if (!head.querySelector('link[data-av-touch-icon="1"]')) {
      try {
        const c = doc.createElement('canvas');
        c.width = 180;
        c.height = 180;
        const ctx = c.getContext('2d');
        if (ctx) {
          const grad = ctx.createLinearGradient(0, 0, 180, 180);
          grad.addColorStop(0, '#0f172a');
          grad.addColorStop(0.55, '#0369a1');
          grad.addColorStop(1, '#0d9488');
          ctx.fillStyle = grad;
          ctx.fillRect(0, 0, 180, 180);

          ctx.beginPath();
          ctx.arc(130, 50, 24, 0, Math.PI * 2);
          ctx.fillStyle = '#fbbf24';
          ctx.fill();

          ctx.strokeStyle = 'rgba(224, 242, 254, 0.92)';
          ctx.lineWidth = 8;
          ctx.lineCap = 'round';
          [112, 134].forEach((y) => {
            ctx.beginPath();
            ctx.moveTo(28, y);
            ctx.bezierCurveTo(60, y - 16, 120, y + 16, 152, y);
            ctx.stroke();
          });

          ctx.fillStyle = '#f8fafc';
          ctx.beginPath();
          ctx.ellipse(82, 82, 30, 16, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.beginPath();
          ctx.moveTo(48, 82);
          ctx.lineTo(30, 68);
          ctx.lineTo(30, 96);
          ctx.closePath();
          ctx.fill();
          ctx.fillStyle = '#0369a1';
          ctx.beginPath();
          ctx.arc(98, 79, 3.2, 0, Math.PI * 2);
          ctx.fill();

          const link = doc.createElement('link');
          link.rel = 'apple-touch-icon';
          link.sizes = '180x180';
          link.setAttribute('data-av-touch-icon', '1');
          link.href = c.toDataURL('image/png');
          head.appendChild(link);
        }
      } catch (e) {}
    }
  }

  function isSidebarOpen() {
    const sb = doc.querySelector('[data-testid="stSidebar"]');
    return !!(sb && sb.getAttribute('aria-expanded') === 'true');
  }

  function isZoomOpen() {
    return doc.body.classList.contains('av-zoom-open');
  }

  function ensureStickyAncestorsClear(el) {
    let cur = el ? el.parentElement : null;
    while (cur && cur !== doc.body && cur !== doc.documentElement) {
      if (cur.matches && (cur.matches('[data-testid="stMain"]') || cur.matches('[data-testid="stAppViewContainer"]'))) {
        break;
      }
      const cs = win.getComputedStyle(cur);
      if (cs.overflowX !== 'visible' || cs.overflowY !== 'visible') {
        cur.style.setProperty('overflow', 'visible', 'important');
        cur.style.setProperty('overflow-x', 'visible', 'important');
        cur.style.setProperty('overflow-y', 'visible', 'important');
      }
      if (cs.contain && cs.contain !== 'none') {
        cur.style.setProperty('contain', 'none', 'important');
      }
      cur = cur.parentElement;
    }
  }

  function syncStickySlotsAndOffsets() {
    root.setAttribute('data-av-lang', state.cfg.rtl ? 'he' : 'en');

    const mainBlock = doc.querySelector('[data-testid="stMainBlockContainer"]');
    const mainVBlock = mainBlock ? mainBlock.querySelector(':scope > [data-testid="stVerticalBlock"]') : null;
    const headerInner = doc.querySelector('.st-key-av_sticky_header');

    let headerSlot = null;
    if (headerInner && mainVBlock) {
      let node = headerInner;
      while (node && node.parentElement && node.parentElement !== mainVBlock) {
        node = node.parentElement;
      }
      if (node && node.parentElement === mainVBlock) {
        headerSlot = node;
        if (!headerSlot.classList.contains('av-sticky-header-slot')) {
          headerSlot.classList.add('av-sticky-header-slot');
        }
        ensureStickyAncestorsClear(headerSlot);
      }
    }

    let tabsSlot = null;
    const tabList = doc.querySelector('.stTabs [role="tablist"], [data-testid="stTabs"] [role="tablist"]');
    if (tabList) {
      let tabsRoot = tabList.parentElement;
      while (tabsRoot && tabsRoot !== doc.body && !tabsRoot.querySelector('[role="tabpanel"]')) {
        tabsRoot = tabsRoot.parentElement;
      }
      if (tabsRoot && tabsRoot !== doc.body) {
        let node = tabList;
        while (node && node.parentElement && node.parentElement !== tabsRoot) {
          node = node.parentElement;
        }
        if (node && node.parentElement === tabsRoot) {
          tabsSlot = node;
          if (!tabsSlot.classList.contains('av-sticky-tabs-slot')) {
            tabsSlot.classList.add('av-sticky-tabs-slot');
          }
          ensureStickyAncestorsClear(tabsSlot);
        }
      }
    }

    const stHeader = doc.querySelector('[data-testid="stHeader"]');
    const stH = stHeader ? Math.round(stHeader.getBoundingClientRect().height) : 44;
    const topEl = headerSlot || headerInner;
    const topH = topEl ? Math.round(topEl.getBoundingClientRect().height) : 56;
    const tabEl = tabsSlot || tabList;
    const tabH = tabEl ? Math.round(tabEl.getBoundingClientRect().height) : 46;

    root.style.setProperty('--av-st-header-h', stH + 'px');
    root.style.setProperty('--av-tabs-top', (stH + topH) + 'px');
    root.style.setProperty('--av-hide-dist', (stH + topH + tabH + 28) + 'px');

    if (win.innerWidth >= 768 || isSidebarOpen() || isZoomOpen()) {
      root.classList.remove('av-header-hidden');
    }
  }

  function onScrollEvent(ev) {
    const target = ev ? ev.target : null;
    if (target && target !== win && target !== doc && target !== doc.documentElement && target !== doc.body) {
      if (target.closest && (target.closest('[role="tablist"]') || target.closest('[data-testid="stSidebar"]') || target.closest('#av-zoom-overlay'))) {
        return;
      }
    }

    const mainEl = doc.querySelector('[data-testid="stMain"]');
    const appEl = doc.querySelector('[data-testid="stAppViewContainer"]');
    const y = Math.max(
      win.scrollY || 0,
      doc.documentElement.scrollTop || 0,
      doc.body.scrollTop || 0,
      mainEl ? mainEl.scrollTop : 0,
      appEl ? appEl.scrollTop : 0,
      (target && typeof target.scrollTop === 'number') ? target.scrollTop : 0
    );

    if (win.innerWidth >= 768 || isSidebarOpen() || isZoomOpen()) {
      root.classList.remove('av-header-hidden');
      state.lastY = y;
      return;
    }

    const delta = y - state.lastY;
    if (y <= 24) {
      root.classList.remove('av-header-hidden');
    } else if (y > 48 && delta > 6) {
      root.classList.add('av-header-hidden');
    } else if (delta < -4) {
      root.classList.remove('av-header-hidden');
    }
    state.lastY = y;
  }

  /* Capture-phase scroll catches EVERY vertical scroll container across Streamlit reruns */
  doc.addEventListener('scroll', onScrollEvent, { capture: true, passive: true });
  win.addEventListener('scroll', onScrollEvent, { passive: true });

  /* Full-screen Pinch-to-Zoom Lightbox */
  let overlay = doc.getElementById('av-zoom-overlay');
  if (!overlay) {
    overlay = doc.createElement('div');
    overlay.id = 'av-zoom-overlay';
    overlay.className = 'av-zoom-overlay';
    overlay.innerHTML =
      '<div class="av-zoom-bar">' +
        '<div class="av-zoom-title" id="av-zoom-title"></div>' +
        '<div class="av-zoom-controls">' +
          '<button type="button" class="av-zbtn" id="av-z-out" aria-label="Zoom out">−</button>' +
          '<span class="av-zoom-pct" id="av-z-pct" dir="ltr">100%</span>' +
          '<button type="button" class="av-zbtn" id="av-z-in" aria-label="Zoom in">+</button>' +
          '<button type="button" class="av-zbtn" id="av-z-reset"></button>' +
          '<button type="button" class="av-zbtn av-zbtn-close" id="av-z-close" aria-label="Close">✕</button>' +
        '</div>' +
      '</div>' +
      '<div class="av-zoom-viewport" id="av-zoom-viewport">' +
        '<div class="av-zoom-stage" id="av-zoom-stage"></div>' +
      '</div>' +
      '<div class="av-zoom-hint" id="av-zoom-hint"></div>';
    doc.body.appendChild(overlay);
  }

  const stageEl = doc.getElementById('av-zoom-stage');
  const vpEl = doc.getElementById('av-zoom-viewport');
  const pctEl = doc.getElementById('av-z-pct');
  const titleEl = doc.getElementById('av-zoom-title');
  const resetBtn = doc.getElementById('av-z-reset');
  const hintEl = doc.getElementById('av-zoom-hint');

  function clampPan() {
    if (state.scale <= 1.01) {
      state.tx = 0;
      state.ty = 0;
      return;
    }
    const sw = stageEl.offsetWidth || 320;
    const sh = stageEl.offsetHeight || 240;
    const maxX = Math.max(80, (sw * (state.scale - 1)) / 2 + 40);
    const maxY = Math.max(80, (sh * (state.scale - 1)) / 2 + 40);
    state.tx = Math.max(-maxX, Math.min(maxX, state.tx));
    state.ty = Math.max(-maxY, Math.min(maxY, state.ty));
  }

  function applyZoomTransform(animate) {
    clampPan();
    stageEl.style.transition = animate ? 'transform 0.18s cubic-bezier(0.22, 1, 0.36, 1)' : 'none';
    stageEl.style.transform =
      'translate3d(' + state.tx.toFixed(1) + 'px,' + state.ty.toFixed(1) + 'px,0) scale(' + state.scale.toFixed(3) + ')';
    pctEl.textContent = Math.round(state.scale * 100) + '%';
  }

  function resetZoom(animate) {
    state.scale = 1;
    state.tx = 0;
    state.ty = 0;
    applyZoomTransform(animate !== false);
  }

  function setScale(nextScale, animate) {
    state.scale = Math.max(1, Math.min(4.5, nextScale));
    applyZoomTransform(animate !== false);
  }

  function closeZoom() {
    overlay.classList.remove('av-open');
    doc.body.classList.remove('av-zoom-open');
    stageEl.innerHTML = '';
    resetZoom(false);
  }

  function openZoomForChart(chartHost) {
    const svgs = Array.from(chartHost.querySelectorAll('.plot-container svg.main-svg'));
    if (!svgs.length) return;

    const refRect = svgs[0].getBoundingClientRect();
    const natW = Math.max(refRect.width || 600, 260);
    const natH = Math.max(refRect.height || 380, 200);

    const availW = Math.max(win.innerWidth - 28, 260);
    const availH = Math.max(win.innerHeight - 140, 220);
    const fit = Math.min(availW / natW, availH / natH, 1.35);

    stageEl.innerHTML = '';
    stageEl.style.width = Math.round(natW * fit) + 'px';
    stageEl.style.height = Math.round(natH * fit) + 'px';

    const themeBg = win.getComputedStyle(doc.body).backgroundColor || '#0e1117';
    stageEl.style.background = themeBg;

    svgs.forEach((origSvg) => {
      const clone = origSvg.cloneNode(true);
      if (!clone.getAttribute('viewBox')) {
        const w = origSvg.getAttribute('width') || natW;
        const h = origSvg.getAttribute('height') || natH;
        clone.setAttribute('viewBox', '0 0 ' + parseFloat(w) + ' ' + parseFloat(h));
      }
      clone.removeAttribute('width');
      clone.removeAttribute('height');
      clone.style.background = 'transparent';
      stageEl.appendChild(clone);
    });

    const ann = chartHost.querySelector('.annotation-text');
    titleEl.textContent = (ann && ann.textContent && ann.textContent.trim())
      ? ann.textContent.trim()
      : state.cfg.zoomDefaultTitle;
    titleEl.style.direction = state.cfg.rtl ? 'rtl' : 'ltr';
    titleEl.style.textAlign = state.cfg.rtl ? 'right' : 'left';
    resetBtn.textContent = state.cfg.zoomReset;
    hintEl.textContent = state.cfg.zoomHint;

    root.classList.remove('av-header-hidden');
    doc.body.classList.add('av-zoom-open');
    resetZoom(false);
    overlay.classList.add('av-open');
  }

  doc.getElementById('av-z-in').addEventListener('click', (e) => { e.stopPropagation(); setScale(state.scale + 0.4, true); });
  doc.getElementById('av-z-out').addEventListener('click', (e) => { e.stopPropagation(); setScale(state.scale - 0.4, true); });
  doc.getElementById('av-z-reset').addEventListener('click', (e) => { e.stopPropagation(); resetZoom(true); });
  doc.getElementById('av-z-close').addEventListener('click', (e) => { e.stopPropagation(); closeZoom(); });

  win.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isZoomOpen()) closeZoom();
  });

  vpEl.addEventListener('touchstart', (e) => {
    if (e.touches.length === 2) {
      e.preventDefault();
      state.dragging = false;
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      state.pinchStartDist = Math.hypot(dx, dy) || 1;
      state.pinchStartScale = state.scale;
    } else if (e.touches.length === 1) {
      const now = Date.now();
      if (now - state.lastTapTime < 290) {
        e.preventDefault();
        state.lastTapTime = 0;
        if (state.scale > 1.05) resetZoom(true);
        else setScale(2.0, true);
        return;
      }
      state.lastTapTime = now;
      if (state.scale > 1.02) {
        state.dragging = true;
        state.dragStartX = e.touches[0].clientX;
        state.dragStartY = e.touches[0].clientY;
        state.dragOriginTx = state.tx;
        state.dragOriginTy = state.ty;
      }
    }
  }, { passive: false });

  vpEl.addEventListener('touchmove', (e) => {
    if (e.touches.length === 2) {
      e.preventDefault();
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      const dist = Math.hypot(dx, dy) || 1;
      setScale(state.pinchStartScale * (dist / state.pinchStartDist), false);
    } else if (e.touches.length === 1 && state.dragging && state.scale > 1.02) {
      e.preventDefault();
      state.tx = state.dragOriginTx + (e.touches[0].clientX - state.dragStartX);
      state.ty = state.dragOriginTy + (e.touches[0].clientY - state.dragStartY);
      applyZoomTransform(false);
    }
  }, { passive: false });

  vpEl.addEventListener('touchend', (e) => {
    if (e.touches.length < 2) state.pinchStartDist = 0;
    if (e.touches.length === 0) state.dragging = false;
  });

  vpEl.addEventListener('wheel', (e) => {
    if (!isZoomOpen()) return;
    e.preventDefault();
    setScale(state.scale + (e.deltaY < 0 ? 0.25 : -0.25), false);
  }, { passive: false });

  vpEl.addEventListener('dblclick', () => {
    if (state.scale > 1.05) resetZoom(true);
    else setScale(2.0, true);
  });

  vpEl.addEventListener('mousedown', (e) => {
    if (state.scale <= 1.02) return;
    state.dragging = true;
    state.dragStartX = e.clientX;
    state.dragStartY = e.clientY;
    state.dragOriginTx = state.tx;
    state.dragOriginTy = state.ty;
  });

  win.addEventListener('mousemove', (e) => {
    if (!state.dragging || !isZoomOpen()) return;
    state.tx = state.dragOriginTx + (e.clientX - state.dragStartX);
    state.ty = state.dragOriginTy + (e.clientY - state.dragStartY);
    applyZoomTransform(false);
  });

  win.addEventListener('mouseup', () => {
    state.dragging = false;
  });

  function enhanceCharts() {
    const charts = doc.querySelectorAll('[data-testid="stPlotlyChart"]');
    charts.forEach((chartHost) => {
      let bar = chartHost.querySelector(':scope > .av-chart-toolbar');
      if (!bar) {
        bar = doc.createElement('div');
        bar.className = 'av-chart-toolbar';
        const btn = doc.createElement('button');
        btn.type = 'button';
        btn.className = 'av-zoom-trigger';
        btn.addEventListener('click', (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          openZoomForChart(chartHost);
        });
        bar.appendChild(btn);
        chartHost.insertBefore(bar, chartHost.firstChild);
      }
      const btn = bar.querySelector('.av-zoom-trigger');
      if (btn) {
        const expected = '🔍 ' + state.cfg.zoomBtn;
        if (btn.textContent !== expected) btn.textContent = expected;
      }
    });
  }

  let rafScheduled = false;
  function scheduleSync() {
    if (rafScheduled) return;
    rafScheduled = true;
    win.requestAnimationFrame(() => {
      rafScheduled = false;
      syncStickySlotsAndOffsets();
      enhanceCharts();
    });
  }

  const mo = new MutationObserver(() => scheduleSync());
  mo.observe(doc.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['aria-expanded', 'aria-selected'],
  });

  win.addEventListener('resize', scheduleSync, { passive: true });
  doc.addEventListener('click', (e) => {
    if (e.target && e.target.closest && e.target.closest('[role="tab"]')) {
      setTimeout(scheduleSync, 60);
      setTimeout(scheduleSync, 280);
    }
  }, true);

  win.__avUiSync = function(nextCfg) {
    if (nextCfg) state.cfg = nextCfg;
    ensureIosPwaMeta();
    resetBtn.textContent = state.cfg.zoomReset;
    hintEl.textContent = state.cfg.zoomHint;
    scheduleSync();
    setTimeout(scheduleSync, 200);
    setTimeout(scheduleSync, 600);
  };

  win.__avUiSync(state.cfg);
})();
"""


def inject_ui_runtime(labels: dict[str, str], rtl_mode: bool) -> None:
    """Install permanent parent-window runtime (immune to Streamlit iframe teardown on reruns)."""
    cfg_json = json.dumps(
        {
            "rtl": rtl_mode,
            "zoomBtn": labels["zoom_btn"],
            "zoomReset": labels["zoom_reset"],
            "zoomClose": labels["zoom_close"],
            "zoomHint": labels["zoom_hint"],
            "zoomDefaultTitle": labels["zoom_default_title"],
        },
        ensure_ascii=False,
    )
    runtime_json = json.dumps(PARENT_RUNTIME_JS)
    components.html(
        f"""
        <script>
        (function() {{
          const win = window.parent;
          const doc = win.document;
          const cfg = {cfg_json};
          win.__AV_CFG = cfg;
          if (!doc.getElementById('av-ui-runtime-script')) {{
            const s = doc.createElement('script');
            s.id = 'av-ui-runtime-script';
            s.textContent = {runtime_json};
            doc.head.appendChild(s);
          }} else if (typeof win.__avUiSync === 'function') {{
            win.__avUiSync(cfg);
          }}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


inject_global_styles(is_he)
inject_ui_runtime(T, is_he)

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": False}


def style_fig(fig: go.Figure, height: int = 440, show_legend: bool = True) -> go.Figure:
    """Apply clean touch-friendly Plotly styling with zero modebar clutter and mobile-safe spacing."""
    bottom_margin = 62 if show_legend else 26
    layout_kwargs = dict(
        height=height,
        margin=dict(l=8, r=10, t=38, b=bottom_margin),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=11.5),
        dragmode=False,
        hovermode="x unified",
        showlegend=show_legend,
    )
    if show_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.14,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_annotations(font_size=12)
    fig.update_xaxes(fixedrange=True, automargin=True)
    fig.update_yaxes(fixedrange=True, automargin=True)
    return fig


def render_sticky_header(title_text: str) -> None:
    """Render the sticky centered top bar with title and compact macOS-style language toggle."""
    with st.container(key="av_sticky_header"):
        h_main, h_flag = st.columns([11, 1.5], vertical_alignment="center")
        with h_main:
            st.markdown(
                f'<div class="av-title-block"><h1>{bidi_html(title_text)}</h1></div>',
                unsafe_allow_html=True,
            )
        with h_flag:
            next_label = "🇮🇱 עב" if lang == "en" else "🇺🇸 EN"
            if st.button(next_label, key="corner_flag_toggle", help="Switch Language / החלף שפה"):
                st.session_state["lang"] = "he" if lang == "en" else "en"
                st.rerun()


def render_decisions_panel(status: dict, decision: dict, sev_display: str) -> None:
    """Render biological alerts and controller cards with explicit <span dir='ltr'> bidi isolation."""
    st.subheader(T["decisions_title"])
    sev_class = {
        "OK": "av-status-ok",
        "INFO": "av-status-info",
        "WARNING": "av-status-warning",
        "CRITICAL": "av-status-critical",
    }.get(status["severity"], "av-status-info")

    st.markdown(
        f'<div class="av-status-banner {sev_class}">'
        f'{html_lib.escape(T["status_label"])}: {html_lib.escape(sev_display)}'
        f"</div>",
        unsafe_allow_html=True,
    )

    alert_items = "".join(f"<li>{bidi_html(alert)}</li>" for alert in status["alerts"])
    st.markdown(f'<ul class="av-alert-list">{alert_items}</ul>', unsafe_allow_html=True)

    feed_val = ltr(f"{decision['recommended_daily_feed_kg']:.2f}")
    feed_pct = ltr(f"({decision['feed_multiplier_pct']}%)")
    st.markdown(
        f"""
        <div class="av-decision-card">
            <div class="av-decision-kicker">{html_lib.escape(T["feed_ctrl"])}</div>
            <div class="av-decision-val">{bidi_html(feed_val)} {html_lib.escape(T["unit_kg_day"])} {bidi_html(feed_pct)}</div>
            <div class="av-decision-reason">{bidi_html(decision["feed_reason"])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    recirc_val = ltr(f"{decision['recommended_recirc_m3_hr']:.1f}")
    recirc_pct = ltr(f"({decision['recirc_multiplier_pct']}%)")
    st.markdown(
        f"""
        <div class="av-decision-card">
            <div class="av-decision-kicker">{html_lib.escape(T["recirc_ctrl"])}</div>
            <div class="av-decision-val">{bidi_html(recirc_val)} {html_lib.escape(T["unit_m3_hr"])} {bidi_html(recirc_pct)}</div>
            <div class="av-decision-reason">{bidi_html(decision["recirc_reason"])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
    render_sticky_header(T["csv_title"])
    if uploaded is None:
        st.markdown(
            f'<div class="av-decision-card"><div class="av-decision-reason">{bidi_html(T["csv_info"])}</div></div>',
            unsafe_allow_html=True,
        )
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
    csv_do_sat = ltr(f"{latest['do_pct_sat']:.0f}%")
    csv_nh3 = ltr(f"NH₃: {latest['nh3_mg_l']:.3f} mg/L")
    c1.metric(T["kpi_do"], f"{latest['do_mg_l']:.2f} mg/L", f"{csv_do_sat} {T['sat']}")
    c2.metric(T["kpi_temp"], f"{latest['temp_c']:.1f}°C")
    c3.metric(T["kpi_tan"], f"{latest['tan_mg_l']:.2f} mg/L", csv_nh3)
    c4.metric(T["feed_ctrl"], f"{decision['recommended_daily_feed_kg']:.1f} {T['unit_kg_day']}", sev_display)

    st.subheader(T["csv_chart_title"])
    fig_csv = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(ltr("DO & TAN (mg/L)"), ltr("NH₃ (mg/L)")),
    )
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["do_mg_l"], name="DO (mg/L)", line=dict(color="#38bdf8", width=2.3)), row=1, col=1)
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#34d399", width=2.2)), row=1, col=1)
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["nh3_mg_l"], name="NH₃ (mg/L)", line=dict(color="#ef4444", width=2.2)), row=2, col=1)
    fig_csv.add_hline(y=thresholds.nh3_critical_mg_l, line_dash="dash", line_color="#ef4444", row=2, col=1)
    st.plotly_chart(style_fig(fig_csv, 430), use_container_width=True, config=PLOTLY_CONFIG)
    render_decisions_panel(status, decision, sev_display)
    st.stop()

# MODE 0 (Hybrid Live Weather) or MODE 2 (Offline Synthetic)
days = st.sidebar.slider(T["days"], 30, 90, 60, step=15)
inject_events = st.sidebar.checkbox(T["inject"], value=True)
use_real_weather = mode_idx == 0

cfg, raw, feat, labeled, anomaly_res, ew_hypoxia, ew_tan, unshaded_feat, used_live = run_simulated_pipeline(
    days, shading_pct, salinity_ppt, float(mullet_kg), float(prawn_kg), inject_events, use_real_weather
)

weather_label = T["weather_live"] if used_live else T["weather_offline"]
render_sticky_header(T["title"])
st.markdown(
    f'<div class="av-caption">'
    f'{html_lib.escape(T["caption_prefix"])}: <strong>{bidi_html(weather_label)}</strong> • {bidi_html(T["caption_chem"])}'
    f"</div>",
    unsafe_allow_html=True,
)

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
    do_sat_txt = ltr(f"{current_row['do_pct_sat']:.0f}%")
    shade_txt = ltr(f"{shading_pct}%")
    nh3_txt = ltr(f"NH₃: {current_row['nh3_mg_l']:.3f}")
    pv_now_txt = ltr(f"{current_row['pv_power_kw']:.1f} kW")
    c1.metric(
        T["kpi_do"],
        f"{current_row['do_mg_l']:.2f} mg/L",
        f"{do_sat_txt} {T['sat']}",
    )
    c2.metric(
        T["kpi_temp"],
        f"{current_row['temp_c']:.1f}°C",
        f"{T['shade_short']}: {shade_txt}",
    )
    c3.metric(
        T["kpi_tan"],
        f"{current_row['tan_mg_l']:.2f} mg/L",
        nh3_txt,
    )
    c4.metric(
        T["kpi_risk"],
        f"{current_risk * 100:.1f}%",
        sev_display,
    )
    c5.metric(
        T["kpi_pv"],
        f"{avg_daily_kwh:.0f} kWh/d",
        f"{T['now']}: {pv_now_txt}",
    )

    col_left, col_right = st.columns([2, 1])
    with col_left:
        window_start = max(0, hour_idx - 72)
        window_df = merged_tail.iloc[window_start : hour_idx + 1]
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.14,
            subplot_titles=(T["chart_do_temp"], T["chart_tan_kpi"]),
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        )
        fig.add_trace(
            go.Scatter(x=window_df["timestamp"], y=window_df["do_mg_l"], name="DO (mg/L)", line=dict(color="#38bdf8", width=2.4)),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.add_hline(y=thresholds.do_critical_mg_l, line_dash="dash", line_color="#ef4444", row=1, col=1)
        fig.add_trace(
            go.Scatter(x=window_df["timestamp"], y=window_df["temp_c"], name="Temp (°C)", line=dict(color="#fb923c", width=1.8, dash="dot")),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(x=window_df["timestamp"], y=window_df["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#34d399", width=2.2)),
            row=2,
            col=1,
        )
        fig.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="#ef4444", row=2, col=1)
        st.plotly_chart(style_fig(fig, 440), use_container_width=True, config=PLOTLY_CONFIG)

    with col_right:
        render_decisions_panel(status, decision, sev_display)

with tab2:
    shade_paren = ltr(f"({shading_pct}%)")
    st.subheader(f"{T['solar_sub']} {shade_paren}")
    sample_n = min(14 * 24, len(feat))
    shaded_sample = feat.iloc[:sample_n]
    unshaded_sample = unshaded_feat.iloc[:sample_n]

    peak_temp_drop = unshaded_sample["temp_c"].max() - shaded_sample["temp_c"].max()
    ph_swing_reduction = max(0.0, (1.0 - shaded_sample["ph"].std() / max(unshaded_sample["ph"].std(), 1e-6)) * 100)
    avg_daily_kwh = float(shaded_sample["pv_power_kw"].sum() / max(len(shaded_sample) / 24.0, 1.0))

    m1, m2, m3 = st.columns(3)
    pv_peak_txt = ltr(f"{shaded_sample['pv_power_kw'].max():.1f} kW")
    m1.metric(T["peak_cool"], f"-{peak_temp_drop:.1f}°C", T["vs_open"])
    m2.metric(T["ph_swing"], f"{ph_swing_reduction:.0f}%", T["suppressed"])
    m3.metric(
        T["pv_yield"],
        f"{avg_daily_kwh:.0f} kWh/d",
        f"{T['peak']} {pv_peak_txt}",
    )

    fig_shade = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(T["chart_temp_cmp"], T["chart_pv_kw"]),
    )
    fig_shade.add_trace(
        go.Scatter(
            x=unshaded_sample["timestamp"],
            y=unshaded_sample["temp_c"],
            name=T["trace_open_pond"],
            line=dict(color="#ef4444", dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig_shade.add_trace(
        go.Scatter(
            x=shaded_sample["timestamp"],
            y=shaded_sample["temp_c"],
            name=f"{T['trace_shaded_pond']} {shade_paren}",
            line=dict(color="#38bdf8", width=2.4),
        ),
        row=1,
        col=1,
    )
    fig_shade.add_trace(
        go.Scatter(
            x=shaded_sample["timestamp"],
            y=shaded_sample["pv_power_kw"],
            name=T["trace_pv_kw"],
            fill="tozeroy",
            line=dict(color="#f59e0b"),
        ),
        row=2,
        col=1,
    )
    st.plotly_chart(style_fig(fig_shade, 450), use_container_width=True, config=PLOTLY_CONFIG)

with tab3:
    st.subheader(T["ai_sub"])
    em = ew_hypoxia["metrics"]
    tm = ew_tan["metrics"]
    am = anomaly_res["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    hyp_rec_txt = ltr(f"{em['holdout_recall'] * 100:.0f}%")
    hyp_prec_txt = ltr(f"{em['holdout_precision'] * 100:.0f}%")
    tan_rec_txt = ltr(f"{tm['holdout_recall'] * 100:.0f}%")
    iso_flag_txt = ltr(f"{am.get('flagged_pct', 0):.1f}%")
    k1.metric(T["hyp_pr"], f"{em['holdout_pr_auc']:.3f}", f"{T['recall_lbl']}: {hyp_rec_txt}")
    k2.metric(T["hyp_roc"], f"{em['holdout_roc_auc']:.3f}", f"{T['precision_lbl']}: {hyp_prec_txt}")
    k3.metric(T["tan_pr"], f"{tm['holdout_pr_auc']:.3f}", f"{T['recall_lbl']}: {tan_rec_txt}")
    k4.metric(T["iso_kpi"], f"{am.get('test_recall', 0) * 100:.0f}%", f"{T['flagged_lbl']}: {iso_flag_txt}")

    tp = ew_hypoxia["test_predictions"]
    fig_ml = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(T["chart_ai_do"], T["chart_ai_prob"]),
    )
    fig_ml.add_trace(
        go.Scatter(x=tp["timestamp"], y=tp["do_mg_l"], name=T["trace_actual_do"], line=dict(color="#38bdf8", width=2.2)),
        row=1,
        col=1,
    )
    fig_ml.add_hline(y=4.3, line_dash="dash", line_color="#ef4444", row=1, col=1)
    fig_ml.add_trace(
        go.Scatter(
            x=tp["timestamp"],
            y=tp["predicted_risk_prob"],
            name=T["trace_hypoxia_prob"],
            fill="tozeroy",
            line=dict(color="#ef4444"),
        ),
        row=2,
        col=1,
    )
    st.plotly_chart(style_fig(fig_ml, 440), use_container_width=True, config=PLOTLY_CONFIG)

    st.subheader(T["feat_imp_title"])
    top_imp = ew_hypoxia["feature_importances"].head(8).iloc[::-1]
    fig_imp = go.Figure(go.Bar(x=top_imp["importance"], y=top_imp["feature"], orientation="h", marker_color="#14b8a6"))
    st.plotly_chart(style_fig(fig_imp, 300, show_legend=False), use_container_width=True, config=PLOTLY_CONFIG)

with tab4:
    st.subheader(T["n_sub"])
    fig_n = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(T["chart_n_top"], T["chart_n_bot"]),
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    )
    fig_n.add_trace(
        go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#ef4444", width=2.2)),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig_n.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="#ef4444", row=1, col=1)
    fig_n.add_trace(
        go.Scatter(x=feat["timestamp"], y=feat["nitrate_mg_l"], name="NO₃ (mg/L)", line=dict(color="#34d399", width=2.2)),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig_n.add_trace(
        go.Scatter(x=feat["timestamp"], y=feat["no3_to_tan_ratio"], name="NO₃ / TAN", line=dict(color="#a78bfa", width=2.2)),
        row=2,
        col=1,
    )
    st.plotly_chart(style_fig(fig_n, 450), use_container_width=True, config=PLOTLY_CONFIG)
