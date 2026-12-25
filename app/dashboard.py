"""Interactive Bilingual (EN/HE) Streamlit Control Center for AquaVoltaics Hybrid Multi-Loop RAS DSS."""

from __future__ import annotations

import html as html_lib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SAMPLE_CSV_PATH = ROOT_DIR / "data" / "sample_real_pond.csv"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aquavoltaics.climate_solar import estimate_solar_pv_power_kw, fetch_open_meteo_hourly
from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)
from aquavoltaics.features import create_early_warning_targets, engineer_features
from aquavoltaics.models import train_anomaly_detector, train_early_warning_model
from aquavoltaics.real_data_loader import inject_stress_test_event, load_real_pond_csv
from aquavoltaics.simulator import simulate_multiloop_pond
from aquavoltaics.water_chemistry import (
    dissolved_oxygen_saturation,
    do_percent_saturation,
    unionized_ammonia_mg_l,
)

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
        "scenario_kicker": "Live Event Simulation (Trigger Real Event)",
        "scenarios": {
            "baseline": "Live Baseline",
            "heatwave_44c": "🔥 44°C Arava Heatwave",
            "night_hypoxia_0300": "🌙 03:00 AM Oxygen Crash",
            "biofilter_fault": "🧪 Biofilter Fault (TAN Spike)",
        },
        "twin_title": "Multi-Loop Farm Digital Twin (Live State)",
        "twin_solar_title": "Solar PV Canopy",
        "twin_solar_shade": "Shading",
        "twin_solar_cooling": "Cooling vs. Open Pond",
        "twin_solar_flow": "Shading & Thermal Shield",
        "twin_pond_title": "Mullet & Macrobrachium Pond",
        "twin_biomass_mullet": "Mullet",
        "twin_biomass_prawn": "Prawns",
        "twin_feeder_title": "Auto-Feeder",
        "twin_feeder_halted": "HALTED",
        "twin_feeder_throttled": "THROTTLED",
        "twin_feeder_active": "ACTIVE",
        "twin_feeder_flow": "Feed Dosing",
        "twin_feeder_stopped": "Feed Paused",
        "twin_bio_title": "Biofilter & Aquaponics Loop",
        "twin_bio_ratio": "Filter Health (NO₃ / TAN)",
        "twin_bio_nitrate": "Nitrate NO₃",
        "twin_bio_nominal": "Nominal Flow",
        "twin_bio_boost": "Boosted Recirculation",
        "twin_bio_max": "Max Stripping Boost",
        "twin_bio_flow_lbl": "TAN → Biofilter / Clean Return",
        "wa_header": "AquaVoltaics Sentinel · 6h Early Warning",
        "wa_badge": "WhatsApp Alert Simulation",
        "wa_lead": "Sent 6h ahead of critical threshold",
        "wa_sev_critical": "🚨 CRITICAL FIELD ALERT",
        "wa_sev_warning": "⚠️ PREVENTIVE FIELD WARNING",
        "wa_actions_title": "Immediate Field Actions:",
        "wa_act_halt_feed": "Halt auto-feeder immediately (0% ration) — preventing {saved} kg waste & ammonia spike.",
        "wa_act_reduce_feed": "Cut auto-feeder ration to {pct} ({feed} kg/day) — saving {saved} kg during stress.",
        "wa_act_keep_feed": "Maintain reduced monitoring on feeding ({feed} kg/day, {pct}).",
        "wa_act_recirc_boost": "Boost Multi-Loop recirculation to {pct} ({flow} m³/hr) to strip TAN through biofilter & aquaponics.",
        "wa_act_recirc_nom": "Keep Multi-Loop recirculation at {flow} m³/hr ({pct}) and inspect loop valves.",
        "wa_act_aeration": "Activate backup paddlewheel aerators / emergency O₂ diffusers immediately (6h hypoxia risk: {risk}).",
        "wa_act_thermal": "Confirm solar canopy shading ({shade}) and increase deep-water mixing to curb heat stress.",
        "wa_act_biofilter": "Inspect aerobic biofilter blowers and divert peak nitrogen load to aquaponic plant beds.",
        "impact_title": "Operational & Economic Impact (With DSS vs. Without DSS)",
        "impact_pv_title": "Est. Solar PV Generation",
        "impact_pv_sub": "With canopy vs. 0 kWh/d in open pond",
        "impact_pv_mo": "Monthly est.",
        "impact_feed_title": "Feed Saved During Stress",
        "impact_feed_sub": "Prevented water pollution across {days}-day run",
        "impact_feed_now": "Current event saving",
        "impact_bio_title": "Biomass Protected Early",
        "impact_bio_sub": "6h early warning before mortality threshold",
        "impact_bio_vs": "vs. 0h reactive alert without AI",
        "impact_notice": "Simulation Notice: All operational & yield figures are transparently calculated from the open-source physical simulator, Open-Meteo solar irradiance model, and biological controller rules (simulation estimates only — zero proprietary farm data).",
        "load_sample_btn": "🧪 Load Sample Pond Telemetry",
        "csv_sample_badge": "Loaded built-in 7-day field sample (168 hourly readings · 3 sensor faults)",
        "csv_upload_badge": "Loaded uploaded CSV ({rows} hourly rows)",
        "csv_cleaned_badge": "Causal pipeline repaired {n} faulty sensor readings (ffill only, zero future leakage)",
        "csv_hour_slider": "Inspect Telemetry Hour",
        "csv_trace_repair": "Causal Cleaning (ffill)",
        "stress_labels": {
            "None": "None",
            "night_hypoxia": "night_hypoxia",
            "biofilter_failure": "biofilter_failure",
            "sensor_spike": "sensor_spike",
        },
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
        "scenario_kicker": "הפעלת תרחיש אמת בזמן אמת",
        "scenarios": {
            "baseline": "מצב שגרה (חי)",
            "heatwave_44c": f"🔥 גל חום {ltr('44°C')} בערבה",
            "night_hypoxia_0300": f"🌙 נפילת חמצן ב-{ltr('03:00')} בלילה",
            "biofilter_fault": f"🧪 תקלת ביו-פילטר (עליית {ltr('TAN')})",
        },
        "twin_title": f"מפת חווה חיה — תאום דיגיטלי {ltr('(Multi-Loop)')}",
        "twin_solar_title": "קירוי סולארי דו-שימושי",
        "twin_solar_shade": "הצללה",
        "twin_solar_cooling": "קירור מים מול בריכה פתוחה",
        "twin_solar_flow": "הצללה והגנה תרמית",
        "twin_pond_title": "בריכת בורי ומקרוברכיום",
        "twin_biomass_mullet": "בורי",
        "twin_biomass_prawn": "מקרוברכיום",
        "twin_feeder_title": "מאכיל אוטומטי",
        "twin_feeder_halted": "עצירה מלאה",
        "twin_feeder_throttled": "הפחתת מינון",
        "twin_feeder_active": "האכלה תקינה",
        "twin_feeder_flow": "הזנת מזון",
        "twin_feeder_stopped": "האכלה מושהית",
        "twin_bio_title": "לולאת סינון ביולוגי ואקוופוניקה",
        "twin_bio_ratio": f"יחס בריאות פילטר {ltr('(NO₃ / TAN)')}",
        "twin_bio_nitrate": f"חנקות {ltr('NO₃')}",
        "twin_bio_nominal": "סחרור תקין",
        "twin_bio_boost": "הגברת סחרור",
        "twin_bio_max": "הגברת שיא",
        "twin_bio_flow_lbl": f"ניקוי {ltr('TAN')} והחזרת מים מטופלים",
        "wa_header": f"התראת {ltr('AquaVoltaics')} · {ltr('6')} שעות מראש",
        "wa_badge": f"הדמיית התראת {ltr('WhatsApp')}",
        "wa_lead": f"נשלח {ltr('6')} שעות לפני חציית סף קריטי",
        "wa_sev_critical": "🚨 התראה קריטית למנהל החווה",
        "wa_sev_warning": "⚠️ התראת מנע מוקדמת לשטח",
        "wa_actions_title": "הנחיות ביצוע מיידיות לשטח:",
        "wa_act_halt_feed": f"עצור האכלה אוטומטית מיידית ({ltr('0%')}) — נחסכים {{saved}} ק״ג מזון וזיהום אמוניה.",
        "wa_act_reduce_feed": "הפחת מינון האכלה ל-{pct} ({feed} ק״ג/יום) — חיסכון של {saved} ק״ג בזמן עקה.",
        "wa_act_keep_feed": "המשך מעקב צמוד אחר ההאכלה ({feed} ק״ג/יום, {pct}).",
        "wa_act_recirc_boost": f"העלה סחרור {ltr('Multi-Loop')} ל-{{pct}} ({{flow}} מ״ק/שעה) להאצת סינון {ltr('TAN')} ואקוופוניקה.",
        "wa_act_recirc_nom": f"שמור על סחרור {ltr('Multi-Loop')} של {{flow}} מ״ק/שעה ({{pct}}) ובדוק תקינות זרימה.",
        "wa_act_aeration": "הפעל אוורור חירום ומפוחי חמצן מיידית (סיכון היפוקסיה צפוי: {risk}).",
        "wa_act_thermal": "וודא הצללה סולארית מלאה ({shade}) והגבר ערבול מים עמוקים לקירור.",
        "wa_act_biofilter": "בדוק אוורור בביו-פילטר האירובי והסט עומס חנקן לערוגות האקוופוניקה.",
        "impact_title": "תועלת תפעולית וכלכלית (עם המערכת מול בלי המערכת)",
        "impact_pv_title": "ייצור חשמל סולארי משוער",
        "impact_pv_sub": f"עם קירוי סולארי מול {ltr('0 kWh/d')} בבריכה פתוחה",
        "impact_pv_mo": "אומדן חודשי",
        "impact_feed_title": "מזון שנחסך בזמן עקה",
        "impact_feed_sub": "נמנע בזבוז וזיהום מים לאורך {days} ימי הרצה",
        "impact_feed_now": "חיסכון במצב הנוכחי",
        "impact_bio_title": "ביומסה מוגנת ממצוקה",
        "impact_bio_sub": f"התראה מוקדמת של {ltr('6')} שעות לפני סף תמותה",
        "impact_bio_vs": f"מול {ltr('0')} שעות (תגובה מאוחרת) בלי המערכת",
        "impact_notice": f"הערת שקיפות: כל המדדים מחושבים ישירות ממודל הפיזיקה הפתוח, נתוני קרינה של {ltr('Open-Meteo')} וחוקי הבקר (הערכת סימולציה שקופה בלבד, ללא מידע מסחרי או קנייני).",
        "load_sample_btn": "🧪 טען נתוני בריכה לדוגמה",
        "csv_sample_badge": f"נטען קובץ שטח לדוגמה ({ltr('7')} ימים · {ltr('168')} מדידות שעתיות · {ltr('3')} תקלות חיישן)",
        "csv_upload_badge": "נטען קובץ שהועלה ({rows} שורות שעתיות)",
        "csv_cleaned_badge": f"מנוע הניקוי הסיבתי תיקן {{n}} קריאות חיישן תקולות ({ltr('ffill')} בלבד, ללא דליפת עתיד)",
        "csv_hour_slider": "בחר שעה לבדיקה בנתונים",
        "csv_trace_repair": f"תיקון סיבתי {ltr('(ffill)')}",
        "stress_labels": {
            "None": "ללא תקלה",
            "night_hypoxia": "נפילת חמצן לילית",
            "biofilter_failure": "תקלת פילטר ביולוגי",
            "sensor_spike": "קפיצת חיישן",
        },
    },
}

if "lang" not in st.session_state:
    st.session_state["lang"] = "en"

_PERSIST_DEFAULTS = {
    "mode_idx": 0,
    "shading_pct": 75,
    "salinity_ppt": 2.5,
    "mullet_kg": 2500,
    "prawn_kg": 350,
    "days": 60,
    "inject_events": True,
    "csv_stress": "None",
}
for _pk, _pv in _PERSIST_DEFAULTS.items():
    st.session_state.setdefault(f"_{_pk}", _pv)


def switch_language(next_lang: str) -> None:
    """Persist sidebar/control selections across EN <-> HE language reruns."""
    cur_lang = st.session_state.get("lang", "en")
    for _pk in _PERSIST_DEFAULTS:
        cur_wkey = f"w_{_pk}_{cur_lang}"
        if cur_wkey in st.session_state:
            st.session_state[f"_{_pk}"] = st.session_state[cur_wkey]
        st.session_state.pop(f"w_{_pk}_{next_lang}", None)
    st.session_state["lang"] = next_lang
    st.rerun()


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
                switch_language("en")
        with f_col2:
            if st.button(
                "🇮🇱 עב",
                key="sidebar_lang_he",
                use_container_width=True,
                type="primary" if st.session_state["lang"] == "he" else "secondary",
            ):
                switch_language("he")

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
        .av-decision-card,
        .av-scenario-kicker,
        .av-twin-shell,
        .av-wa-shell,
        .av-impact-shell,
        .av-impact-notice,
        .av-csv-banner {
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
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"],
        .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] {
            direction: rtl !important;
        }
        .st-key-av_scenario_pills button {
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
        .av-scenario-kicker,
        .av-twin-shell,
        .av-wa-shell,
        .av-impact-shell,
        .av-impact-notice,
        .av-csv-banner,
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"],
        .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] {
            direction: ltr !important;
            text-align: left !important;
        }
        .st-key-av_scenario_pills button {
            direction: ltr !important;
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

        /* Scenario Quick-Trigger Pills */
        .av-scenario-kicker {{
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            opacity: 0.84;
            margin: 0.12rem 0 0.38rem 0;
        }}
        .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] {{
            gap: 0.45rem !important;
            margin-bottom: 0.55rem !important;
        }}
        .st-key-av_scenario_pills button {{
            border-radius: 999px !important;
            min-height: 2.38rem !important;
            padding: 0.34rem 0.68rem !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            text-align: center !important;
            border: 1px solid var(--av-border) !important;
            transition: transform 0.14s ease, box-shadow 0.16s ease !important;
        }}
        .st-key-av_scenario_pills button[kind="primary"] {{
            box-shadow: 0 3px 12px rgba(245, 158, 11, 0.24) !important;
        }}
        @media (min-width: 768px) and (max-width: 1024px) {{
            .st-key-av_scenario_pills button {{
                font-size: 0.77rem !important;
                padding: 0.32rem 0.46rem !important;
                min-height: 2.55rem !important;
            }}
        }}
        @media (max-width: 767px) {{
            .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] {{
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.42rem !important;
            }}
            .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 0 !important;
                flex: unset !important;
            }}
            .st-key-av_scenario_pills button {{
                font-size: 0.77rem !important;
                min-height: 2.55rem !important;
                padding: 0.34rem 0.45rem !important;
            }}
        }}

        /* Visual Multi-Loop Digital Twin */
        @keyframes av-flow-ltr {{
            0% {{ transform: translateX(-6px); opacity: 0.35; }}
            50% {{ opacity: 1; }}
            100% {{ transform: translateX(6px); opacity: 0.35; }}
        }}
        @keyframes av-flow-rtl {{
            0% {{ transform: translateX(6px); opacity: 0.35; }}
            50% {{ opacity: 1; }}
            100% {{ transform: translateX(-6px); opacity: 0.35; }}
        }}
        @keyframes av-flow-down {{
            0% {{ transform: translateY(-4px); opacity: 0.35; }}
            50% {{ opacity: 1; }}
            100% {{ transform: translateY(4px); opacity: 0.35; }}
        }}
        @keyframes av-flow-up {{
            0% {{ transform: translateY(4px); opacity: 0.35; }}
            50% {{ opacity: 1; }}
            100% {{ transform: translateY(-4px); opacity: 0.35; }}
        }}
        @keyframes av-critical-pulse {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.32); }}
            50% {{ box-shadow: 0 0 0 7px rgba(239, 68, 68, 0.06); }}
        }}
        .av-twin-shell {{
            background: linear-gradient(155deg, rgba(14, 165, 233, 0.07), rgba(16, 185, 129, 0.05));
            border: 1px solid var(--av-border);
            border-radius: 18px;
            padding: 0.88rem 0.95rem 0.95rem 0.95rem;
            margin: 0.25rem 0 0.85rem 0;
            box-sizing: border-box;
        }}
        .av-twin-head {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.72rem;
        }}
        .av-twin-title {{
            font-size: 0.96rem;
            font-weight: 700;
            line-height: 1.3;
        }}
        .av-twin-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.2rem 0.58rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            white-space: nowrap;
            border: 1px solid transparent;
        }}
        .av-pill-ok {{
            background: rgba(16, 185, 129, 0.16);
            border-color: rgba(16, 185, 129, 0.42);
            color: #10b981;
        }}
        .av-pill-info {{
            background: rgba(56, 189, 248, 0.16);
            border-color: rgba(56, 189, 248, 0.42);
            color: #38bdf8;
        }}
        .av-pill-warning {{
            background: rgba(245, 158, 11, 0.18);
            border-color: rgba(245, 158, 11, 0.45);
            color: #f59e0b;
        }}
        .av-pill-critical {{
            background: rgba(239, 68, 68, 0.20);
            border-color: rgba(239, 68, 68, 0.50);
            color: #ef4444;
        }}
        .av-twin-canopy-wrap {{
            max-width: 580px;
            margin: 0 auto;
        }}
        .av-twin-node {{
            background: var(--av-surface);
            border: 1px solid var(--av-border);
            border-radius: 15px;
            padding: 0.72rem 0.82rem;
            box-sizing: border-box;
        }}
        .av-node-solar {{
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.12), rgba(251, 191, 36, 0.05));
            border-color: rgba(245, 158, 11, 0.38);
        }}
        .av-node-feeder {{
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.08), rgba(148, 163, 184, 0.05));
            border-color: rgba(56, 189, 248, 0.30);
        }}
        .av-node-bio {{
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.10), rgba(6, 182, 212, 0.06));
            border-color: rgba(16, 185, 129, 0.34);
        }}
        .av-node-bio.av-bio-boosted {{
            border-color: rgba(56, 189, 248, 0.65);
            box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.22);
        }}
        .av-node-pond {{
            border-width: 2px;
            transition: border-color 0.25s ease, background 0.25s ease;
        }}
        .av-pond-ok,
        .av-pond-info {{
            background: linear-gradient(160deg, rgba(16, 185, 129, 0.16), rgba(14, 165, 233, 0.14));
            border-color: rgba(20, 184, 166, 0.65);
        }}
        .av-pond-warning {{
            background: linear-gradient(160deg, rgba(245, 158, 11, 0.19), rgba(234, 88, 12, 0.10));
            border-color: rgba(245, 158, 11, 0.78);
        }}
        .av-pond-critical {{
            background: linear-gradient(160deg, rgba(239, 68, 68, 0.22), rgba(220, 38, 38, 0.10));
            border-color: rgba(239, 68, 68, 0.85);
            animation: av-critical-pulse 1.8s ease-in-out infinite;
        }}
        .av-node-hdr {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.32rem;
            margin-bottom: 0.44rem;
        }}
        .av-node-title {{
            font-size: 0.86rem;
            font-weight: 700;
            line-height: 1.3;
        }}
        .av-node-sub {{
            font-size: 0.76rem;
            opacity: 0.82;
            margin-bottom: 0.45rem;
        }}
        .av-solar-stats {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.45rem;
        }}
        .av-pond-stats {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.42rem;
        }}
        .av-mini-stat {{
            background: rgba(15, 23, 42, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 0.36rem 0.48rem;
            min-width: 0;
        }}
        .av-mini-lbl {{
            font-size: 0.71rem;
            opacity: 0.78;
            line-height: 1.25;
            margin-bottom: 0.12rem;
        }}
        .av-mini-val {{
            font-size: 0.93rem;
            font-weight: 700;
            line-height: 1.25;
        }}
        .av-node-main-val {{
            font-size: 1.1rem;
            font-weight: 700;
            line-height: 1.3;
            margin-bottom: 0.34rem;
        }}
        .av-node-kv {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            font-size: 0.8rem;
            padding: 0.2rem 0;
            border-top: 1px dashed rgba(148, 163, 184, 0.22);
        }}
        .av-pipe-vert {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 0.12rem;
            padding: 0.24rem 0;
            font-size: 0.74rem;
            font-weight: 600;
        }}
        .av-pipe-chevrons-down {{
            display: inline-block;
            color: #f59e0b;
            font-size: 0.84rem;
            letter-spacing: 0.16em;
            animation: av-flow-down 1.6s linear infinite;
        }}
        .av-pipe-pill {{
            background: rgba(148, 163, 184, 0.13);
            border: 1px solid var(--av-border);
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            font-size: 0.71rem;
            opacity: 0.88;
            white-space: nowrap;
        }}
        .av-twin-loop-row {{
            display: grid;
            grid-template-columns: minmax(0, 0.88fr) minmax(44px, 0.26fr) minmax(0, 1.32fr) minmax(44px, 0.26fr) minmax(0, 0.94fr);
            gap: 0.4rem;
            align-items: stretch;
        }}
        .av-pipe-conn {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 0.28rem;
            padding: 0.25rem 0.1rem;
            text-align: center;
        }}
        .av-pipe-track {{
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            min-height: 1.55rem;
            border-radius: 999px;
            border: 1px solid rgba(56, 189, 248, 0.35);
            background: rgba(56, 189, 248, 0.10);
            padding: 0.14rem 0.32rem;
            box-sizing: border-box;
            overflow: hidden;
        }}
        .av-pipe-track.av-pipe-stopped {{
            border-style: dashed;
            border-color: rgba(239, 68, 68, 0.48);
            background: rgba(239, 68, 68, 0.10);
            color: #ef4444;
        }}
        .av-pipe-track.av-pipe-boosted {{
            border-color: rgba(16, 185, 129, 0.78);
            background: rgba(16, 185, 129, 0.20);
            box-shadow: 0 0 10px rgba(16, 185, 129, 0.28);
        }}
        .av-flow-glyph {{
            display: inline-block;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            white-space: nowrap;
            color: #38bdf8;
            animation-duration: var(--av-flow-dur, 1.8s);
            animation-timing-function: linear;
            animation-iteration-count: infinite;
        }}
        .av-pipe-boosted .av-flow-glyph {{
            color: #10b981;
        }}
        .av-flow-in-ltr {{ animation-name: av-flow-ltr; }}
        .av-flow-in-rtl {{ animation-name: av-flow-rtl; }}
        .av-flow-out-ltr {{ animation-name: av-flow-rtl; }}
        .av-flow-out-rtl {{ animation-name: av-flow-ltr; }}
        .av-flow-down {{ animation-name: av-flow-down; }}
        .av-flow-up {{ animation-name: av-flow-up; }}
        .av-pipe-caption {{
            font-size: 0.68rem;
            opacity: 0.78;
            line-height: 1.25;
        }}
        .av-arrow-mobile {{
            display: none;
        }}
        @media (min-width: 768px) and (max-width: 1024px) {{
            .av-twin-shell {{
                padding: 0.74rem 0.72rem;
            }}
            .av-twin-loop-row {{
                grid-template-columns: minmax(0, 0.84fr) minmax(56px, 0.28fr) minmax(0, 1.3fr) minmax(56px, 0.28fr) minmax(0, 0.88fr);
                gap: 0.28rem;
            }}
            .av-twin-node {{
                padding: 0.56rem 0.58rem;
            }}
            .av-pipe-track {{
                padding: 0.1rem 0.2rem;
                min-height: 1.45rem;
            }}
            .av-flow-glyph {{
                font-size: 0.72rem;
                letter-spacing: 0.05em;
            }}
            .av-mini-val {{
                font-size: 0.84rem;
            }}
            .av-node-main-val {{
                font-size: 0.96rem;
            }}
        }}
        @media (max-width: 767px) {{
            .av-twin-shell {{
                padding: 0.72rem 0.62rem 0.78rem 0.62rem;
                border-radius: 16px;
            }}
            .av-twin-loop-row {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.34rem 0.44rem;
                align-items: stretch;
            }}
            .av-node-pond {{
                grid-column: 1 / -1;
                grid-row: 1;
            }}
            .av-pipe-feeder {{
                grid-column: 1;
                grid-row: 2;
            }}
            .av-pipe-bio {{
                grid-column: 2;
                grid-row: 2;
            }}
            .av-node-feeder {{
                grid-column: 1;
                grid-row: 3;
            }}
            .av-node-bio {{
                grid-column: 2;
                grid-row: 3;
            }}
            .av-arrow-desktop {{
                display: none;
            }}
            .av-arrow-mobile {{
                display: inline-flex;
                gap: 0.35rem;
                align-items: center;
                justify-content: center;
            }}
            .av-pipe-conn {{
                padding: 0.08rem 0;
            }}
            .av-pipe-track {{
                width: 100%;
                max-width: 7.4rem;
                padding: 0.12rem 0.42rem;
            }}
            .av-twin-node {{
                padding: 0.56rem 0.58rem;
            }}
            .av-node-title {{
                font-size: 0.8rem;
            }}
            .av-node-main-val {{
                font-size: 0.96rem;
            }}
            .av-node-kv {{
                font-size: 0.74rem;
            }}
            .av-solar-stats {{
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.32rem;
            }}
            .av-mini-stat {{
                padding: 0.32rem 0.36rem;
            }}
            .av-mini-val {{
                font-size: 0.82rem;
            }}
        }}

        /* WhatsApp Farm Manager Alert Card */
        .av-wa-shell {{
            border-radius: 16px;
            overflow: hidden;
            border: 1px solid rgba(16, 185, 129, 0.38);
            margin: 0.55rem 0 0.85rem 0;
            box-shadow: 0 4px 16px rgba(2, 44, 34, 0.18);
        }}
        .av-wa-topbar {{
            background: linear-gradient(90deg, #075e54, #0d7a6c);
            color: #ffffff;
            padding: 0.58rem 0.88rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.45rem;
        }}
        .av-wa-brand {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-weight: 700;
            font-size: 0.88rem;
        }}
        .av-wa-avatar {{
            width: 1.75rem;
            height: 1.75rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.20);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.95rem;
            flex-shrink: 0;
        }}
        .av-wa-tag {{
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.16rem 0.56rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.18);
            color: #ecfdf5;
            white-space: nowrap;
        }}
        .av-wa-canvas {{
            background: #0d1f1d;
            padding: 0.78rem 0.85rem;
        }}
        .av-wa-bubble {{
            background: #143d35;
            color: #f1f5f9;
            border: 1px solid rgba(52, 211, 153, 0.28);
            border-radius: 14px;
            padding: 0.76rem 0.88rem;
            max-width: 820px;
        }}
        .av-wa-headline {{
            font-size: 0.92rem;
            font-weight: 700;
            margin-bottom: 0.42rem;
            color: #fde68a;
        }}
        .av-wa-headline.av-wa-crit {{
            color: #fca5a5;
        }}
        .av-wa-metrics {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.36rem;
            margin-bottom: 0.55rem;
        }}
        .av-wa-chip {{
            background: rgba(15, 23, 42, 0.36);
            border: 1px solid rgba(148, 163, 184, 0.26);
            border-radius: 8px;
            padding: 0.18rem 0.48rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: #e2e8f0;
        }}
        .av-wa-act-hdr {{
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.28rem;
            color: #a7f3d0;
        }}
        .av-wa-list {{
            margin: 0 0 0.48rem 0;
            padding-inline-start: 1.2rem;
            font-size: 0.85rem;
            line-height: 1.52;
            color: #f8fafc;
        }}
        .av-wa-list li {{
            margin-bottom: 0.2rem;
        }}
        .av-wa-foot {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            font-size: 0.73rem;
            color: #99f6e4;
            opacity: 0.88;
        }}

        /* Operational & Economic Value Row */
        .av-impact-shell {{
            margin-top: 0.55rem;
            margin-bottom: 0.65rem;
        }}
        .av-impact-title {{
            font-size: 0.98rem;
            font-weight: 700;
            margin: 0.25rem 0 0.55rem 0;
        }}
        .av-impact-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.68rem;
        }}
        .av-impact-card {{
            background: var(--av-surface);
            border: 1px solid var(--av-border);
            border-radius: 15px;
            padding: 0.78rem 0.88rem;
            box-sizing: border-box;
        }}
        .av-impact-kicker {{
            font-size: 0.79rem;
            font-weight: 600;
            opacity: 0.82;
            margin-bottom: 0.26rem;
        }}
        .av-impact-val {{
            font-size: 1.3rem;
            font-weight: 700;
            line-height: 1.25;
            margin-bottom: 0.22rem;
        }}
        .av-impact-meta {{
            font-size: 0.79rem;
            line-height: 1.42;
            opacity: 0.88;
        }}
        .av-impact-notice {{
            margin-top: 0.52rem;
            padding: 0.55rem 0.78rem;
            border-radius: 12px;
            background: var(--av-surface);
            border: 1px dashed var(--av-border);
            font-size: 0.78rem;
            line-height: 1.5;
            opacity: 0.84;
        }}
        @media (max-width: 767px) {{
            .av-impact-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.52rem;
            }}
            .av-impact-card:last-child:nth-child(odd) {{
                grid-column: 1 / -1;
            }}
            .av-impact-card {{
                padding: 0.62rem 0.72rem;
            }}
            .av-impact-val {{
                font-size: 1.12rem;
            }}
            .av-impact-meta {{
                font-size: 0.74rem;
            }}
        }}

        /* CSV Sample Telemetry Banner */
        .av-csv-banner {{
            background: rgba(14, 165, 233, 0.10);
            border: 1px solid rgba(56, 189, 248, 0.34);
            border-radius: 13px;
            padding: 0.56rem 0.82rem;
            font-size: 0.84rem;
            line-height: 1.48;
            margin: 0.25rem 0 0.65rem 0;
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
                switch_language("he" if lang == "en" else "en")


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


def _clean_html(raw_html: str) -> str:
    """Strip leading indentation and empty lines so Streamlit Markdown never parses HTML as code."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def compute_scenario_state(
    base_row: pd.Series,
    unshaded_feat: pd.DataFrame,
    cfg: PondConfig,
    scenario_key: str,
) -> tuple[dict, float, float]:
    """Apply physically consistent water-chemistry & PV overrides for quick crisis scenarios."""
    state = dict(base_row)
    shade = float(np.clip(cfg.shading_pct / 100.0, 0.0, 1.0))
    pond_area_m2 = cfg.volume_m3 / 1.25

    ts = state.get("timestamp")
    match = unshaded_feat.loc[unshaded_feat["timestamp"] == ts] if ts is not None else pd.DataFrame()
    if not match.empty:
        open_temp_c = float(match["temp_c"].iloc[0])
    else:
        open_temp_c = float(state["temp_c"]) + 4.8 * shade

    if scenario_key == "heatwave_44c":
        open_temp_c = 39.2
        temp_c = round(open_temp_c - 8.1 * shade, 2)
        do_sat = float(dissolved_oxygen_saturation(temp_c, cfg.salinity_ppt))
        do_mg_l = round(min(do_sat * 0.88, max(3.6, 4.75 + 0.40 * shade - 0.14 * (temp_c - 32.0))), 2)
        do_pct_sat = float(do_percent_saturation(do_mg_l, temp_c, cfg.salinity_ppt))
        ph = round(7.72 + 0.45 * (1.0 - shade), 2)
        tan_mg_l = 1.08
        nh3_mg_l = float(unionized_ammonia_mg_l(tan_mg_l, temp_c, ph, cfg.salinity_ppt))
        nitrate_mg_l = 28.5
        pv_kw = float(
            estimate_solar_pv_power_kw(
                960.0, 44.0, pond_area_m2=pond_area_m2, shading_pct=cfg.shading_pct
            )
        )
        risk_prob = float(np.clip(0.78 - 0.18 * (shade - 0.75), 0.55, 0.94))
        state.update(
            {
                "temp_c": temp_c,
                "do_mg_l": do_mg_l,
                "do_sat_mg_l": do_sat,
                "do_pct_sat": do_pct_sat,
                "ph": ph,
                "tan_mg_l": tan_mg_l,
                "nh3_mg_l": nh3_mg_l,
                "nitrate_mg_l": nitrate_mg_l,
                "no3_to_tan_ratio": round(nitrate_mg_l / (tan_mg_l + 0.05), 1),
                "pv_power_kw": round(pv_kw, 2),
                "feeding_activity_idx": 0.42,
            }
        )
        return state, risk_prob, open_temp_c

    if scenario_key == "night_hypoxia_0300":
        open_temp_c = 26.2
        temp_c = round(open_temp_c - 0.8 * shade, 2)
        do_sat = float(dissolved_oxygen_saturation(temp_c, cfg.salinity_ppt))
        do_mg_l = 3.35
        do_pct_sat = float(do_percent_saturation(do_mg_l, temp_c, cfg.salinity_ppt))
        ph = 7.32
        tan_mg_l = 0.84
        nh3_mg_l = float(unionized_ammonia_mg_l(tan_mg_l, temp_c, ph, cfg.salinity_ppt))
        nitrate_mg_l = 21.0
        risk_prob = 0.92
        state.update(
            {
                "temp_c": temp_c,
                "do_mg_l": do_mg_l,
                "do_sat_mg_l": do_sat,
                "do_pct_sat": do_pct_sat,
                "ph": ph,
                "tan_mg_l": tan_mg_l,
                "nh3_mg_l": nh3_mg_l,
                "nitrate_mg_l": nitrate_mg_l,
                "no3_to_tan_ratio": round(nitrate_mg_l / (tan_mg_l + 0.05), 1),
                "pv_power_kw": 0.0,
                "feeding_activity_idx": 0.30,
            }
        )
        return state, risk_prob, open_temp_c

    if scenario_key == "biofilter_fault":
        open_temp_c = 33.4
        temp_c = round(open_temp_c - 7.4 * shade, 2)
        do_sat = float(dissolved_oxygen_saturation(temp_c, cfg.salinity_ppt))
        do_mg_l = 5.95
        do_pct_sat = float(do_percent_saturation(do_mg_l, temp_c, cfg.salinity_ppt))
        ph = 7.70
        tan_mg_l = 1.92
        nh3_mg_l = float(unionized_ammonia_mg_l(tan_mg_l, temp_c, ph, cfg.salinity_ppt))
        nitrate_mg_l = 11.5
        pv_kw = float(
            estimate_solar_pv_power_kw(
                820.0, 32.0, pond_area_m2=pond_area_m2, shading_pct=cfg.shading_pct
            )
        )
        risk_prob = 0.68
        state.update(
            {
                "temp_c": temp_c,
                "do_mg_l": do_mg_l,
                "do_sat_mg_l": do_sat,
                "do_pct_sat": do_pct_sat,
                "ph": ph,
                "tan_mg_l": tan_mg_l,
                "nh3_mg_l": nh3_mg_l,
                "nitrate_mg_l": nitrate_mg_l,
                "no3_to_tan_ratio": round(nitrate_mg_l / (tan_mg_l + 0.05), 1),
                "pv_power_kw": round(pv_kw, 2),
                "feeding_activity_idx": 0.55,
            }
        )
        return state, risk_prob, open_temp_c

    return state, float(base_row["predicted_risk_prob"]), open_temp_c


def build_scenario_chart_window(
    window_df: pd.DataFrame,
    scenario_state: dict,
    scenario_key: str,
) -> pd.DataFrame:
    """Blend the trailing 8 hours smoothly toward an active crisis state for coherent visual feedback."""
    if scenario_key == "baseline" or window_df.empty:
        return window_df
    out = window_df.copy().reset_index(drop=True)
    tail_len = min(8, len(out))
    weights = np.linspace(1.0 / tail_len, 1.0, tail_len)
    start = len(out) - tail_len
    for col in ("do_mg_l", "temp_c", "tan_mg_l"):
        base_vals = out.loc[start:, col].to_numpy(dtype=float)
        target_val = float(scenario_state[col])
        out.loc[start:, col] = np.round((1.0 - weights) * base_vals + weights * target_val, 3)
    return out


def build_whatsapp_alert_data(
    row: dict | pd.Series,
    status: dict,
    decision: dict,
    risk_prob: float | None,
    shading_pct_val: float,
) -> dict:
    """Build structured 6-hour advance field instructions for the WhatsApp alert simulation card."""
    is_critical = status["severity"] == "CRITICAL" or (risk_prob is not None and risk_prob >= 0.85)
    headline = T["wa_sev_critical"] if is_critical else T["wa_sev_warning"]

    feed_pct = int(decision["feed_multiplier_pct"])
    feed_kg = float(decision["recommended_daily_feed_kg"])
    saved_kg = max(0.0, float(decision["baseline_daily_feed_kg"]) - feed_kg)
    recirc_pct = int(decision["recirc_multiplier_pct"])
    recirc_flow = float(decision["recommended_recirc_m3_hr"])

    actions: list[str] = []
    if feed_pct == 0:
        actions.append(T["wa_act_halt_feed"].format(saved=ltr(f"{saved_kg:.1f}")))
    elif feed_pct < 100:
        actions.append(
            T["wa_act_reduce_feed"].format(
                pct=ltr(f"{feed_pct}%"),
                feed=ltr(f"{feed_kg:.1f}"),
                saved=ltr(f"{saved_kg:.1f}"),
            )
        )
    else:
        actions.append(
            T["wa_act_keep_feed"].format(
                feed=ltr(f"{feed_kg:.1f}"),
                pct=ltr(f"{feed_pct}%"),
            )
        )

    if recirc_pct > 100:
        actions.append(
            T["wa_act_recirc_boost"].format(
                pct=ltr(f"{recirc_pct}%"),
                flow=ltr(f"{recirc_flow:.1f}"),
            )
        )
    else:
        actions.append(
            T["wa_act_recirc_nom"].format(
                flow=ltr(f"{recirc_flow:.1f}"),
                pct=ltr(f"{recirc_pct}%"),
            )
        )

    do_val = float(row["do_mg_l"])
    temp_val = float(row["temp_c"])
    tan_val = float(row["tan_mg_l"])
    nh3_val = float(row.get("nh3_mg_l", 0.0))

    if do_val <= thresholds.do_warning_mg_l or (risk_prob is not None and risk_prob >= 0.65):
        risk_lbl = ltr(f"{(risk_prob or 0.75) * 100:.0f}%")
        actions.append(T["wa_act_aeration"].format(risk=risk_lbl))
    if temp_val > thresholds.temp_max_optimal_c:
        actions.append(T["wa_act_thermal"].format(shade=ltr(f"{shading_pct_val:.0f}%")))
    if tan_val >= thresholds.tan_warning_mg_l or nh3_val >= thresholds.nh3_warning_mg_l:
        actions.append(T["wa_act_biofilter"])

    return {
        "is_critical": is_critical,
        "headline": headline,
        "actions": actions,
    }


def compute_operational_impact(
    feat_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    cfg: PondConfig,
    decision: dict,
    th: WaterQualityThresholds,
) -> dict[str, float]:
    """Compute transparent simulation-based PV yield, stress feed savings, and protected biomass."""
    sim_days = max(len(feat_df) / 24.0, 1.0)
    daily_pv_kwh = float(feat_df["pv_power_kw"].sum() / sim_days)
    monthly_pv_kwh = daily_pv_kwh * 30.0

    temp_arr = merged_df["temp_c"].to_numpy(dtype=float)
    do_arr = merged_df["do_mg_l"].to_numpy(dtype=float)
    tan_arr = merged_df["tan_mg_l"].to_numpy(dtype=float)
    nh3_arr = merged_df["nh3_mg_l"].to_numpy(dtype=float)
    risk_arr = merged_df["predicted_risk_prob"].to_numpy(dtype=float)

    base_pct = np.where(
        (temp_arr >= 25.0) & (temp_arr <= 29.5),
        0.022,
        np.where(
            ((temp_arr >= 22.0) & (temp_arr < 25.0)) | ((temp_arr > 29.5) & (temp_arr <= 31.5)),
            0.017,
            0.010,
        ),
    )
    crit_mask = (do_arr <= th.do_critical_mg_l) | (tan_arr >= th.tan_critical_mg_l) | (nh3_arr >= th.nh3_critical_mg_l)
    warn_mask = (
        (~crit_mask)
        & (
            (risk_arr >= 0.65)
            | (do_arr <= th.do_warning_mg_l)
            | (tan_arr >= th.tan_warning_mg_l)
            | (nh3_arr >= th.nh3_warning_mg_l)
        )
    )
    saved_fraction = np.where(crit_mask, 1.0, np.where(warn_mask, 0.5, 0.0))
    hourly_baseline_kg = (cfg.total_biomass_kg * base_pct) / 24.0
    holdout_saved_kg = float(np.sum(saved_fraction * hourly_baseline_kg))
    scale_to_horizon = len(feat_df) / max(len(merged_df), 1)
    horizon_saved_kg = round(holdout_saved_kg * scale_to_horizon, 1)
    current_saved_kg = max(0.0, float(decision["baseline_daily_feed_kg"]) - float(decision["recommended_daily_feed_kg"]))

    return {
        "sim_days": round(sim_days),
        "daily_pv_kwh": daily_pv_kwh,
        "monthly_pv_kwh": monthly_pv_kwh,
        "horizon_feed_saved_kg": horizon_saved_kg,
        "current_feed_saved_kg": current_saved_kg,
        "protected_biomass_kg": float(cfg.total_biomass_kg),
    }


def render_digital_twin(
    state: dict | pd.Series,
    status: dict,
    decision: dict,
    cfg: PondConfig,
    open_temp_c: float,
    sev_display: str,
    scenario_label: str,
) -> None:
    """Render interactive HTML/CSS Multi-Loop Digital Twin with animated CSS flow arrows."""
    sev = status["severity"]
    pill_cls = {
        "OK": "av-pill-ok",
        "INFO": "av-pill-info",
        "WARNING": "av-pill-warning",
        "CRITICAL": "av-pill-critical",
    }.get(sev, "av-pill-ok")
    pond_cls = {
        "OK": "av-pond-ok",
        "INFO": "av-pond-info",
        "WARNING": "av-pond-warning",
        "CRITICAL": "av-pond-critical",
    }.get(sev, "av-pond-ok")

    temp_c = float(state["temp_c"])
    cooling_delta = temp_c - float(open_temp_c)
    cooling_str = f"{cooling_delta:+.1f}°C" if abs(cooling_delta) >= 0.05 else "0.0°C"
    pv_kw = float(state.get("pv_power_kw", 0.0))

    do_val = float(state["do_mg_l"])
    do_pct = float(state.get("do_pct_sat", 0.0))
    tan_val = float(state["tan_mg_l"])
    nh3_val = float(state.get("nh3_mg_l", 0.0))
    no3_val = float(state.get("nitrate_mg_l", 0.0))
    no3_tan = float(state.get("no3_to_tan_ratio", no3_val / (tan_val + 0.05)))

    feed_kg = float(decision["recommended_daily_feed_kg"])
    feed_pct = int(decision["feed_multiplier_pct"])
    recirc_flow = float(decision["recommended_recirc_m3_hr"])
    recirc_pct = int(decision["recirc_multiplier_pct"])

    if feed_pct == 0:
        feeder_badge_cls = "av-pill-critical"
        feeder_badge_txt = T["twin_feeder_halted"]
        feeder_pipe_cls = "av-pipe-track av-pipe-stopped"
        feeder_desktop_glyph = '<span class="av-flow-glyph" style="animation:none;color:#ef4444;">⏸ 0%</span>'
        feeder_mobile_glyph = '<span class="av-flow-glyph" style="animation:none;color:#ef4444;">⏸ 0%</span>'
        feeder_dur = "2.0s"
    elif feed_pct < 100:
        feeder_badge_cls = "av-pill-warning"
        feeder_badge_txt = T["twin_feeder_throttled"]
        feeder_pipe_cls = "av-pipe-track"
        in_anim = "av-flow-in-rtl" if is_he else "av-flow-in-ltr"
        arrow_char = "◀ ◀" if is_he else "▶ ▶"
        feeder_desktop_glyph = f'<span class="av-flow-glyph {in_anim}" style="--av-flow-dur:2.2s;color:#f59e0b;">{arrow_char}</span>'
        feeder_mobile_glyph = '<span class="av-flow-glyph av-flow-up" style="--av-flow-dur:2.2s;color:#f59e0b;">▲ ▲</span>'
        feeder_dur = "2.2s"
    else:
        feeder_badge_cls = "av-pill-ok"
        feeder_badge_txt = T["twin_feeder_active"]
        feeder_pipe_cls = "av-pipe-track"
        in_anim = "av-flow-in-rtl" if is_he else "av-flow-in-ltr"
        arrow_char = "▶ ▶" if not is_he else "◀ ◀"
        feeder_desktop_glyph = f'<span class="av-flow-glyph {in_anim}" style="--av-flow-dur:1.5s;">{arrow_char}</span>'
        feeder_mobile_glyph = '<span class="av-flow-glyph av-flow-up" style="--av-flow-dur:1.5s;">▲ ▲</span>'
        feeder_dur = "1.5s"
    _ = feeder_dur

    is_boosted = recirc_pct > 100
    if recirc_pct >= 135:
        bio_dur = "0.45s"
        bio_badge_cls = "av-pill-critical"
        bio_badge_txt = T["twin_bio_max"]
    elif is_boosted:
        bio_dur = "0.85s"
        bio_badge_cls = "av-pill-warning"
        bio_badge_txt = T["twin_bio_boost"]
    else:
        bio_dur = "1.9s"
        bio_badge_cls = "av-pill-ok"
        bio_badge_txt = T["twin_bio_nominal"]

    bio_node_cls = "av-twin-node av-node-bio av-bio-boosted" if is_boosted else "av-twin-node av-node-bio"
    bio_pipe_cls = "av-pipe-track av-pipe-boosted" if is_boosted else "av-pipe-track"
    out_anim = "av-flow-in-rtl" if is_he else "av-flow-in-ltr"
    ret_anim = "av-flow-out-rtl" if is_he else "av-flow-out-ltr"
    out_glyph = "◀ ◀" if is_he else "▶ ▶"
    ret_glyph = "▶ ▶" if is_he else "◀ ◀"

    twin_dir = "rtl" if is_he else "ltr"
    feeder_lbl = T["twin_feeder_stopped"] if feed_pct == 0 else T["twin_feeder_flow"]

    html_block = _clean_html(
        f"""
        <div class="av-twin-shell" dir="{twin_dir}">
          <div class="av-twin-head">
            <div class="av-twin-title">{bidi_html(T["twin_title"])}</div>
            <div class="av-twin-pill {pill_cls}">{bidi_html(sev_display)} · {bidi_html(scenario_label)}</div>
          </div>

          <div class="av-twin-canopy-wrap">
            <div class="av-twin-node av-node-solar">
              <div class="av-node-hdr">
                <span class="av-node-title">☀️ {bidi_html(T["twin_solar_title"])}</span>
                <span class="av-twin-pill av-pill-info">{bidi_html(ltr(f"{cfg.shading_pct:.0f}%"))}</span>
              </div>
              <div class="av-solar-stats">
                <div class="av-mini-stat">
                  <div class="av-mini-lbl">{bidi_html(T["twin_solar_shade"])}</div>
                  <div class="av-mini-val"><span dir="ltr" class="av-ltr">{cfg.shading_pct:.0f}%</span></div>
                </div>
                <div class="av-mini-stat">
                  <div class="av-mini-lbl">{bidi_html(T["kpi_pv"])}</div>
                  <div class="av-mini-val"><span dir="ltr" class="av-ltr">{pv_kw:.1f} kW</span></div>
                </div>
                <div class="av-mini-stat">
                  <div class="av-mini-lbl">{bidi_html(T["twin_solar_cooling"])}</div>
                  <div class="av-mini-val"><span dir="ltr" class="av-ltr">{cooling_str}</span></div>
                </div>
              </div>
            </div>
          </div>

          <div class="av-pipe-vert">
            <span class="av-pipe-chevrons-down">▼ ▼ ▼</span>
            <span class="av-pipe-pill">{bidi_html(T["twin_solar_flow"])}</span>
          </div>

          <div class="av-twin-loop-row">
            <div class="av-twin-node av-node-feeder">
              <div class="av-node-hdr">
                <span class="av-node-title">🍽️ {bidi_html(T["twin_feeder_title"])}</span>
                <span class="av-twin-pill {feeder_badge_cls}">{bidi_html(feeder_badge_txt)}</span>
              </div>
              <div class="av-node-main-val">
                <span dir="ltr" class="av-ltr">{feed_kg:.2f}</span> {html_lib.escape(T["unit_kg_day"])}
              </div>
              <div class="av-node-kv">
                <span>{bidi_html(T["twin_feeder_flow"])}</span>
                <span dir="ltr" class="av-ltr"><strong>{feed_pct}%</strong></span>
              </div>
            </div>

            <div class="av-pipe-conn av-pipe-feeder">
              <div class="{feeder_pipe_cls}">
                <span class="av-arrow-desktop">{feeder_desktop_glyph}</span>
                <span class="av-arrow-mobile">{feeder_mobile_glyph}</span>
              </div>
              <div class="av-pipe-caption">{bidi_html(feeder_lbl)}</div>
            </div>

            <div class="av-twin-node av-node-pond {pond_cls}">
              <div class="av-node-hdr">
                <span class="av-node-title">🐟🦐 {bidi_html(T["twin_pond_title"])}</span>
                <span class="av-twin-pill {pill_cls}">{bidi_html(sev_display)}</span>
              </div>
              <div class="av-node-sub">
                {bidi_html(T["twin_biomass_mullet"])} <span dir="ltr" class="av-ltr">{cfg.mullet_biomass_kg:.0f} kg</span> ·
                {bidi_html(T["twin_biomass_prawn"])} <span dir="ltr" class="av-ltr">{cfg.prawn_biomass_kg:.0f} kg</span>
              </div>
              <div class="av-pond-stats">
                <div class="av-mini-stat">
                  <div class="av-mini-lbl">{bidi_html(T["kpi_do"])}</div>
                  <div class="av-mini-val"><span dir="ltr" class="av-ltr">{do_val:.2f} mg/L ({do_pct:.0f}%)</span></div>
                </div>
                <div class="av-mini-stat">
                  <div class="av-mini-lbl">{bidi_html(T["kpi_temp"])}</div>
                  <div class="av-mini-val"><span dir="ltr" class="av-ltr">{temp_c:.1f}°C</span></div>
                </div>
                <div class="av-mini-stat">
                  <div class="av-mini-lbl"><span dir="ltr" class="av-ltr">TAN</span></div>
                  <div class="av-mini-val"><span dir="ltr" class="av-ltr">{tan_val:.2f} mg/L</span></div>
                </div>
                <div class="av-mini-stat">
                  <div class="av-mini-lbl"><span dir="ltr" class="av-ltr">NH₃</span></div>
                  <div class="av-mini-val"><span dir="ltr" class="av-ltr">{nh3_val:.3f} mg/L</span></div>
                </div>
              </div>
            </div>

            <div class="av-pipe-conn av-pipe-bio">
              <div class="{bio_pipe_cls}">
                <span class="av-arrow-desktop">
                  <span class="av-flow-glyph {out_anim}" style="--av-flow-dur:{bio_dur};">{out_glyph}</span>
                </span>
                <span class="av-arrow-mobile">
                  <span class="av-flow-glyph av-flow-down" style="--av-flow-dur:{bio_dur};">▼ ▼</span>
                  <span class="av-flow-glyph av-flow-up" style="--av-flow-dur:{bio_dur};">▲ ▲</span>
                </span>
              </div>
              <div class="av-pipe-track av-arrow-desktop {'av-pipe-boosted' if is_boosted else ''}">
                <span class="av-flow-glyph {ret_anim}" style="--av-flow-dur:{bio_dur};">{ret_glyph}</span>
              </div>
              <div class="av-pipe-caption"><span dir="ltr" class="av-ltr">{recirc_pct}%</span></div>
            </div>

            <div class="{bio_node_cls}">
              <div class="av-node-hdr">
                <span class="av-node-title">🧪🌱 {bidi_html(T["twin_bio_title"])}</span>
                <span class="av-twin-pill {bio_badge_cls}">{bidi_html(bio_badge_txt)}</span>
              </div>
              <div class="av-node-main-val">
                <span dir="ltr" class="av-ltr">{recirc_flow:.1f}</span> {html_lib.escape(T["unit_m3_hr"])}
                <span dir="ltr" class="av-ltr">({recirc_pct}%)</span>
              </div>
              <div class="av-node-kv">
                <span>{bidi_html(T["twin_bio_ratio"])}</span>
                <span dir="ltr" class="av-ltr"><strong>{no3_tan:.1f}</strong></span>
              </div>
              <div class="av-node-kv">
                <span>{bidi_html(T["twin_bio_nitrate"])}</span>
                <span dir="ltr" class="av-ltr">{no3_val:.1f} mg/L</span>
              </div>
            </div>
          </div>
        </div>
        """
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_whatsapp_card(
    row: dict | pd.Series,
    status: dict,
    decision: dict,
    risk_prob: float | None,
    shading_pct_val: float,
) -> None:
    """Render an authentic 6h advance WhatsApp farm-manager alert card during warnings/crises."""
    wa = build_whatsapp_alert_data(row, status, decision, risk_prob, shading_pct_val)
    head_cls = "av-wa-headline av-wa-crit" if wa["is_critical"] else "av-wa-headline"
    risk_chip = (
        f'<span class="av-wa-chip"><span dir="ltr" class="av-ltr">6h Risk: {risk_prob * 100:.0f}%</span></span>'
        if risk_prob is not None
        else ""
    )
    action_items = "".join(f"<li>{bidi_html(act)}</li>" for act in wa["actions"])

    html_block = _clean_html(
        f"""
        <div class="av-wa-shell">
          <div class="av-wa-topbar">
            <div class="av-wa-brand">
              <span class="av-wa-avatar">🤖</span>
              <span>{bidi_html(T["wa_header"])}</span>
            </div>
            <span class="av-wa-tag">{bidi_html(T["wa_badge"])}</span>
          </div>
          <div class="av-wa-canvas">
            <div class="av-wa-bubble">
              <div class="{head_cls}">{bidi_html(wa["headline"])}</div>
              <div class="av-wa-metrics">
                <span class="av-wa-chip"><span dir="ltr" class="av-ltr">DO: {float(row["do_mg_l"]):.2f} mg/L</span></span>
                <span class="av-wa-chip"><span dir="ltr" class="av-ltr">Temp: {float(row["temp_c"]):.1f}°C</span></span>
                <span class="av-wa-chip"><span dir="ltr" class="av-ltr">TAN: {float(row["tan_mg_l"]):.2f} mg/L</span></span>
                <span class="av-wa-chip"><span dir="ltr" class="av-ltr">NH₃: {float(row.get("nh3_mg_l", 0.0)):.3f} mg/L</span></span>
                {risk_chip}
              </div>
              <div class="av-wa-act-hdr">{bidi_html(T["wa_actions_title"])}</div>
              <ol class="av-wa-list">{action_items}</ol>
              <div class="av-wa-foot">
                <span>{bidi_html(T["wa_lead"])}</span>
                <span dir="ltr" class="av-ltr">✓✓ WhatsApp</span>
              </div>
            </div>
          </div>
        </div>
        """
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_operational_impact(impact: dict[str, float]) -> None:
    """Render 3 transparent 'With DSS vs. Without DSS' value cards + simulation notice."""
    daily_kwh_str = ltr(f"{impact['daily_pv_kwh']:.0f} kWh/d")
    monthly_kwh_str = ltr(f"~{impact['monthly_pv_kwh']:,.0f} kWh/mo")
    horizon_saved_str = ltr(f"{impact['horizon_feed_saved_kg']:.1f} kg")
    current_saved_str = ltr(f"{impact['current_feed_saved_kg']:.1f} kg/d")
    biomass_str = ltr(f"{impact['protected_biomass_kg']:,.0f} kg")
    lead_str = ltr("6h")

    html_block = _clean_html(
        f"""
        <div class="av-impact-shell">
          <div class="av-impact-title">📊 {bidi_html(T["impact_title"])}</div>
          <div class="av-impact-grid">
            <div class="av-impact-card">
              <div class="av-impact-kicker">⚡ {bidi_html(T["impact_pv_title"])}</div>
              <div class="av-impact-val">{bidi_html(daily_kwh_str)}</div>
              <div class="av-impact-meta">
                {bidi_html(T["impact_pv_mo"])}: <strong>{bidi_html(monthly_kwh_str)}</strong><br/>
                {bidi_html(T["impact_pv_sub"])}
              </div>
            </div>
            <div class="av-impact-card">
              <div class="av-impact-kicker">🍽️ {bidi_html(T["impact_feed_title"])}</div>
              <div class="av-impact-val">{bidi_html(horizon_saved_str)}</div>
              <div class="av-impact-meta">
                {bidi_html(T["impact_feed_now"])}: <strong>{bidi_html(current_saved_str)}</strong><br/>
                {bidi_html(T["impact_feed_sub"].format(days=ltr(str(impact["sim_days"]))))}
              </div>
            </div>
            <div class="av-impact-card">
              <div class="av-impact-kicker">🛡️ {bidi_html(T["impact_bio_title"])}</div>
              <div class="av-impact-val">{bidi_html(biomass_str)} · {bidi_html(lead_str)}</div>
              <div class="av-impact-meta">
                {bidi_html(T["impact_bio_sub"])}<br/>
                {bidi_html(T["impact_bio_vs"])}
              </div>
            </div>
          </div>
          <div class="av-impact-notice">{bidi_html(T["impact_notice"])}</div>
        </div>
        """
    )
    st.markdown(html_block, unsafe_allow_html=True)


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
    index=int(st.session_state["_mode_idx"]),
    format_func=lambda i: T["modes"][i],
    key=f"w_mode_idx_{lang}",
)
st.session_state["_mode_idx"] = mode_idx

shading_pct = st.sidebar.slider(
    T["shading"], 0, 90, int(st.session_state["_shading_pct"]), step=5, key=f"w_shading_pct_{lang}"
)
salinity_ppt = st.sidebar.slider(
    T["salinity"], 0.5, 15.0, float(st.session_state["_salinity_ppt"]), step=0.5, key=f"w_salinity_ppt_{lang}"
)
mullet_kg = st.sidebar.slider(
    T["mullet"], 500, 5000, int(st.session_state["_mullet_kg"]), step=250, key=f"w_mullet_kg_{lang}"
)
prawn_kg = st.sidebar.slider(
    T["prawn"], 50, 1000, int(st.session_state["_prawn_kg"]), step=50, key=f"w_prawn_kg_{lang}"
)
st.session_state["_shading_pct"] = shading_pct
st.session_state["_salinity_ppt"] = salinity_ppt
st.session_state["_mullet_kg"] = mullet_kg
st.session_state["_prawn_kg"] = prawn_kg

thresholds = WaterQualityThresholds()

# MODE 1: Real CSV Upload
if mode_idx == 1:
    st.session_state.setdefault("use_sample_csv", False)
    st.session_state.setdefault("last_uploaded_sig", None)

    uploaded = st.sidebar.file_uploader(T["csv_upload"], type=["csv"], key="av_csv_uploader")
    if uploaded is not None:
        sig = (uploaded.name, getattr(uploaded, "size", 0))
        if sig != st.session_state["last_uploaded_sig"]:
            st.session_state["last_uploaded_sig"] = sig
            st.session_state["use_sample_csv"] = False

    if st.sidebar.button(
        T["load_sample_btn"],
        key="sidebar_load_sample_csv",
        use_container_width=True,
        type="primary" if st.session_state["use_sample_csv"] else "secondary",
    ):
        st.session_state["use_sample_csv"] = True
        st.rerun()

    stress_opts_keys = ["None", "night_hypoxia", "biofilter_failure", "sensor_spike"]
    cur_stress = st.session_state["_csv_stress"]
    stress_idx = stress_opts_keys.index(cur_stress) if cur_stress in stress_opts_keys else 0
    stress_choice = st.sidebar.selectbox(
        T["csv_stress"],
        options=stress_opts_keys,
        index=stress_idx,
        format_func=lambda k: T["stress_labels"][k],
        key=f"w_csv_stress_{lang}",
    )
    st.session_state["_csv_stress"] = stress_choice
    render_sticky_header(T["csv_title"])

    use_sample = bool(st.session_state["use_sample_csv"])
    if uploaded is None and not use_sample:
        st.markdown(
            f'<div class="av-decision-card"><div class="av-decision-reason">{bidi_html(T["csv_info"])}</div></div>',
            unsafe_allow_html=True,
        )
        if st.button(
            T["load_sample_btn"],
            key="main_load_sample_csv",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["use_sample_csv"] = True
            st.rerun()
        st.stop()

    cfg = PondConfig(
        shading_pct=shading_pct,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=float(mullet_kg),
        prawn_biomass_kg=float(prawn_kg),
    )
    if use_sample or uploaded is None:
        raw = load_real_pond_csv(str(SAMPLE_CSV_PATH), default_salinity_ppt=salinity_ppt, shading_pct=shading_pct)
        dataset_badge = T["csv_sample_badge"]
    else:
        raw = load_real_pond_csv(uploaded, default_salinity_ppt=salinity_ppt, shading_pct=shading_pct)
        dataset_badge = T["csv_upload_badge"].format(rows=ltr(str(len(raw))))

    if stress_choice != "None":
        raw = inject_stress_test_event(raw, scenario=stress_choice)
    feat = engineer_features(raw)

    repaired_count = int(feat["sensor_quality_flag"].sum())
    cleaned_badge = T["csv_cleaned_badge"].format(n=ltr(str(repaired_count)))
    st.markdown(
        _clean_html(
            f"""
            <div class="av-csv-banner">
              <strong>{bidi_html(dataset_badge)}</strong><br/>
              {bidi_html(cleaned_badge)}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if stress_choice != "None" and len(feat) >= 10:
        s_idx = int(np.clip(len(feat) * 0.75, 1, len(feat) - 9))
        if stress_choice == "night_hypoxia":
            default_csv_idx = int(feat["do_mg_l"].iloc[s_idx : s_idx + 8].idxmin())
        elif stress_choice == "biofilter_failure":
            default_csv_idx = int(feat["tan_mg_l"].iloc[s_idx : s_idx + 8].idxmax())
        else:
            default_csv_idx = s_idx
    else:
        default_csv_idx = max(len(feat) - 1, 0)

    csv_hour_idx = st.slider(
        T["csv_hour_slider"],
        0,
        max(len(feat) - 1, 1),
        default_csv_idx,
        key=f"csv_hour_{stress_choice}_{use_sample}_{len(feat)}",
    )
    latest = feat.iloc[csv_hour_idx]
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

    if status["severity"] in {"WARNING", "CRITICAL"}:
        render_whatsapp_card(latest, status, decision, None, shading_pct)

    st.subheader(T["csv_chart_title"])
    fig_csv = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(ltr("DO & TAN (mg/L)"), ltr("NH₃ (mg/L)")),
    )
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["do_mg_l"], name="DO (mg/L)", line=dict(color="#38bdf8", width=2.3)), row=1, col=1)
    repaired_rows = feat[feat["sensor_quality_flag"]]
    if not repaired_rows.empty:
        fig_csv.add_trace(
            go.Scatter(
                x=repaired_rows["timestamp"],
                y=repaired_rows["do_mg_l"],
                mode="markers",
                name=T["csv_trace_repair"],
                marker=dict(color="#f59e0b", size=8, symbol="diamond"),
            ),
            row=1,
            col=1,
        )
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#34d399", width=2.2)), row=1, col=1)
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["nh3_mg_l"], name="NH₃ (mg/L)", line=dict(color="#ef4444", width=2.2)), row=2, col=1)
    fig_csv.add_hline(y=thresholds.nh3_critical_mg_l, line_dash="dash", line_color="#ef4444", row=2, col=1)
    fig_csv.add_vline(x=latest["timestamp"], line_dash="dot", line_color="rgba(148,163,184,0.75)")
    st.plotly_chart(style_fig(fig_csv, 430), use_container_width=True, config=PLOTLY_CONFIG)
    render_decisions_panel(status, decision, sev_display)
    st.stop()

# MODE 0 (Hybrid Live Weather) or MODE 2 (Offline Synthetic)
days = st.sidebar.slider(
    T["days"], 30, 90, int(st.session_state["_days"]), step=15, key=f"w_days_{lang}"
)
inject_events = st.sidebar.checkbox(
    T["inject"], value=bool(st.session_state["_inject_events"]), key=f"w_inject_events_{lang}"
)
st.session_state["_days"] = days
st.session_state["_inject_events"] = inject_events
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
    st.session_state.setdefault("active_scenario", "baseline")
    st.markdown(
        f'<div class="av-scenario-kicker">⚡ {bidi_html(T["scenario_kicker"])}</div>',
        unsafe_allow_html=True,
    )
    scenario_keys = ["baseline", "heatwave_44c", "night_hypoxia_0300", "biofilter_fault"]
    with st.container(key="av_scenario_pills"):
        p_cols = st.columns(4, gap="small")
        for idx, sc_key in enumerate(scenario_keys):
            with p_cols[idx]:
                is_active = st.session_state["active_scenario"] == sc_key
                if st.button(
                    T["scenarios"][sc_key],
                    key=f"scenario_pill_{sc_key}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["active_scenario"] = sc_key
                    st.rerun()

    active_scenario = st.session_state["active_scenario"]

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
    base_row = merged_tail.iloc[hour_idx]
    current_row, current_risk, open_pond_temp_c = compute_scenario_state(
        base_row, unshaded_feat, cfg, active_scenario
    )

    status = evaluate_pond_status(current_row, thresholds, lang=lang)
    decision = recommend_feeding_and_recirculation(
        current_row, cfg, thresholds, hypoxia_prob_6h=current_risk, lang=lang
    )
    sev_display = T["severity_map"][status["severity"]]
    avg_daily_kwh = float(feat["pv_power_kw"].sum() / max(len(feat) / 24.0, 1.0))

    render_digital_twin(
        current_row,
        status,
        decision,
        cfg,
        open_pond_temp_c,
        sev_display,
        T["scenarios"][active_scenario],
    )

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

    if active_scenario != "baseline" or status["severity"] in {"WARNING", "CRITICAL"} or current_risk >= 0.65:
        render_whatsapp_card(current_row, status, decision, current_risk, shading_pct)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        window_start = max(0, hour_idx - 72)
        window_df = build_scenario_chart_window(
            merged_tail.iloc[window_start : hour_idx + 1],
            current_row,
            active_scenario,
        )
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

    impact = compute_operational_impact(feat, merged_tail, cfg, decision, thresholds)
    render_operational_impact(impact)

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
