"""Interactive Bilingual (EN/HE) Industrial SCADA Monitoring & Control System for AquaVoltaics."""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SAMPLE_CSV_PATH = ROOT_DIR / "data" / "sample_real_pond.csv"
COMPONENTS_DIR = Path(__file__).resolve().parent / "components"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aquavoltaics.auth_autonomy import (
    DEFAULT_POND_ID,
    DEFAULT_POND_SPEC,
    VECTOR_ICON_IDS,
    SafetyLimits,
    build_command_log_record,
    can_save_custom_pond,
    generate_salt,
    has_saved_operator_profile,
    hash_access_secret,
    pond_differs_from_default,
    pond_spec_to_config,
    resolve_autonomy_control,
    validate_custom_pond_name,
    validate_pattern_code,
    validate_pin_code,
    verify_access_secret,
)
from aquavoltaics.climate_solar import estimate_solar_pv_power_kw, fetch_open_meteo_hourly
from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)
from aquavoltaics.features import create_early_warning_targets, engineer_features
from aquavoltaics.models import train_anomaly_detector, train_early_warning_model
from aquavoltaics.real_data_loader import inject_stress_test_event, load_real_pond_csv
from aquavoltaics.scenarios import (
    SCADA_METRIC_COLS,
    SCENARIO_KEYS,
    apply_test_scenario,
    build_alarm_log_entries,
    build_scenario_window,
    compute_24h_sensor_summary,
    compute_operational_summary,
)
from aquavoltaics.simulator import simulate_multiloop_pond

st.set_page_config(
    page_title="AquaVoltaics — Monitoring & Control System",
    layout="wide",
    initial_sidebar_state="auto",
)

_storage_bridge_comp = components.declare_component(
    "av_storage_bridge", path=str(COMPONENTS_DIR / "storage_bridge")
)
_auth_pad_comp = components.declare_component(
    "av_auth_pad", path=str(COMPONENTS_DIR / "auth_pad")
)

LRI = "\u2066"
PDI = "\u2069"
NBSP = "\u00A0"
NBHY = "\u2011"
_LRI_RE = re.compile(r"\u2066([^\u2069]*)\u2069")


def ltr(value: str, nb: bool = True) -> str:
    """Wrap numbers, units, ranges, or English terms with Unicode LTR isolate marks."""
    clean = value.replace(" ", NBSP).replace("-", NBHY) if nb else value
    return f"{LRI}{clean}{PDI}"


def bidi_html(text: str) -> str:
    """Escape text safely and turn LTR-isolated spans into explicit <span dir="ltr"> tags."""
    escaped = html_lib.escape(text)
    return _LRI_RE.sub(r'<span dir="ltr" class="av-ltr">\1</span>', escaped)


VECTOR_ICON_SVGS: dict[str, str] = {
    "water": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3s6 6.8 6 11a6 6 0 1 1-12 0c0-4.2 6-11 6-11z"/></svg>',
    "solar": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M2 12h3M19 12h3M4.9 19.1L7 17M17 7l2.1-2.1"/></svg>',
    "filter": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="3 4 21 4 14 13 14 20 10 18 10 13 3 4"/></svg>',
    "oxygen": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="9.5" cy="12" r="5"/><circle cx="17.5" cy="8.5" r="2.5"/><circle cx="17" cy="16.5" r="2"/></svg>',
    "controller": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 9h6v6H9zM9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/></svg>',
    "lab": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3h6M10 3v5l-5 9a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-9V3"/><path d="M7 15h10"/></svg>',
    "telemetry": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 17l4-5"/><circle cx="12" cy="17" r="1.5"/></svg>',
    "system": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>',
}


TEXT = {
    "en": {
        "title": "AquaVoltaics — Monitoring & Control System",
        "csv_title": "AquaVoltaics — Field Telemetry Analyzer",
        "controls_header": "System Controls",
        "saved_ponds_hdr": "Saved Ponds",
        "mode_label": "Telemetry Source",
        "modes": [
            "Live Operation: Local Climate Feed + Facility Model",
            "Field CSV Upload & Stress Testing",
            "Offline Summer Profile",
        ],
        "shading": "Solar Canopy Shading (%)",
        "salinity": "Water Salinity (ppt)",
        "mullet": "Mullet Biomass (kg)",
        "prawn": "Macrobrachium Biomass (kg)",
        "days": "Simulation Horizon (days)",
        "inject": "Include Stress & Sensor Fault Events",
        "weather_live": "Regional Arava Climate Station (30.7700°N, 35.2862°E)",
        "weather_offline": "Standard Arava Summer Profile (Offline)",
        "caption_prefix": "Climate Source",
        "caption_chem": "Standard Water Chemistry & Gas Equilibrium Engine",
        "source_mode_sim": "Mode: Simulation",
        "source_mode_csv": "Mode: Real Telemetry (CSV)",
        "active_pond_prefix": "Active Pond",
        "custom_dims_badge": "Custom Dimensions",
        "default_dims_badge": "Default Configuration",
        "tabs": [
            "Overview & Control",
            "Solar & Power Yield",
            "Forecast & Alerts",
            "Nitrogen & Filtration",
            "Settings & Ponds",
        ],
        "hour_slider": "Inspect Operating Hour",
        "kpi_do": "Dissolved Oxygen",
        "kpi_temp": "Water Temperature",
        "kpi_tan": "Total Ammonia (TAN)",
        "kpi_risk": "Hypoxia Probability (6h)",
        "kpi_pv": "Solar Output",
        "sat": "sat",
        "shade_short": "Shade",
        "now": "Current",
        "decisions_title": "Automated Control Outputs",
        "status_label": "System State",
        "severity_map": {"OK": "NOMINAL", "INFO": "NOTICE", "WARNING": "WARNING", "CRITICAL": "CRITICAL", "CMD": "COMMAND"},
        "feed_ctrl": "Auto-Feeder Setpoint",
        "recirc_ctrl": "Recirculation Loop Setpoint",
        "chart_do_temp": "Dissolved Oxygen (mg/L) & Water Temperature (°C)",
        "chart_tan_kpi": "Total Ammonia TAN (mg/L) vs. 1.5 mg/L Target",
        "solar_sub": "Covered Facility vs. Unshaded Pond & Electrical Yield",
        "peak_cool": "Peak Water Cooling",
        "vs_open": "vs. Unshaded Pond",
        "ph_swing": "Algal pH Swing Reduction",
        "suppressed": "Bloom Suppression",
        "pv_yield": "Daily Solar Output",
        "peak": "Peak",
        "chart_temp_cmp": "Water Temperature (°C): Solar Canopy vs. Open Pond",
        "chart_pv_kw": "Hourly Solar PV Power Output (kW)",
        "ai_sub": "Early-Warning Forecast Performance & Sensor Integrity Validation",
        "hyp_pr": "6h Oxygen Drop Precision Score",
        "hyp_roc": "Oxygen Drop Discrimination Score",
        "tan_pr": "6h Ammonia Surge Precision Score",
        "iso_kpi": "Sensor Fault Detection Rate",
        "recall_lbl": "Detection",
        "precision_lbl": "Precision",
        "flagged_lbl": "Flagged",
        "chart_ai_do": "Measured Dissolved Oxygen (mg/L) — Validation Window",
        "chart_ai_prob": "Predicted 6-Hour Oxygen Drop Probability",
        "feat_imp_title": "Primary Contributing Process Variables",
        "n_sub": "Biological Filtration Performance & Nitrogen Cycle (TAN → NO₃ / NH₃)",
        "chart_n_top": "Total Ammonia TAN (mg/L) & Nitrate NO₃ (mg/L)",
        "chart_n_bot": "Biofilter Health Ratio (NO₃ / TAN)",
        "csv_upload": "Upload Pond Telemetry CSV",
        "csv_stress": "Stress-Test Scenario Injection",
        "csv_info": (
            "Upload any pond sensor CSV (temperature, dissolved_oxygen, ph, ammonia, nitrate) "
            "or load the built-in 7-day sample file to run causal cleaning, unionized NH₃ calculation, "
            "SCADA sensor diagnostics, and control setpoint validation."
        ),
        "csv_chart_title": "Cleaned Telemetry & Unionized Ammonia (NH₃)",
        "csv_tabs_notice": "Solar canopy comparison and 6-hour early-warning model validation are active in Simulation mode. Inspect live uploaded or sample telemetry in Overview & Control and Nitrogen & Filtration.",
        "unit_kg_day": "kg/day",
        "unit_m3_hr": "m³/hr",
        "trace_open_pond": "Open Pond (0%)",
        "trace_shaded_pond": "Solar Canopy",
        "trace_pv_kw": "PV Output (kW)",
        "trace_actual_do": "Measured DO (mg/L)",
        "trace_hypoxia_prob": "6h Drop Probability",
        "zoom_btn": "Zoom",
        "zoom_reset": "Reset",
        "zoom_close": "Close",
        "zoom_hint": "Pinch to zoom · Drag to pan · Double-tap to reset",
        "zoom_default_title": "Chart View",
        "scenario_kicker": "Test Scenario Selector",
        "scenarios": {
            "baseline": "Routine Operation",
            "heatwave_44c": "Extreme Heat Load",
            "night_hypoxia_0300": "Nighttime Oxygen Drop",
            "biofilter_fault": "Biofilter Overload",
        },
        "hmi_title": "Facility Process Cross-Section — Pixel HMI",
        "hmi_solar_lbl": "Solar Array",
        "hmi_pond_lbl": "Growth Tank",
        "hmi_feeder_lbl": "Auto-Feeder",
        "hmi_bio_lbl": "Recirculation & Biofilter",
        "hmi_shade": "Shade",
        "hmi_feed_rate": "Feed Rate",
        "hmi_cooling": "Cooling",
        "hmi_feeder_active": "ACTIVE",
        "hmi_feeder_throttled": "REDUCED",
        "hmi_feeder_halted": "STOPPED",
        "hmi_bio_nominal": "NOMINAL",
        "hmi_bio_boost": "BOOSTED",
        "hmi_bio_overload": "HIGH LOAD",
        "scada_table_title": "24-Hour Sensor Diagnostics & Threshold Matrix",
        "scada_metric_hdr": "24h Stat",
        "scada_rows": {
            "current": "Current",
            "min": "Min",
            "avg": "Avg",
            "max": "Max",
        },
        "scada_cols": {
            "do_mg_l": "DO (mg/L)",
            "temp_c": "Temp (°C)",
            "tan_mg_l": "TAN (mg/L)",
            "nh3_mg_l": "NH₃ (mg/L)",
            "nitrate_mg_l": "NO₃ (mg/L)",
            "ph": "pH",
            "pv_power_kw": "Solar (kW)",
        },
        "alarm_log_title": "SCADA Command & Alarm Log",
        "alarm_cols": {
            "severity": "Level",
            "timestamp": "Time",
            "pond": "Pond",
            "operator": "Operator",
            "autonomy": "Autonomy",
            "finding": "Finding / Event",
            "action": "Action Executed / Recommended",
        },
        "impact_title": "Physical Operational Output",
        "impact_pv_title": "Daily Solar Generation",
        "impact_pv_sub": "Canopy array vs. 0 kWh/d unshaded",
        "impact_pv_mo": "Monthly est.",
        "impact_feed_title": "Stress Feed Adjustment",
        "impact_feed_sub": "Withheld across {days}-day run",
        "impact_feed_now": "Current day adjustment",
        "impact_bio_title": "Early-Warning Protection Window",
        "impact_bio_sub": "6h advance notice before threshold breach",
        "impact_bio_vs": "vs. 0h reactive response",
        "impact_notice_sim": "Operating Source: Facility Simulation — physical quantities derived strictly from the climate feed, pond dimensions, and biological controller rules (no proprietary data).",
        "impact_notice_csv": "Operating Source: Real Field Telemetry (CSV) — causal cleaning and physical calculations applied directly to uploaded measurements.",
        "load_sample_btn": "Load Sample Telemetry",
        "csv_sample_badge": "Loaded built-in 7-day sample file (168 hourly rows · 3 embedded sensor faults)",
        "csv_upload_badge": "Loaded uploaded CSV ({rows} hourly rows)",
        "csv_cleaned_badge": "Causal cleaning repaired {n} faulty sensor readings (forward-fill only)",
        "csv_hour_slider": "Inspect Telemetry Hour",
        "csv_trace_repair": "Causal Repair (ffill)",
        "stress_labels": {
            "None": "None",
            "night_hypoxia": "Nighttime Oxygen Drop",
            "biofilter_failure": "Biofilter Overload",
            "sensor_spike": "Sensor Spike Fault",
        },
        # Settings & Ponds Tab
        "settings_title": "Facility Settings, Custom Ponds & Operator Control",
        "pond_form_title": "Custom Pond Dimensions & Parameters",
        "pond_name_lbl": "Pond Name (required for custom dimensions)",
        "pond_name_ph": "e.g. Pond 1, Pond 2",
        "pond_area_lbl": "Surface Area (m²)",
        "pond_depth_lbl": "Average Depth (m)",
        "pond_direct_vol_chk": "Enter Direct Volume (m³) Override",
        "pond_vol_lbl": "Pond Volume (m³)",
        "pond_vol_derived": "Derived Pond Volume",
        "pond_recirc_lbl": "Nominal Recirculation (m³/hr)",
        "pond_save_btn": "Save & Activate Pond",
        "pond_reset_btn": "Activate Default Simulation",
        "pond_err_name": "Please enter a pond name when parameters differ from the default simulation.",
        "pond_saved_msg": "Saved and activated pond: {name}",
        "pond_user_req_info": "To save a pond with custom dimensions so it persists across future visits, please sign in or create a user profile (via the User menu in the top bar or Section B below).",
        "pond_err_user_req": "Sign in or save a user profile first to save custom pond '{name}' permanently. Use the User menu in the top bar (or Section B below) — once signed in, '{name}' will be saved automatically.",
        "pond_pending_banner": "Pending custom pond '{name}' — sign in or save your user profile to store it permanently.",
        "pond_auto_saved_msg": "Signed in & permanently saved custom pond: {name}",
        "topbar_user_guest": "👤 User",
        "topbar_user_signin": "🔑 Sign In",
        "topbar_status_guest": "Guest (Not Saved)",
        "topbar_saved_ponds_cnt": "Saved custom ponds: {n}",
        "topbar_quick_setup_hint": "Enter your name and set a 4-digit PIN or 3×3 pattern to save your user profile & custom ponds in this browser.",
        "topbar_new_or_edit": "New / Edit User",
        "topbar_back_signin": "Back to Sign In",
        "topbar_edit_profile": "Edit Profile / Code",
        "topbar_lock_btn": "Lock / Sign Out",
        "auth_err_name_req": "Please enter a username before saving an access code.",
        "topbar_signin_hint": "Enter your PIN or 3×3 pattern for quick sign-in:",
        "op_section_title": "Operator Profile, Access Code & Autonomy Level",
        "op_mode_edit": "Edit Profile & Code",
        "op_mode_login": "Sign In as Existing Operator",
        "op_code_none": "No Access Code Set",
        "op_code_pin": "4-Digit PIN Configured",
        "op_code_pattern": "3x3 Pattern Configured",
        "op_perm_ro": "Read-Only",
        "op_perm_auth": "Authenticated for Commands",
        "op_lock_btn": "Lock Session",
        "op_name_lbl": "Operator Full Name / Alias",
        "op_name_ph": "Operator Name",
        "op_upload_photo": "Upload Profile Photo",
        "op_remove_photo": "Remove Photo",
        "op_icons_hdr": "Minimalist Vector Emblem (2x4)",
        "op_icon_names": {
            "water": "Water",
            "solar": "Solar",
            "filter": "Filter",
            "oxygen": "Oxygen",
            "controller": "Controller",
            "lab": "Lab",
            "telemetry": "Gauge",
            "system": "Loop",
        },
        "op_default_name": "Control Operator",
        "op_unauth_name": "Read-Only Session",
        "icon_btn_select": "Select",
        "icon_btn_selected": "Active",
        "override_recirc_note": "Recirculation held at emergency/safe flow during Manual Override.",
        "pad_pin_tab": "4-Digit PIN",
        "pad_pattern_tab": "3x3 Pattern",
        "pad_clear": "Clear",
        "pad_del": "Delete",
        "pad_back": "Back",
        "pad_prompt_set_pin": "Enter new 4-digit PIN",
        "pad_prompt_set_pat": "Draw new pattern (min 4 points)",
        "pad_prompt_ver_pin": "Enter 4-digit PIN to authenticate",
        "pad_prompt_ver_pat": "Draw 3x3 pattern to authenticate",
        "pad_min_pts": "Connect at least 4 points",
        "pad_captured": "Code captured",
        "auth_set_ok": "Access code saved and session authenticated.",
        "auth_login_ok": "Operator authenticated for actuator commands.",
        "auth_login_err": "Invalid PIN or pattern. Session remains Read-Only.",
        "auth_no_code": "No access code configured yet. Switch to Edit Profile & Code to set a PIN or 3x3 pattern.",
        "autonomy_hdr": "Autonomy Level (1–3) & PLC Safety Envelope",
        "autonomy_levels": {
            1: "Level 1 — Monitor & Recommend Only (Advisory; no commands sent)",
            2: "Level 2 — Operator-Confirmed Execution (Requires PIN/Pattern authentication)",
            3: "Level 3 — Autonomous Closed-Loop Within Safety Limits (+ Hard PLC DO < 4.0 mg/L rule)",
        },
        "bounds_hdr": "Level 3 Safety Envelope Limits",
        "bound_feed_min": "Min Feed (%)",
        "bound_feed_max": "Max Feed (%)",
        "bound_recirc_min": "Min Recirculation (%)",
        "bound_recirc_max": "Max Recirculation (%)",
        "plc_rule_note": "Hard PLC Interlock: When DO < 4.0 mg/L, feed is forced to 0% and recirculation >= 115% across all modes.",
        "ctrl_bar_title": "Actuator Command & Autonomy State",
        "approve_cmd_btn": "Approve & Send Command to Controller",
        "approve_locked_msg": "Operator verification (PIN or 3x3 pattern) in Settings & Ponds is required before dispatching commands.",
        "override_btn_engage": "Manual Override / Emergency Stop",
        "override_btn_release": "Release Manual Override",
        "override_active_msg": "MANUAL OVERRIDE ACTIVE: Feeding locked at 0% (Emergency Stop).",
        "plc_active_msg": "HARD PLC SAFETY INTERLOCK ACTIVE (DO < 4.0 mg/L): Feeding forced to 0%, Recirculation boosted.",
        "lvl1_advisory_msg": "Level 1 (Advisory Only): Recommendations displayed without sending actuator commands.",
        "lvl2_dispatched_msg": "Command approved and dispatched by {op}: Feed {feed} kg/d ({fp}%), Recirculation {rec} m³/hr ({rp}%).",
        "lvl2_pending_msg": "Awaiting operator approval to dispatch recommended setpoints.",
        "lvl3_auto_msg": "Level 3 Closed-Loop Active: Applied Feed {feed} kg/d ({fp}%), Recirculation {rec} m³/hr ({rp}%).",
        "lvl_short": "L{lvl}",
    },
    "he": {
        "title": f"{ltr('AquaVoltaics')} — מערכת ניטור ובקרה",
        "csv_title": f"{ltr('AquaVoltaics')} — ניתוח קובץ מדידות ובקרה",
        "controls_header": "בקרת מערכת",
        "saved_ponds_hdr": "בריכות שמורות",
        "mode_label": "מקור נתונים",
        "modes": [
            "בקרה חיה: נתוני אקלים מקומיים + סימולטור מתקן",
            f"טעינת קובץ מדידות {ltr('(CSV)')} ובדיקת עומס",
            "סימולציית קיץ מלאה (מצב לא מקוון)",
        ],
        "shading": f"אחוז הצללה סולארית {ltr('(%)')}",
        "salinity": f"מליחות מים {ltr('(ppt)')}",
        "mullet": "ביומסת בורי (ק״ג)",
        "prawn": "ביומסת מקרוברכיום (ק״ג)",
        "days": "אופק סימולציה (ימים)",
        "inject": "כלול אירועי עקה ותקלות רגש",
        "weather_live": f"תחנת אקלים אזורית — הערבה · {ltr('30.7700°N, 35.2862°E')}",
        "weather_offline": "פרופיל קיץ מדברי מובנה (לא מקוון)",
        "caption_prefix": "מקור נתוני סביבה",
        "caption_chem": "חישובי כימיית מים ומסיסות חמצן תקניים",
        "source_mode_sim": "מצב: סימולציה",
        "source_mode_csv": f"מצב: נתוני מדידה אמיתיים {ltr('(CSV)')}",
        "active_pond_prefix": "בריכה פעילה",
        "custom_dims_badge": "מידות מותאמות",
        "default_dims_badge": "ברירת מחדל",
        "tabs": [
            "מבט כללי ובקרה",
            "אנרגיה וקירוי סולארי",
            "תחזית והתרעות",
            "מעגל החנקן והסינון",
            "הגדרות ובריכות",
        ],
        "hour_slider": "בחר שעת תפעול לבדיקה",
        "kpi_do": "חמצן מומס",
        "kpi_temp": "טמפרטורת מים",
        "kpi_tan": "אמוניה כללית",
        "kpi_risk": f"הסתברות ירידת חמצן ({ltr('6')} שעות)",
        "kpi_pv": "תפוקה סולארית",
        "sat": "רוויה",
        "shade_short": "הצללה",
        "now": "כרגע",
        "decisions_title": "פקודות בקרה",
        "status_label": "מצב מערכת",
        "severity_map": {"OK": "תקין", "INFO": "לידיעה", "WARNING": "אזהרה", "CRITICAL": "קריטי", "CMD": "פקודה"},
        "feed_ctrl": "נקודת עבודה — מאכיל אוטומטי",
        "recirc_ctrl": "נקודת עבודה — סחרור מים",
        "chart_do_temp": f"חמצן מומס {ltr('(mg/L)')} וטמפרטורת מים {ltr('(°C)')}",
        "chart_tan_kpi": f"אמוניה כללית מול סף יעד {ltr('1.5 mg/L')}",
        "solar_sub": "השוואת מתקן מקורה מול בריכה חשופה ותפוקה חשמלית",
        "peak_cool": "קירור שיא במים",
        "vs_open": "מול בריכה חשופה",
        "ph_swing": f"צמצום תנודות {ltr('pH')} מאצות",
        "suppressed": "דיכוי פריחת אצות",
        "pv_yield": "תפוקה סולארית יומית",
        "peak": "שיא",
        "chart_temp_cmp": f"טמפרטורת מים {ltr('(°C)')}: קירוי סולארי מול בריכה חשופה",
        "chart_pv_kw": f"הספק חשמל סולארי שעתי {ltr('(kW)')}",
        "ai_sub": "ביצועי תחזית מוקדמת ובקרת אמינות רגשים",
        "hyp_pr": f"דיוק חיזוי ירידת חמצן ({ltr('6')} שעות)",
        "hyp_roc": "מדד הפרדה לירידת חמצן",
        "tan_pr": f"דיוק חיזוי עליית אמוניה ({ltr('6')} שעות)",
        "iso_kpi": "שיעור זיהוי תקלות רגש",
        "recall_lbl": "שיעור גילוי",
        "precision_lbl": "דיוק",
        "flagged_lbl": "חריגות",
        "chart_ai_do": f"חמצן מומס בפועל {ltr('(mg/L)')} בתקופת הבחינה",
        "chart_ai_prob": f"הסתברות לירידת חמצן {ltr('6')} שעות מראש",
        "feat_imp_title": "משתני תהליך עיקריים המשפיעים על התחזית",
        "n_sub": f"ביצועי סינון ביולוגי, ניטריפיקציה ומעגל אקוופוניקה {ltr('(TAN → NO₃ / NH₃)')}",
        "chart_n_top": f"אמוניה כללית {ltr('(TAN)')} וחנקות {ltr('(NO₃)')}",
        "chart_n_bot": f"מדד בריאות הפילטר הביולוגי {ltr('(NO₃ / TAN)')}",
        "csv_upload": f"טעינת קובץ מדידות {ltr('(CSV)')}",
        "csv_stress": "הזרקת תרחיש עומס לבדיקה",
        "csv_info": (
            f"טען קובץ {ltr('CSV')} של מדידות מתקן (טמפרטורה, חמצן מומס, חומציות, אמוניה וחנקות) "
            f"או טען את קובץ הדוגמה המובנה להרצת ניקוי סיבתי, חישוב {ltr('NH₃')} והפקת פקודות בקרה."
        ),
        "csv_chart_title": f"נתוני מדידות נקיים וחישוב אמוניה רעילה {ltr('(NH₃)')}",
        "csv_tabs_notice": f"גרפי השוואה סולארית ובחינת תחזית מוקדמת פעילים במצב סימולציה. ניתן לצפות במדידות ה-{ltr('CSV')} בטאבים מבט כללי ובקרה ומעגל החנקן והסינון.",
        "unit_kg_day": "ק״ג/יום",
        "unit_m3_hr": "מ״ק/שעה",
        "trace_open_pond": f"בריכה חשופה {ltr('(0%)')}",
        "trace_shaded_pond": "קירוי סולארי",
        "trace_pv_kw": f"הספק סולארי {ltr('(kW)')}",
        "trace_actual_do": f"חמצן בפועל {ltr('(mg/L)')}",
        "trace_hypoxia_prob": f"הסתברות ירידה ({ltr('6h')})",
        "zoom_btn": "הגדל",
        "zoom_reset": "איפוס",
        "zoom_close": "סגור",
        "zoom_hint": "צביטה ב-2 אצבעות לזום · גרירה להזזה · לחיצה כפולה לאיפוס",
        "zoom_default_title": "תצוגת גרף",
        "scenario_kicker": "בורר תרחישי בדיקה",
        "scenarios": {
            "baseline": "פעולה שגרתית",
            "heatwave_44c": "עומס חום קיצוני",
            "night_hypoxia_0300": "ירידת חמצן לילית",
            "biofilter_fault": "עומס על הפילטר הביולוגי",
        },
        "hmi_title": f"חתך הנדסי של המתקן — חיווי {ltr('HMI')}",
        "hmi_solar_lbl": "מערך פאנלים סולאריים",
        "hmi_pond_lbl": "בריכת גידול",
        "hmi_feeder_lbl": "מאכיל אוטומטי",
        "hmi_bio_lbl": "צנרת סחרור וביו-פילטר",
        "hmi_shade": "הצללה",
        "hmi_feed_rate": "מינון הזנה",
        "hmi_cooling": "קירור",
        "hmi_feeder_active": "פעיל",
        "hmi_feeder_throttled": "מופחת",
        "hmi_feeder_halted": "מושבת",
        "hmi_bio_nominal": "תקין",
        "hmi_bio_boost": "מוגבר",
        "hmi_bio_overload": "עומס גבוה",
        "scada_table_title": f"טבלת רגשים להתרעה וניהול ({ltr('24')} שעות אחרונות)",
        "scada_metric_hdr": f"מדד ({ltr('24h')})",
        "scada_rows": {
            "current": "נוכחי",
            "min": "מינימום",
            "avg": "ממוצע",
            "max": "מקסימום",
        },
        "scada_cols": {
            "do_mg_l": f"חמצן מומס {ltr('(mg/L)')}",
            "temp_c": f"טמפרטורה {ltr('(°C)')}",
            "tan_mg_l": f"אמוניה כללית {ltr('(mg/L)')}",
            "nh3_mg_l": f"אמוניה רעילה {ltr('(mg/L)')}",
            "nitrate_mg_l": f"חנקות {ltr('(mg/L)')}",
            "ph": f"חומציות {ltr('(pH)')}",
            "pv_power_kw": f"הספק סולארי {ltr('(kW)')}",
        },
        "alarm_log_title": f"יומן פקודות והתרעות {ltr('SCADA')}",
        "alarm_cols": {
            "severity": "רמת חומרה",
            "timestamp": "שעה",
            "pond": "בריכה",
            "operator": "מפעיל",
            "autonomy": "אוטונומיה",
            "finding": "ממצא / אירוע",
            "action": "פעולה שבוצעה / נדרשת",
        },
        "impact_title": "נתונים פיזיקליים תפעוליים",
        "impact_pv_title": "תפוקת חשמל יומית",
        "impact_pv_sub": f"מערך קירוי מול {ltr('0 kWh/d')} בבריכה חשופה",
        "impact_pv_mo": "אומדן חודשי",
        "impact_feed_title": "התאמת הזנה בעקה",
        "impact_feed_sub": "מזון שנחסך לאורך {days} ימי הפעלה",
        "impact_feed_now": "הפחתה במצב נוכחי",
        "impact_bio_title": f"חלון התראה מוקדמת ({ltr('6')} שעות)",
        "impact_bio_sub": "התראה מוקדמת לפני חציית סף תפעולי",
        "impact_bio_vs": f"מול {ltr('0')} שעות (תגובה מאוחרת)",
        "impact_notice_sim": "מקור נתונים: סימולציית מתקן — כל הערכים מחושבים פיזיקלית ממשוואות המתקן, נתוני האקלים, מידות הבריכה וחוקי הבקר (ללא מידע קנייני).",
        "impact_notice_csv": f"מקור נתונים: נתוני מדידה אמיתיים {ltr('(CSV)')} — ניקוי סיבתי וחישובים פיזיקליים מופעלים ישירות על קובץ המדידות.",
        "load_sample_btn": "טען קובץ מדידות לדוגמה",
        "csv_sample_badge": f"נטען קובץ דוגמה מובנה ({ltr('7')} ימים · {ltr('168')} מדידות שעתיות · {ltr('3')} תקלות רגש)",
        "csv_upload_badge": "נטען קובץ מדידות ({rows} שורות שעתיות)",
        "csv_cleaned_badge": f"מנגנון הניקוי הסיבתי תיקן {{n}} קריאות רגש חריגות ({ltr('ffill')} בלבד)",
        "csv_hour_slider": "בחר שעת תפעול בקובץ",
        "csv_trace_repair": f"תיקון סיבתי {ltr('(ffill)')}",
        "stress_labels": {
            "None": "ללא הזרקת תקלה",
            "night_hypoxia": "ירידת חמצן לילית",
            "biofilter_failure": "עומס על הפילטר הביולוגי",
            "sensor_spike": "קפיצת קריאת רגש",
        },
        # Settings & Ponds Tab
        "settings_title": "הגדרות מערכת, בריכות שמורות ובקרת מפעיל",
        "pond_form_title": "הגדרת מידות ונתוני בריכה מותאמים אישית",
        "pond_name_lbl": "שם הבריכה (חובה כשמידות הבריכה שונות מברירת המחדל)",
        "pond_name_ph": "לדוגמה: בריכה 1, בריכה 2, בריכה 3",
        "pond_area_lbl": f"שטח פנים {ltr('(m²)')}",
        "pond_depth_lbl": f"עומק ממוצע {ltr('(m)')}",
        "pond_direct_vol_chk": f"הזנת נפח ישירה {ltr('(m³)')}",
        "pond_vol_lbl": f"נפח בריכה {ltr('(m³)')}",
        "pond_vol_derived": "נפח בריכה נגזר",
        "pond_recirc_lbl": f"סחרור נומינלי {ltr('(m³/hr)')}",
        "pond_save_btn": "שמור והפעל בריכה",
        "pond_reset_btn": "חזור לברירת מחדל",
        "pond_err_name": "חובה להזין שם לבריכה כאשר המידות או הפרמטרים שונים מתצורת הסימולציה הדיפולטיבית.",
        "pond_saved_msg": "הבריכה נשמרה והופעלה: {name}",
        "pond_user_req_info": "כדי לשמור בריכה במידות חדשות כך שתישמר גם בביקורים הבאים באפליקציה, יש להתחבר או לשמור משתמש (דרך חלונית המשתמש בראש המסך או בסעיף פרופיל המפעיל למטה).",
        "pond_err_user_req": "כדי לשמור את הבריכה '{name}' גם לפעם הבאה, יש לשמור משתמש או להתחבר תחילה. לחץ על כפתור המשתמש למעלה (או הגדר פרופיל למטה) — מיד לאחר ההתחברות הבריכה תישמר אוטומטית.",
        "pond_pending_banner": "הבריכה '{name}' ממתינה לשמירה — התחבר או שמור משתמש כדי לשמור אותה לצמיתות.",
        "pond_auto_saved_msg": "התחברת בהצלחה והבריכה '{name}' נשמרה לחשבון המשתמש!",
        "topbar_user_guest": "👤 משתמש",
        "topbar_user_signin": "🔑 התחברות",
        "topbar_status_guest": "אורח (ללא משתמש שמור)",
        "topbar_saved_ponds_cnt": "בריכות שמורות: {n}",
        "topbar_quick_setup_hint": "הזן שם משתמש והגדר קוד 4 ספרות או תבנית 3×3 כדי לשמור משתמש ובריכות מותאמות בדפדפן.",
        "topbar_new_or_edit": "משתמש חדש / עריכת פרופיל",
        "topbar_back_signin": "חזור להתחברות",
        "topbar_edit_profile": "ערוך פרופיל / קוד",
        "topbar_lock_btn": "נעל / התנתק",
        "auth_err_name_req": "חובה להזין שם משתמש לפני שמירת קוד הגישה.",
        "topbar_signin_hint": "הזן קוד או תבנית להתחברות מהירה:",
        "op_section_title": "פרופיל מפעיל, קוד גישה ורמת אוטונומיה",
        "op_mode_edit": "עריכת פרופיל וקוד",
        "op_mode_login": "כניסה כמפעיל קיים",
        "op_code_none": "לא הוגדר קוד גישה",
        "op_code_pin": f"קוד ספרות ({ltr('PIN')}) מוגדר",
        "op_code_pattern": f"תבנית חיבור ({ltr('3×3')}) מוגדרת",
        "op_perm_ro": "קריאה בלבד",
        "op_perm_auth": "מפעיל מאומת לפקודות",
        "op_lock_btn": "נעל הרשאה",
        "op_name_lbl": "שם פרטי ומשפחה (או כינוי)",
        "op_name_ph": "שם מפעיל",
        "op_upload_photo": "העלאת תמונת פרופיל",
        "op_remove_photo": "הסר תמונה",
        "op_icons_hdr": f"סמל וקטורי מינימליסטי ({ltr('2×4')})",
        "op_icon_names": {
            "water": "מים",
            "solar": "סולארי",
            "filter": "פילטר",
            "oxygen": "חמצן",
            "controller": "בקר",
            "lab": "מעבדה",
            "telemetry": "מדידה",
            "system": "מערכת",
        },
        "op_default_name": "מפעיל מערכת",
        "op_unauth_name": "צפייה (קריאה בלבד)",
        "icon_btn_select": "בחר",
        "icon_btn_selected": "נבחר",
        "override_recirc_note": "הסחרור מוחזק בספיקה בטוחה / חירום תחת מצב עקיפה ידנית.",
        "pad_pin_tab": "קוד ספרות",
        "pad_pattern_tab": "תבנית חיבור",
        "pad_clear": "נקה",
        "pad_del": "מחיקה",
        "pad_back": "חזרה",
        "pad_prompt_set_pin": f"הקש קוד חדש ({ltr('4')} ספרות)",
        "pad_prompt_set_pat": f"צייר תבנית חיבור חדשה (לפחות {ltr('4')} נקודות)",
        "pad_prompt_ver_pin": f"הקש קוד ספרות ({ltr('4')}) לאימות",
        "pad_prompt_ver_pat": f"צייר תבנית חיבור ({ltr('3×3')}) לאימות",
        "pad_min_pts": f"נדרשות לפחות {ltr('4')} נקודות",
        "pad_captured": "הקוד נקלט",
        "auth_set_ok": "קוד הגישה נשמר והמפעיל אומת לפקודות.",
        "auth_login_ok": "המפעיל אומת בהצלחה לביצוע פקודות בקר.",
        "auth_login_err": "קוד שגוי. ההרשאה נותרת במצב קריאה בלבד.",
        "auth_no_code": "טרם הוגדר קוד גישה. עבור למצב עריכת פרופיל וקוד כדי להגדיר קוד ספרות או תבנית חיבור.",
        "autonomy_hdr": f"בורר רמת אוטונומיה ({ltr('1–3')}) וגבולות בטיחות",
        "autonomy_levels": {
            1: "שלב 1 — ניטור והמלצה בלבד (הנחיות ללא שליחת פקודות לבקר)",
            2: "שלב 2 — הפעלה באישור מפעיל (אישור יעד ידני לאחר אימות קוד)",
            3: f"שלב 3 — בקרה סגורה אוטונומית בגבולות בטיחות (כולל חוק {ltr('PLC')} קשיח ב-{ltr('DO < 4.0')})",
        },
        "bounds_hdr": "גבולות בטיחות לשלב 3",
        "bound_feed_min": f"מינימום האכלה {ltr('(%)')}",
        "bound_feed_max": f"מקסימום האכלה {ltr('(%)')}",
        "bound_recirc_min": f"מינימום סחרור {ltr('(%)')}",
        "bound_recirc_max": f"מקסימום סחרור {ltr('(%)')}",
        "plc_rule_note": f"חוק בטיחות קשיח של {ltr('PLC')}: כאשר {ltr('DO < 4.0 mg/L')}, ההאכלה ננעלת ל-{ltr('0%')} והסחרור מוגבר ל-{ltr('>= 115%')} בכל רמות האוטונומיה.",
        "ctrl_bar_title": "ניהול אוטונומיה ושליחת פקודות בקר",
        "approve_cmd_btn": "אשר ושלח פקודה לבקר",
        "approve_locked_msg": "לפתיחת שליחת פקודות יש לאמת מפעיל בקוד ספרות או בתבנית חיבור בטאב הגדרות ובריכות.",
        "override_btn_engage": "עקיפה ידנית / עצירת חירום",
        "override_btn_release": "שחרור עקיפה ידנית",
        "override_active_msg": "מצב עקיפה ידנית / עצירת חירום פעיל: ההאכלה נעצרה (0%).",
        "plc_active_msg": f"מנגנון בטיחות {ltr('PLC')} קשיח פעיל ({ltr('DO < 4.0 mg/L')}): האכלה {ltr('0%')}, סחרור מוגבר.",
        "lvl1_advisory_msg": "שלב 1 (ניטור בלבד): המערכת מציגה המלצות ללא שליחת פקודות לבקר.",
        "lvl2_dispatched_msg": "הפקודה אושרה ונשלחה על ידי {op}: האכלה {feed} ק״ג/יום ({fp}%), סחרור {rec} מ״ק/שעה ({rp}%).",
        "lvl2_pending_msg": "ממתין לאישור מפעיל לשליחת נקודות העבודה המומלצות.",
        "lvl3_auto_msg": "שלב 3 פעיל (בקרה סגורה אוטונומית): הופעל מינון {feed} ק״ג/יום ({fp}%), סחרור {rec} מ״ק/שעה ({rp}%).",
        "lvl_short": "שלב {lvl}",
    },
}


# Initialize session state defaults
if "lang" not in st.session_state:
    st.session_state["lang"] = "en"

_PERSIST_DEFAULTS: dict[str, Any] = {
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

st.session_state.setdefault("saved_ponds", [])
st.session_state.setdefault("active_pond_id", DEFAULT_POND_ID)
st.session_state.setdefault(
    "operator_profile",
    {
        "name": "",
        "icon_id": "water",
        "photo_b64": "",
        "auth_mode": "",
        "auth_hash": "",
        "auth_salt": "",
    },
)
st.session_state.setdefault("is_authenticated", False)
st.session_state.setdefault("autonomy_level", 1)
st.session_state.setdefault(
    "safety_bounds",
    {"feed_min_pct": 0, "feed_max_pct": 100, "recirc_min_pct": 80, "recirc_max_pct": 140},
)
st.session_state.setdefault("emergency_override", False)
st.session_state.setdefault("approved_setpoints", None)
st.session_state.setdefault("command_log", [])
st.session_state.setdefault("last_auto_cmd_sig", None)
st.session_state.setdefault("ls_hydrated", False)
st.session_state.setdefault("ls_save_seq", 0)
st.session_state.setdefault("last_pad_nonce", None)
st.session_state.setdefault("auth_feedback", None)
st.session_state.setdefault("op_ui_mode", "edit")
st.session_state.setdefault("pending_custom_pond", None)
st.session_state.setdefault("pond_save_feedback", None)
st.session_state.setdefault("topbar_auth_mode", "auto")


def _mark_localstorage_dirty() -> None:
    st.session_state["ls_save_seq"] = int(st.session_state.get("ls_save_seq", 0)) + 1


def _build_localstorage_payload() -> dict[str, Any]:
    return {
        "saved_ponds": st.session_state.get("saved_ponds", []),
        "active_pond_id": st.session_state.get("active_pond_id", DEFAULT_POND_ID),
        "operator_profile": st.session_state.get("operator_profile", {}),
        "autonomy_level": int(st.session_state.get("autonomy_level", 1)),
        "safety_bounds": st.session_state.get("safety_bounds", {}),
    }


def _apply_pond_sliders(spec: dict[str, Any]) -> None:
    cur_lang = st.session_state.get("lang", "en")
    st.session_state["_shading_pct"] = int(spec.get("shading_pct", 75))
    st.session_state["_salinity_ppt"] = float(spec.get("salinity_ppt", 2.5))
    st.session_state["_mullet_kg"] = int(spec.get("mullet_biomass_kg", 2500))
    st.session_state["_prawn_kg"] = int(spec.get("prawn_biomass_kg", 350))
    for wname in ("shading_pct", "salinity_ppt", "mullet_kg", "prawn_kg"):
        st.session_state.pop(f"w_{wname}_{cur_lang}", None)


# LocalStorage Bidirectional Sync (Hydrate once on fresh load, save on state updates)
_save_payload = _build_localstorage_payload() if st.session_state["ls_save_seq"] > 0 else None
_ls_val = _storage_bridge_comp(
    save_seq=int(st.session_state["ls_save_seq"]),
    save_payload=_save_payload,
    key="av_ls_bridge",
)
if (
    not st.session_state["ls_hydrated"]
    and isinstance(_ls_val, dict)
    and _ls_val.get("action") == "hydrate"
):
    st.session_state["ls_hydrated"] = True
    payload = _ls_val.get("payload")
    if isinstance(payload, dict):
        if isinstance(payload.get("saved_ponds"), list):
            st.session_state["saved_ponds"] = payload["saved_ponds"]
        if isinstance(payload.get("active_pond_id"), str):
            st.session_state["active_pond_id"] = payload["active_pond_id"]
        if isinstance(payload.get("operator_profile"), dict):
            prof = dict(st.session_state["operator_profile"])
            prof.update(payload["operator_profile"])
            st.session_state["operator_profile"] = prof
        if isinstance(payload.get("autonomy_level"), int) and payload["autonomy_level"] in (1, 2, 3):
            st.session_state["autonomy_level"] = payload["autonomy_level"]
        if isinstance(payload.get("safety_bounds"), dict):
            sb = dict(st.session_state["safety_bounds"])
            sb.update(payload["safety_bounds"])
            st.session_state["safety_bounds"] = sb
        # Sync sliders to hydrated active pond
        active_id = st.session_state["active_pond_id"]
        match_pond = next((p for p in st.session_state["saved_ponds"] if p.get("id") == active_id), None)
        if match_pond:
            _apply_pond_sliders(match_pond)
        else:
            st.session_state["active_pond_id"] = DEFAULT_POND_ID
        st.rerun()



def _commit_custom_pond(clean_name: str, candidate_spec: dict[str, Any]) -> str:
    """Save or update a custom pond in session_state, activate it, and mark localStorage dirty."""
    existing = next((p for p in st.session_state["saved_ponds"] if p.get("name") == clean_name), None)
    pond_id = existing["id"] if existing else f"pond_{uuid.uuid4().hex[:8]}"
    new_spec = {
        "id": pond_id,
        "name": clean_name,
        "is_default": False,
        **candidate_spec,
    }
    updated_list = [p for p in st.session_state["saved_ponds"] if p.get("id") != pond_id]
    updated_list.append(new_spec)
    st.session_state["saved_ponds"] = updated_list
    st.session_state["active_pond_id"] = pond_id
    _apply_pond_sliders(new_spec)
    _mark_localstorage_dirty()
    return pond_id


def _maybe_commit_pending_pond(cur_T: dict[str, Any]) -> str | None:
    """If a custom pond draft was waiting for user auth, save it immediately and return its name."""
    pending = st.session_state.get("pending_custom_pond")
    if not isinstance(pending, dict):
        return None
    p_name = str(pending.get("name", "")).strip()
    p_spec = pending.get("spec")
    prof = st.session_state.get("operator_profile", {})
    if (
        p_name
        and isinstance(p_spec, dict)
        and can_save_custom_pond(p_spec, bool(st.session_state.get("is_authenticated")), prof)
    ):
        _commit_custom_pond(p_name, p_spec)
        st.session_state["pending_custom_pond"] = None
        st.session_state["pond_save_feedback"] = ("ok", cur_T["pond_auto_saved_msg"].format(name=p_name))
        return p_name
    return None


def _process_auth_pad_event(
    pad_res: Any,
    pad_purpose: str,
    prof: dict[str, Any],
    cur_T: dict[str, Any],
    cur_is_he: bool,
    source: str = "tab5",
    override_name: str | None = None,
) -> bool:
    """Unified handler for _auth_pad_comp events from both the topbar user popover and Tab 5."""
    if not isinstance(pad_res, dict) or pad_res.get("nonce") == st.session_state.get("last_pad_nonce"):
        return False
    st.session_state["last_pad_nonce"] = pad_res.get("nonce")
    act = pad_res.get("action")
    if act == "back":
        if source == "topbar":
            st.session_state["topbar_auth_mode"] = "auto"
        else:
            st.session_state["op_ui_mode"] = "login" if pad_purpose == "set" else "edit"
        st.session_state["auth_feedback"] = None
        return True

    if act != "submit":
        return False

    pmode = str(pad_res.get("mode", "pin"))
    psecret = str(pad_res.get("secret", ""))
    if pad_purpose == "set":
        eff_name = (override_name if override_name is not None else str(prof.get("name", ""))).strip()
        if not eff_name:
            st.session_state["auth_feedback"] = ("err", cur_T["auth_err_name_req"])
            return True
        valid = validate_pin_code(psecret) if pmode == "pin" else validate_pattern_code(psecret)
        if valid:
            salt = generate_salt()
            prof["name"] = eff_name
            prof["auth_mode"] = pmode
            prof["auth_salt"] = salt
            prof["auth_hash"] = hash_access_secret(pmode, psecret, salt)
            st.session_state["operator_profile"] = prof
            st.session_state["is_authenticated"] = True
            st.session_state["topbar_auth_mode"] = "auto"
            auto_saved = _maybe_commit_pending_pond(cur_T)
            if auto_saved:
                st.session_state["auth_feedback"] = ("ok", cur_T["pond_auto_saved_msg"].format(name=auto_saved))
            else:
                st.session_state["auth_feedback"] = ("ok", cur_T["auth_set_ok"])
            _mark_localstorage_dirty()
            return True
        return False

    # pad_purpose == "verify"
    ok = verify_access_secret(
        pmode,
        psecret,
        str(prof.get("auth_hash", "")),
        str(prof.get("auth_salt", "")),
    )
    if ok:
        st.session_state["is_authenticated"] = True
        st.session_state["topbar_auth_mode"] = "auto"
        auto_saved = _maybe_commit_pending_pond(cur_T)
        if auto_saved:
            st.session_state["auth_feedback"] = ("ok", cur_T["pond_auto_saved_msg"].format(name=auto_saved))
        else:
            st.session_state["auth_feedback"] = ("ok", cur_T["auth_login_ok"])
        cur_lang = "he" if cur_is_he else "en"
        cur_pond_spec = next(
            (p for p in st.session_state.get("saved_ponds", []) if p.get("id") == st.session_state.get("active_pond_id")),
            DEFAULT_POND_SPEC,
        )
        cur_pond_name = pond_display_name(cur_pond_spec, cur_lang)
        op_shown = str(prof.get("name", "")).strip() or cur_T["op_default_name"]
        st.session_state["command_log"].append(
            build_command_log_record(
                timestamp=pd.Timestamp.now(),
                pond_name=cur_pond_name,
                operator_name=op_shown,
                autonomy_level=int(st.session_state.get("autonomy_level", 1)),
                severity="CMD",
                finding="Operator Authenticated" if not cur_is_he else "אימות מפעיל הושלם",
                action=(
                    f"Access unlocked via {pmode.upper()}"
                    if not cur_is_he
                    else f"הרשאת פקודות נפתחה ({'קוד ספרות' if pmode == 'pin' else 'תבנית חיבור'})"
                ),
            )
        )
        return True

    st.session_state["is_authenticated"] = False
    st.session_state["auth_feedback"] = ("err", cur_T["auth_login_err"])
    return True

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


def get_active_pond_spec() -> dict[str, Any]:
    active_id = st.session_state.get("active_pond_id", DEFAULT_POND_ID)
    for p in st.session_state.get("saved_ponds", []):
        if p.get("id") == active_id:
            return p
    return DEFAULT_POND_SPEC


def pond_display_name(spec: dict[str, Any], cur_lang: str) -> str:
    if spec.get("is_default"):
        return spec["name_he"] if cur_lang == "he" else spec["name_en"]
    return str(spec.get("name") or spec.get("name_he") or spec.get("name_en") or "Pond")


def active_operator_display(cur_lang: str) -> str:
    prof = st.session_state.get("operator_profile", {})
    raw_name = str(prof.get("name", "")).strip()
    if st.session_state.get("is_authenticated"):
        return raw_name if raw_name else TEXT[cur_lang]["op_default_name"]
    return TEXT[cur_lang]["op_unauth_name"]


# Sidebar: Language Toggle + Saved Ponds + Controls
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
    """Inject industrial SCADA CSS, V46 sticky header, RTL/LTR scoping, and mobile/iPad polish."""
    direction_css = (
        """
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
        .av-active-pond-bar,
        .av-status-banner,
        .av-alert-list,
        .av-decision-card,
        .av-scenario-kicker,
        .av-section-title,
        .av-scada-table-wrap,
        .av-scada-table,
        .av-alarm-table,
        .av-impact-shell,
        .av-impact-notice,
        .av-csv-banner,
        .av-ctrl-bar,
        .av-op-card,
        .av-icon-tile {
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
        .st-key-av_scenario_pills [data-testid="stHorizontalBlock"],
        .st-key-av_op_mode_toggle [data-testid="stHorizontalBlock"],
        [data-testid="stPopoverBody"] {
            direction: rtl !important;
            text-align: right !important;
        }
        .st-key-av_scenario_pills button,
        .st-key-av_op_mode_toggle button {
            direction: rtl !important;
        }
        .st-key-av_sidebar_lang [data-testid="stHorizontalBlock"] {
            direction: ltr !important;
        }
        """
        if rtl_mode
        else """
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
        .av-active-pond-bar,
        .av-status-banner,
        .av-alert-list,
        .av-decision-card,
        .av-scenario-kicker,
        .av-section-title,
        .av-scada-table-wrap,
        .av-scada-table,
        .av-alarm-table,
        .av-impact-shell,
        .av-impact-notice,
        .av-csv-banner,
        .av-ctrl-bar,
        .av-op-card,
        .av-icon-tile,
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"],
        .st-key-av_scenario_pills [data-testid="stHorizontalBlock"],
        .st-key-av_op_mode_toggle [data-testid="stHorizontalBlock"],
        [data-testid="stPopoverBody"] {
            direction: ltr !important;
            text-align: left !important;
        }
        .st-key-av_scenario_pills button,
        .st-key-av_op_mode_toggle button {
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
            --av-border: rgba(100, 116, 139, 0.28);
            --av-surface: rgba(15, 23, 42, 0.06);
            --av-surface-strong: rgba(30, 58, 95, 0.14);
            --av-scada-hdr-bg: #132a4a;
            --av-scada-hdr-fg: #e2e8f0;
        }}

        html, body {{
            overflow-x: clip !important;
            max-width: 100% !important;
            -webkit-text-size-adjust: 100%;
        }}

        [data-testid="stMainBlockContainer"],
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
        [data-testid="stElementContainer"]:has(.stTabs),
        [data-testid="stLayoutWrapper"]:has(.stTabs),
        .stTabs,
        .stTabs [data-baseweb="tabs"] {{
            overflow: visible !important;
        }}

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

        [data-testid="stSidebar"][aria-expanded="false"] {{
            visibility: hidden !important;
            pointer-events: none !important;
            overflow: hidden !important;
        }}

        .av-ltr,
        span[dir="ltr"] {{
            direction: ltr !important;
            unicode-bidi: isolate !important;
            display: inline-block;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}

        /* Sticky Header Slot */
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
            background: color-mix(in srgb, var(--background-color, #0e1117) 95%, transparent) !important;
            backdrop-filter: blur(14px) !important;
            -webkit-backdrop-filter: blur(14px) !important;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease !important;
        }}

        .st-key-av_sticky_header {{
            width: 100% !important;
            height: auto !important;
            margin: 0 auto !important;
            padding: 0.45rem 0.1rem 0.62rem 0.1rem !important;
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
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2),
        .st-key-av_sticky_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: fit-content !important;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-end !important;
        }}
        .st-key-av_sticky_header [data-testid="stPopover"] button {{
            min-height: 2.2rem !important;
            padding: 0.24rem 0.68rem !important;
            border-radius: 999px !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            background: rgba(15, 23, 42, 0.72) !important;
            color: #f8fafc !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
            max-width: 11.5rem !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            transition: border-color 0.16s ease, background 0.16s ease !important;
        }}
        .st-key-av_sticky_header [data-testid="stPopover"] button:hover {{
            border-color: rgba(20, 184, 166, 0.75) !important;
            background: rgba(15, 23, 42, 0.92) !important;
        }}
        [data-testid="stPopoverBody"] {{
            min-width: 300px !important;
            max-width: min(370px, 92vw) !important;
            padding: 0.85rem 0.95rem !important;
        }}
        .av-topbar-user-card {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.55rem;
            padding: 0.48rem 0.62rem;
            border-radius: 10px;
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid var(--av-border);
            margin-bottom: 0.55rem;
        }}
        .av-topbar-user-name {{
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--av-text);
            line-height: 1.25;
        }}
        .av-topbar-user-sub {{
            font-size: 0.75rem;
            color: var(--av-muted);
            margin-top: 0.1rem;
        }}

        .av-title-block {{
            padding: 0.1rem 0 0.18rem 0 !important;
            margin: 0 !important;
        }}
        .av-title-block h1 {{
            margin: 0 !important;
            padding: 0 !important;
            font-size: clamp(1.02rem, 1.85vw, 1.46rem) !important;
            font-weight: 700 !important;
            line-height: 1.26 !important;
            letter-spacing: -0.012em !important;
            overflow-wrap: anywhere;
        }}

        .av-caption {{
            font-size: 0.81rem;
            line-height: 1.48;
            opacity: 0.8;
            margin: 0.28rem 0 0.38rem 0;
        }}

        /* Active Pond Status Strip */
        .av-active-pond-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.45rem;
            padding: 0.46rem 0.78rem;
            margin: 0.15rem 0 0.52rem 0;
            border-radius: 8px;
            background: rgba(19, 42, 74, 0.20);
            border: 1px solid rgba(56, 189, 248, 0.28);
            font-size: 0.82rem;
            line-height: 1.4;
        }}
        .av-active-pond-main {{
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }}
        .av-active-pond-pills {{
            display: inline-flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.35rem;
        }}
        .av-pill-tag {{
            display: inline-block;
            padding: 0.14rem 0.54rem;
            border-radius: 5px;
            font-size: 0.74rem;
            font-weight: 700;
            border: 1px solid var(--av-border);
            background: rgba(15, 23, 42, 0.35);
            white-space: nowrap;
        }}
        .av-pill-sim {{ border-color: rgba(56, 189, 248, 0.42); background: rgba(37, 99, 235, 0.15); }}
        .av-pill-csv {{ border-color: rgba(20, 184, 166, 0.45); background: rgba(13, 148, 136, 0.16); }}
        .av-pill-auth {{ border-color: rgba(16, 185, 129, 0.48); background: rgba(16, 185, 129, 0.16); color: #5eead4; }}
        .av-pill-ro {{ border-color: rgba(148, 163, 184, 0.35); background: rgba(100, 116, 139, 0.16); }}

        /* Language & sidebar toggles */
        .st-key-corner_flag_toggle {{ width: auto !important; }}
        .st-key-corner_flag_toggle button {{
            width: auto !important;
            min-width: 4.45rem !important;
            min-height: 2.1rem !important;
            padding: 0.22rem 0.68rem !important;
            border-radius: 8px !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
            border: 1px solid var(--av-border) !important;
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
            border-radius: 8px !important;
            min-height: 2.05rem !important;
            padding: 0.24rem 0.48rem !important;
            font-size: 0.83rem !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
        }}

        /* Sticky Tabs Slot */
        .av-sticky-tabs-slot,
        .stTabs [data-baseweb="tabs"] > div:first-child {{
            position: sticky !important;
            top: var(--av-tabs-top, 106px) !important;
            z-index: 90 !important;
            width: 100% !important;
            background: var(--background-color, #0e1117) !important;
            background: color-mix(in srgb, var(--background-color, #0e1117) 95%, transparent) !important;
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
            gap: 0.22rem !important;
            padding: 0.28rem 0.05rem !important;
            margin-bottom: 0.45rem !important;
            border-bottom: 1px solid var(--av-border) !important;
        }}
        .stTabs [role="tablist"]::-webkit-scrollbar {{ display: none !important; width: 0 !important; height: 0 !important; }}
        .stTabs [role="tab"] {{
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            scroll-snap-align: start;
            border-radius: 7px !important;
            min-height: 2.26rem !important;
            padding: 0.34rem 0.54rem !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }}

        /* KPI cards */
        [data-testid="stMetric"] {{
            background: var(--av-surface) !important;
            border: 1px solid var(--av-border) !important;
            border-radius: 10px !important;
            padding: 0.56rem 0.66rem !important;
            height: 100% !important;
            box-sizing: border-box !important;
        }}
        [data-testid="stMetricLabel"] p {{
            font-size: 0.77rem !important;
            line-height: 1.32 !important;
            white-space: normal !important;
            overflow-wrap: break-word !important;
            opacity: 0.84 !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMetricValue"] {{
            font-size: clamp(0.98rem, 1.12vw, 1.24rem) !important;
            font-weight: 700 !important;
            line-height: 1.24 !important;
            white-space: nowrap !important;
            font-variant-numeric: tabular-nums !important;
        }}
        [data-testid="stMetricDelta"] {{
            font-size: 0.79rem !important;
            line-height: 1.3 !important;
            font-variant-numeric: tabular-nums !important;
        }}

        /* Controller & Status panels */
        .av-status-banner {{
            border-radius: 8px;
            padding: 0.62rem 0.84rem;
            font-weight: 700;
            font-size: 0.9rem;
            margin-bottom: 0.6rem;
            border: 1px solid transparent;
        }}
        .av-status-ok {{ background: rgba(13, 148, 136, 0.13); border-color: rgba(20, 184, 166, 0.36); }}
        .av-status-info {{ background: rgba(37, 99, 235, 0.12); border-color: rgba(56, 189, 248, 0.35); }}
        .av-status-warning {{ background: rgba(217, 119, 6, 0.14); border-color: rgba(245, 158, 11, 0.42); }}
        .av-status-critical {{ background: rgba(220, 38, 38, 0.15); border-color: rgba(239, 68, 68, 0.46); }}
        .av-alert-list {{
            margin: 0 0 0.8rem 0;
            padding-inline-start: 1.15rem;
            font-size: 0.88rem;
            line-height: 1.55;
        }}
        .av-alert-list li {{ margin-bottom: 0.28rem; }}
        .av-decision-card {{
            background: var(--av-surface);
            border: 1px solid var(--av-border);
            border-radius: 10px;
            padding: 0.72rem 0.86rem;
            margin-bottom: 0.6rem;
        }}
        .av-decision-kicker {{ font-size: 0.77rem; font-weight: 600; opacity: 0.78; margin-bottom: 0.18rem; }}
        .av-decision-val {{ font-size: 1.04rem; font-weight: 700; margin-bottom: 0.26rem; font-variant-numeric: tabular-nums; }}
        .av-decision-reason {{ font-size: 0.86rem; line-height: 1.52; opacity: 0.92; }}

        /* Autonomy Control Bar */
        .av-ctrl-bar {{
            background: rgba(15, 23, 42, 0.10);
            border: 1px solid var(--av-border);
            border-radius: 10px;
            padding: 0.62rem 0.85rem;
            margin: 0.25rem 0 0.65rem 0;
            font-size: 0.84rem;
            line-height: 1.48;
        }}
        .av-ctrl-bar-crit {{
            background: rgba(220, 38, 38, 0.14);
            border-color: rgba(239, 68, 68, 0.48);
        }}

        /* Operator Profile Card & 2x4 Vector Icon Grid */
        .av-op-card {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem;
            background: rgba(15, 23, 42, 0.12);
            border: 1px solid var(--av-border);
            border-radius: 10px;
            padding: 0.72rem 0.9rem;
            margin: 0.35rem 0 0.65rem 0;
        }}
        .av-op-id {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }}
        .av-op-avatar {{
            width: 44px;
            height: 44px;
            border-radius: 10px;
            border: 1px solid rgba(56, 189, 248, 0.45);
            background: #0a1322;
            color: #38bdf8;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            flex-shrink: 0;
        }}
        .av-op-avatar img {{
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }}
        .av-icon-tile {{
            background: #0a1322;
            border: 1px solid #24354d;
            border-radius: 8px;
            padding: 0.44rem 0.22rem 0.34rem 0.22rem;
            color: #94a3b8;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 0.24rem;
            margin-bottom: 0.24rem;
            text-align: center !important;
            min-width: 0;
            overflow: hidden;
        }}
        .av-icon-tile.av-icon-selected {{
            border-color: #38bdf8;
            color: #38bdf8;
            background: rgba(30, 58, 95, 0.42);
        }}
        .av-icon-lbl {{
            font-size: clamp(0.64rem, 0.78vw, 0.72rem);
            font-weight: 600;
            line-height: 1.2;
            white-space: nowrap;
            word-break: keep-all;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 100%;
        }}
        .st-key-av_op_icon_grid [data-testid="stHorizontalBlock"] {{
            gap: 0.32rem !important;
            flex-wrap: nowrap !important;
        }}
        .st-key-av_op_icon_grid [data-testid="stColumn"] {{
            min-width: 0 !important;
        }}
        .st-key-av_op_icon_grid button {{
            font-size: 0.73rem !important;
            min-height: 1.9rem !important;
            padding: 0.2rem 0.2rem !important;
            white-space: nowrap !important;
            word-break: keep-all !important;
            overflow-wrap: normal !important;
        }}
        .st-key-btn_remove_op_photo button {{
            white-space: nowrap !important;
            word-break: keep-all !important;
            overflow-wrap: normal !important;
            font-size: 0.78rem !important;
            padding: 0.32rem 0.48rem !important;
        }}

        /* Expand Streamlit iframe parent wrappers while keeping <iframe data-testid="stIFrame"> at computed height */
        [data-testid="stElementContainer"]:has(iframe:not([height="0"])),
        [data-testid="stElementContainer"]:has(iframe:not([height="0"])) > div:not(iframe),
        [data-testid="stLayoutWrapper"]:has(iframe:not([height="0"])) {{
            height: auto !important;
            min-height: 0 !important;
        }}
        iframe:not([height="0"]) {{
            display: block !important;
            width: 100% !important;
        }}

        /* Official Test Scenario Segmented Buttons */
        .av-scenario-kicker {{
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            opacity: 0.8;
            margin: 0.08rem 0 0.35rem 0;
        }}
        .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] {{
            gap: 0.42rem !important;
            margin-bottom: 0.55rem !important;
            align-items: stretch !important;
        }}
        .st-key-av_scenario_pills [data-testid="stColumn"],
        .st-key-av_scenario_pills [data-testid="stColumn"] > div,
        .st-key-av_scenario_pills [data-testid="stVerticalBlock"],
        .st-key-av_scenario_pills [data-testid="stElementContainer"],
        .st-key-av_scenario_pills [data-testid="stLayoutWrapper"],
        .st-key-av_scenario_pills [data-testid="stButton"],
        .st-key-av_scenario_pills .stButton {{
            height: 100% !important;
        }}
        .st-key-av_scenario_pills button {{
            border-radius: 7px !important;
            min-height: 2.35rem !important;
            height: 100% !important;
            padding: 0.3rem 0.64rem !important;
            font-size: 0.81rem !important;
            font-weight: 600 !important;
            line-height: 1.24 !important;
            white-space: normal !important;
            text-align: center !important;
            border: 1px solid var(--av-border) !important;
        }}
        @media (min-width: 768px) and (max-width: 1024px) {{
            .st-key-av_scenario_pills button {{
                font-size: 0.77rem !important;
                padding: 0.3rem 0.45rem !important;
                min-height: 3.25rem !important;
            }}
        }}
        @media (max-width: 767px) {{
            .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] {{
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.4rem !important;
            }}
            .st-key-av_scenario_pills [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 0 !important;
                flex: unset !important;
            }}
            .st-key-av_scenario_pills button {{
                font-size: 0.77rem !important;
                min-height: 3.25rem !important;
                padding: 0.32rem 0.42rem !important;
            }}
        }}

        /* SCADA Section Heading */
        .av-section-title {{
            font-size: 0.94rem;
            font-weight: 700;
            margin: 0.55rem 0 0.4rem 0;
            letter-spacing: 0.01em;
        }}

        /* 24h SCADA Sensor Table & Formal Command/Alarm Log Table */
        .av-scada-table-wrap {{
            width: 100%;
            max-width: 100%;
            overflow-x: auto;
            -webkit-overflow-scrolling: touch;
            border: 1px solid var(--av-border);
            border-radius: 10px;
            margin: 0.25rem 0 0.85rem 0;
            background: var(--av-surface);
            box-sizing: border-box;
        }}
        .av-scada-table,
        .av-alarm-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.82rem;
            font-variant-numeric: tabular-nums;
            line-height: 1.35;
        }}
        .av-scada-table {{ min-width: 680px; }}
        .av-alarm-table {{ min-width: 720px; }}
        .av-scada-table thead th,
        .av-alarm-table thead th {{
            background: var(--av-scada-hdr-bg);
            color: var(--av-scada-hdr-fg);
            font-weight: 700;
            font-size: 0.77rem;
            padding: 0.5rem 0.58rem;
            border-bottom: 2px solid #2563eb;
            white-space: nowrap;
            text-align: center;
        }}
        .av-scada-table thead th:first-child,
        .av-alarm-table thead th:first-child {{ text-align: start; }}
        .av-alarm-table thead th:nth-child(6),
        .av-alarm-table thead th:nth-child(7) {{ text-align: start; }}
        .av-scada-table tbody th,
        .av-scada-table tbody td,
        .av-alarm-table tbody td {{
            padding: 0.46rem 0.58rem;
            border-bottom: 1px solid var(--av-border);
            vertical-align: middle;
        }}
        .av-scada-table tbody tr:last-child th,
        .av-scada-table tbody tr:last-child td,
        .av-alarm-table tbody tr:last-child td {{ border-bottom: none; }}
        .av-scada-table tbody th {{
            font-weight: 700;
            white-space: nowrap;
            position: sticky;
            inset-inline-start: 0;
            z-index: 3;
            background: var(--background-color, #0e1117) !important;
            box-shadow: inset -1px 0 0 var(--av-border);
        }}
        html[data-av-lang="he"] .av-scada-table tbody th {{
            box-shadow: inset 1px 0 0 var(--av-border);
        }}
        .av-scada-table thead th:first-child {{
            position: sticky;
            inset-inline-start: 0;
            z-index: 4;
            background: var(--av-scada-hdr-bg) !important;
            box-shadow: inset -1px 0 0 #264a7a;
        }}
        html[data-av-lang="he"] .av-scada-table thead th:first-child {{
            box-shadow: inset 1px 0 0 #264a7a;
        }}
        .av-scada-table tbody td {{ text-align: center; white-space: nowrap; }}
        .av-scada-table tbody tr.av-row-current th {{
            background: #132138 !important;
            background: color-mix(in srgb, #2563eb 15%, var(--background-color, #0e1117)) !important;
            font-weight: 700;
        }}
        .av-scada-table tbody tr.av-row-current td.av-cell-ok {{
            background: rgba(37, 99, 235, 0.08);
            font-weight: 700;
        }}
        .av-cell-warning {{
            background: rgba(245, 158, 11, 0.16) !important;
            box-shadow: inset 3px 0 0 #d97706;
            font-weight: 700;
        }}
        .av-cell-critical {{
            background: rgba(239, 68, 68, 0.18) !important;
            box-shadow: inset 3px 0 0 #dc2626;
            font-weight: 700;
        }}
        .av-sev-pill {{
            display: inline-block;
            padding: 0.16rem 0.5rem;
            border-radius: 5px;
            font-size: 0.73rem;
            font-weight: 700;
            white-space: nowrap;
            border: 1px solid transparent;
        }}
        .av-sev-ok {{ background: rgba(13, 148, 136, 0.14); border-color: rgba(20, 184, 166, 0.40); }}
        .av-sev-info {{ background: rgba(37, 99, 235, 0.14); border-color: rgba(56, 189, 248, 0.40); }}
        .av-sev-warning {{ background: rgba(217, 119, 6, 0.18); border-color: rgba(245, 158, 11, 0.48); }}
        .av-sev-critical {{ background: rgba(220, 38, 38, 0.20); border-color: rgba(239, 68, 68, 0.52); }}
        .av-sev-cmd {{ background: rgba(56, 189, 248, 0.16); border-color: rgba(56, 189, 248, 0.45); }}

        /* Operational Summary Row */
        .av-impact-shell {{ margin-top: 0.55rem; margin-bottom: 0.65rem; }}
        .av-impact-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.65rem;
        }}
        .av-impact-card {{
            background: var(--av-surface);
            border: 1px solid var(--av-border);
            border-radius: 10px;
            padding: 0.74rem 0.86rem;
            box-sizing: border-box;
        }}
        .av-impact-kicker {{ font-size: 0.78rem; font-weight: 600; opacity: 0.82; margin-bottom: 0.24rem; }}
        .av-impact-val {{ font-size: 1.24rem; font-weight: 700; line-height: 1.24; margin-bottom: 0.22rem; font-variant-numeric: tabular-nums; }}
        .av-impact-meta {{ font-size: 0.78rem; line-height: 1.42; opacity: 0.86; }}
        .av-impact-notice {{
            margin-top: 0.5rem;
            padding: 0.52rem 0.76rem;
            border-radius: 8px;
            background: var(--av-surface);
            border: 1px dashed var(--av-border);
            font-size: 0.77rem;
            line-height: 1.48;
            opacity: 0.84;
        }}
        @media (max-width: 767px) {{
            .av-impact-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.5rem; }}
            .av-impact-card:last-child:nth-child(odd) {{ grid-column: 1 / -1; }}
            .av-impact-card {{ padding: 0.6rem 0.7rem; }}
            .av-impact-val {{ font-size: 1.1rem; }}
            .av-impact-meta {{ font-size: 0.74rem; }}
        }}

        /* CSV Telemetry Banner */
        .av-csv-banner {{
            background: rgba(19, 42, 74, 0.16);
            border: 1px solid rgba(37, 99, 235, 0.34);
            border-radius: 10px;
            padding: 0.56rem 0.82rem;
            font-size: 0.83rem;
            line-height: 1.48;
            margin: 0.25rem 0 0.65rem 0;
        }}

        /* Chart cards & zoom lightbox */
        [data-testid="stPlotlyChart"] {{
            background: var(--av-surface);
            border: 1px solid var(--av-border);
            border-radius: 10px;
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
            padding: 0.24rem 0.64rem;
            border-radius: 6px;
            border: 1px solid var(--av-border);
            background: var(--av-surface-strong);
            color: inherit;
            font-size: 0.76rem;
            font-weight: 600;
            cursor: pointer;
            line-height: 1.2;
            -webkit-tap-highlight-color: transparent;
        }}
        .av-zoom-trigger:hover {{ background: rgba(37, 99, 235, 0.22); border-color: rgba(56, 189, 248, 0.45); }}
        body.av-zoom-open {{ overflow: hidden !important; }}
        body.av-zoom-open [data-testid="stHeader"],
        body.av-zoom-open [data-testid="stSidebar"] {{ visibility: hidden !important; pointer-events: none !important; }}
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
        .av-zoom-overlay.av-open {{ opacity: 1; pointer-events: auto; }}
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
        .av-zoom-title {{ font-size: 0.9rem; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1 1 auto; min-width: 0; }}
        .av-zoom-controls {{ display: flex; align-items: center; gap: 0.35rem; flex-shrink: 0; }}
        .av-zbtn {{
            appearance: none;
            border: 1px solid rgba(148, 163, 184, 0.34);
            background: rgba(30, 41, 59, 0.92);
            color: #f8fafc;
            border-radius: 8px;
            min-width: 2.2rem;
            height: 2.2rem;
            padding: 0 0.62rem;
            font-size: 0.88rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }}
        .av-zbtn-close {{ background: rgba(220, 38, 38, 0.28); border-color: rgba(239, 68, 68, 0.55); }}
        .av-zoom-pct {{ font-size: 0.82rem; font-weight: 600; min-width: 3.1rem; text-align: center; opacity: 0.9; direction: ltr; font-variant-numeric: tabular-nums; }}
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
        .av-zoom-stage {{ position: relative; transform-origin: center center; will-change: transform; border-radius: 10px; box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45); overflow: hidden; }}
        .av-zoom-stage svg {{ position: absolute; inset: 0; width: 100% !important; height: 100% !important; display: block; pointer-events: none; }}
        .av-zoom-hint {{ text-align: center; font-size: 0.76rem; opacity: 0.74; padding: 0.45rem 0.75rem 0.65rem 0.75rem; flex-shrink: 0; }}

        @media (min-width: 768px) and (max-width: 1120px) {{
            [data-testid="stMainBlockContainer"] {{ max-width: 980px !important; padding-left: 1rem !important; padding-right: 1rem !important; }}
            .stTabs [role="tablist"] {{ gap: 0.2rem !important; }}
            .stTabs [role="tab"] {{ font-size: 0.78rem !important; padding: 0.32rem 0.44rem !important; min-height: 2.2rem !important; }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
                display: grid !important;
                grid-template-columns: repeat(auto-fit, minmax(148px, 1fr)) !important;
                gap: 0.5rem !important;
                width: 100% !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{
                width: 100% !important;
                min-width: 0 !important;
                flex: unset !important;
            }}
            [data-testid="stMetric"] {{ padding: 0.56rem 0.66rem !important; }}
            [data-testid="stMetricValue"] {{ font-size: 1.16rem !important; }}
            [data-testid="stMetricLabel"] p {{ font-size: 0.74rem !important; }}
        }}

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
            .st-key-av_sticky_header {{ padding: 0.4rem 0.05rem 0.78rem 0.05rem !important; }}
            .av-title-block {{ padding: 0.06rem 0 0.24rem 0 !important; }}
            .av-title-block h1 {{ font-size: 0.98rem !important; line-height: 1.28 !important; }}
            h2, h3 {{ font-size: 1.02rem !important; line-height: 1.35 !important; }}
            .st-key-corner_flag_toggle button {{ min-width: 3.9rem !important; min-height: 2.0rem !important; padding: 0.2rem 0.52rem !important; font-size: 0.80rem !important; }}
            .st-key-av_sticky_header [data-testid="stPopover"] button {{ min-height: 2.0rem !important; padding: 0.2rem 0.52rem !important; font-size: 0.79rem !important; max-width: 7.4rem !important; }}
            .stTabs [role="tab"] {{ font-size: 0.79rem !important; padding: 0.34rem 0.52rem !important; min-height: 2.24rem !important; }}
            html.av-header-hidden [data-testid="stHeader"] {{ transform: translateY(-110%) !important; opacity: 0 !important; pointer-events: none !important; }}
            html.av-header-hidden .av-sticky-header-slot,
            html.av-header-hidden [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.st-key-av_sticky_header),
            html.av-header-hidden [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-av_sticky_header),
            html.av-header-hidden .av-sticky-tabs-slot,
            html.av-header-hidden .stTabs [data-baseweb="tabs"] > div:first-child {{
                transform: translateY(calc(-1 * var(--av-hide-dist, 185px))) !important;
                opacity: 0 !important;
                pointer-events: none !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.52rem !important;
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
            [data-testid="stMetric"] {{ padding: 0.58rem 0.7rem !important; border-radius: 10px !important; }}
            [data-testid="stMetricLabel"] p {{ font-size: 0.75rem !important; }}
            [data-testid="stMetricValue"] {{ font-size: 1.22rem !important; }}
            [data-testid="stMetricDelta"] {{ font-size: 0.73rem !important; }}
            [data-testid="stPlotlyChart"] {{ padding: 0.35rem 0.25rem 0.2rem 0.25rem !important; border-radius: 10px !important; }}
            .js-plotly-plot .annotation-text {{ font-size: 11px !important; }}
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
      zoomHint: 'Pinch to zoom · Drag to pan · Double-tap to reset',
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
          grad.addColorStop(0.55, '#1e3a5f');
          grad.addColorStop(1, '#0d9488');
          ctx.fillStyle = grad;
          ctx.fillRect(0, 0, 180, 180);

          ctx.strokeStyle = 'rgba(224, 242, 254, 0.92)';
          ctx.lineWidth = 8;
          ctx.lineCap = 'square';
          [64, 96, 128].forEach((y) => {
            ctx.beginPath();
            ctx.moveTo(32, y);
            ctx.lineTo(148, y);
            ctx.stroke();
          });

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

  doc.addEventListener('scroll', onScrollEvent, { capture: true, passive: true });
  win.addEventListener('scroll', onScrollEvent, { passive: true });

  let overlay = doc.getElementById('av-zoom-overlay');
  if (!overlay) {
    overlay = doc.createElement('div');
    overlay.id = 'av-zoom-overlay';
    overlay.className = 'av-zoom-overlay';
    overlay.innerHTML =
      '<div class="av-zoom-bar">' +
        '<div class="av-zoom-title" id="av-zoom-title"></div>' +
        '<div class="av-zoom-controls">' +
          '<button type="button" class="av-zbtn" id="av-z-out" aria-label="Zoom out">-</button>' +
          '<span class="av-zoom-pct" id="av-z-pct" dir="ltr">100%</span>' +
          '<button type="button" class="av-zbtn" id="av-z-in" aria-label="Zoom in">+</button>' +
          '<button type="button" class="av-zbtn" id="av-z-reset"></button>' +
          '<button type="button" class="av-zbtn av-zbtn-close" id="av-z-close" aria-label="Close">×</button>' +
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
    if (state.scale <= 1.01) { state.tx = 0; state.ty = 0; return; }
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

  function resetZoom(animate) { state.scale = 1; state.tx = 0; state.ty = 0; applyZoomTransform(animate !== false); }
  function setScale(nextScale, animate) { state.scale = Math.max(1, Math.min(4.5, nextScale)); applyZoomTransform(animate !== false); }
  function closeZoom() { overlay.classList.remove('av-open'); doc.body.classList.remove('av-zoom-open'); stageEl.innerHTML = ''; resetZoom(false); }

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
    stageEl.style.background = win.getComputedStyle(doc.body).backgroundColor || '#0e1117';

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
    titleEl.textContent = (ann && ann.textContent && ann.textContent.trim()) ? ann.textContent.trim() : state.cfg.zoomDefaultTitle;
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
  win.addEventListener('keydown', (e) => { if (e.key === 'Escape' && isZoomOpen()) closeZoom(); });

  vpEl.addEventListener('touchstart', (e) => {
    if (e.touches.length === 2) {
      e.preventDefault();
      state.dragging = false;
      state.pinchStartDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY) || 1;
      state.pinchStartScale = state.scale;
    } else if (e.touches.length === 1) {
      const now = Date.now();
      if (now - state.lastTapTime < 290) {
        e.preventDefault(); state.lastTapTime = 0;
        if (state.scale > 1.05) resetZoom(true); else setScale(2.0, true);
        return;
      }
      state.lastTapTime = now;
      if (state.scale > 1.02) {
        state.dragging = true; state.dragStartX = e.touches[0].clientX; state.dragStartY = e.touches[0].clientY;
        state.dragOriginTx = state.tx; state.dragOriginTy = state.ty;
      }
    }
  }, { passive: false });

  vpEl.addEventListener('touchmove', (e) => {
    if (e.touches.length === 2) {
      e.preventDefault();
      const dist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY) || 1;
      setScale(state.pinchStartScale * (dist / state.pinchStartDist), false);
    } else if (e.touches.length === 1 && state.dragging && state.scale > 1.02) {
      e.preventDefault();
      state.tx = state.dragOriginTx + (e.touches[0].clientX - state.dragStartX);
      state.ty = state.dragOriginTy + (e.touches[0].clientY - state.dragStartY);
      applyZoomTransform(false);
    }
  }, { passive: false });

  vpEl.addEventListener('touchend', (e) => { if (e.touches.length < 2) state.pinchStartDist = 0; if (e.touches.length === 0) state.dragging = false; });
  vpEl.addEventListener('wheel', (e) => { if (!isZoomOpen()) return; e.preventDefault(); setScale(state.scale + (e.deltaY < 0 ? 0.25 : -0.25), false); }, { passive: false });
  vpEl.addEventListener('dblclick', () => { if (state.scale > 1.05) resetZoom(true); else setScale(2.0, true); });
  vpEl.addEventListener('mousedown', (e) => {
    if (state.scale <= 1.02) return;
    state.dragging = true; state.dragStartX = e.clientX; state.dragStartY = e.clientY;
    state.dragOriginTx = state.tx; state.dragOriginTy = state.ty;
  });
  win.addEventListener('mousemove', (e) => {
    if (!state.dragging || !isZoomOpen()) return;
    state.tx = state.dragOriginTx + (e.clientX - state.dragStartX);
    state.ty = state.dragOriginTy + (e.clientY - state.dragStartY);
    applyZoomTransform(false);
  });
  win.addEventListener('mouseup', () => { state.dragging = false; });

  function enhanceCharts() {
    doc.querySelectorAll('[data-testid="stPlotlyChart"]').forEach((chartHost) => {
      let bar = chartHost.querySelector(':scope > .av-chart-toolbar');
      if (!bar) {
        bar = doc.createElement('div');
        bar.className = 'av-chart-toolbar';
        const btn = doc.createElement('button');
        btn.type = 'button';
        btn.className = 'av-zoom-trigger';
        btn.addEventListener('click', (ev) => { ev.preventDefault(); ev.stopPropagation(); openZoomForChart(chartHost); });
        bar.appendChild(btn);
        chartHost.insertBefore(bar, chartHost.firstChild);
      }
      const btn = bar.querySelector('.av-zoom-trigger');
      if (btn && btn.textContent !== state.cfg.zoomBtn) btn.textContent = state.cfg.zoomBtn;
    });
  }

  function syncHmiIframes() {
    doc.querySelectorAll('iframe:not([height="0"])').forEach((fe) => {
      try {
        const innerDoc = fe.contentDocument;
        const rootEl = innerDoc ? innerDoc.getElementById('hmi-root') : null;
        if (rootEl) {
          const h = Math.ceil(rootEl.getBoundingClientRect().height) + 2;
          if (h > 80) {
            fe.style.setProperty('height', h + 'px', 'important');
            fe.setAttribute('height', String(h));
          }
        }
        let p = fe.parentElement;
        for (let i = 0; i < 4 && p; i++) {
          if (p.getAttribute && p.getAttribute('data-testid') === 'stVerticalBlock') break;
          p.style.setProperty('height', 'auto', 'important');
          p.style.setProperty('min-height', '0px', 'important');
          p = p.parentElement;
        }
      } catch (e) {}
    });
  }

  let rafScheduled = false;
  function scheduleSync() {
    if (rafScheduled) return;
    rafScheduled = true;
    win.requestAnimationFrame(() => {
      rafScheduled = false;
      syncStickySlotsAndOffsets();
      syncHmiIframes();
      enhanceCharts();
    });
  }

  const mo = new MutationObserver(() => scheduleSync());
  mo.observe(doc.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-expanded', 'aria-selected'] });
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


def _clean_html(raw_html: str) -> str:
    """Strip leading indentation and empty lines so Streamlit Markdown never parses HTML as code."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def render_sticky_header(title_text: str) -> None:
    """Render the sticky top bar with title, compact quick-auth user popover, and language toggle."""
    prof = st.session_state.get("operator_profile", {})
    is_auth = bool(st.session_state.get("is_authenticated", False))
    has_saved = has_saved_operator_profile(prof)
    has_code = bool(prof.get("auth_hash") and prof.get("auth_salt"))
    raw_name = str(prof.get("name", "")).strip()
    short_name = (raw_name[:12] + "…") if len(raw_name) > 13 else raw_name

    if is_auth and has_saved:
        user_btn_label = f"🟢 {short_name}"
    elif has_code:
        user_btn_label = f"🔑 {short_name}" if short_name else T["topbar_user_signin"]
    else:
        user_btn_label = T["topbar_user_guest"]

    with st.container(key="av_sticky_header"):
        h_main, h_user, h_flag = st.columns([9.4, 2.2, 1.4], vertical_alignment="center")
        with h_main:
            st.markdown(
                f'<div class="av-title-block"><h1>{bidi_html(title_text)}</h1></div>',
                unsafe_allow_html=True,
            )
        with h_user:
            with st.popover(user_btn_label, use_container_width=False):
                display_user = raw_name if raw_name else T["topbar_status_guest"]
                perm_txt = T["op_perm_auth"] if is_auth else T["op_perm_ro"]
                perm_cls = "av-pill-auth" if is_auth else "av-pill-ro"
                n_custom_ponds = len([p for p in st.session_state.get("saved_ponds", []) if not p.get("is_default")])
                ponds_sub = T["topbar_saved_ponds_cnt"].format(n=n_custom_ponds)

                st.markdown(
                    f'<div class="av-topbar-user-card">'
                    f'<div><div class="av-topbar-user-name">{bidi_html(display_user)}</div>'
                    f'<div class="av-topbar-user-sub">{bidi_html(ponds_sub)}</div></div>'
                    f'<span class="av-pill {perm_cls}">{bidi_html(perm_txt)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                pending_pond = st.session_state.get("pending_custom_pond")
                if isinstance(pending_pond, dict) and pending_pond.get("name"):
                    st.warning(T["pond_pending_banner"].format(name=pending_pond["name"]))

                fb = st.session_state.get("auth_feedback")
                if fb:
                    if fb[0] == "ok":
                        st.success(fb[1])
                    else:
                        st.error(fb[1])

                tb_mode = st.session_state.get("topbar_auth_mode", "auto")
                if is_auth and has_saved and tb_mode != "setup":
                    c_lock, c_edit = st.columns(2, gap="small")
                    with c_lock:
                        if st.button(T["topbar_lock_btn"], key="btn_topbar_lock", use_container_width=True):
                            st.session_state["is_authenticated"] = False
                            st.session_state["topbar_auth_mode"] = "auto"
                            st.session_state["auth_feedback"] = None
                            st.rerun()
                    with c_edit:
                        if st.button(T["topbar_edit_profile"], key="btn_topbar_edit", use_container_width=True):
                            st.session_state["topbar_auth_mode"] = "setup"
                            st.session_state["auth_feedback"] = None
                            st.rerun()
                else:
                    show_verify = has_code and tb_mode != "setup"
                    if show_verify:
                        st.caption(T["topbar_signin_hint"])
                        top_pad_res = _auth_pad_comp(
                            rtl=is_he,
                            initialMode=str(prof.get("auth_mode", "pin")) if prof.get("auth_mode") in ("pin", "pattern") else "pin",
                            purpose="verify",
                            lblPinTab=T["pad_pin_tab"],
                            lblPatternTab=T["pad_pattern_tab"],
                            lblClear=T["pad_clear"],
                            lblDel=T["pad_del"],
                            lblBack=T["pad_back"],
                            lblPromptPin=T["pad_prompt_ver_pin"],
                            lblPromptPattern=T["pad_prompt_ver_pat"],
                            lblMinPointsErr=T["pad_min_pts"],
                            lblSubmitted=T["pad_captured"],
                            key="av_auth_pad_topbar_verify",
                        )
                        if _process_auth_pad_event(top_pad_res, "verify", prof, T, is_he, source="topbar"):
                            st.rerun()
                        if st.button(T["topbar_new_or_edit"], key="btn_topbar_switch_setup", use_container_width=True):
                            st.session_state["topbar_auth_mode"] = "setup"
                            st.session_state["auth_feedback"] = None
                            st.rerun()
                    else:
                        st.caption(T["topbar_quick_setup_hint"])
                        tb_name = st.text_input(
                            T["op_name_lbl"],
                            value=raw_name,
                            placeholder=T["op_name_ph"],
                            key=f"topbar_op_name_{lang}",
                        )
                        if tb_name.strip() != raw_name:
                            prof["name"] = tb_name.strip()
                            st.session_state["operator_profile"] = prof
                            _mark_localstorage_dirty()
                        top_pad_res = _auth_pad_comp(
                            rtl=is_he,
                            initialMode=str(prof.get("auth_mode", "pin")) if prof.get("auth_mode") in ("pin", "pattern") else "pin",
                            purpose="set",
                            lblPinTab=T["pad_pin_tab"],
                            lblPatternTab=T["pad_pattern_tab"],
                            lblClear=T["pad_clear"],
                            lblDel=T["pad_del"],
                            lblBack=T["pad_back"],
                            lblPromptPin=T["pad_prompt_set_pin"],
                            lblPromptPattern=T["pad_prompt_set_pat"],
                            lblMinPointsErr=T["pad_min_pts"],
                            lblSubmitted=T["pad_captured"],
                            key="av_auth_pad_topbar_set",
                        )
                        if _process_auth_pad_event(
                            top_pad_res,
                            "set",
                            prof,
                            T,
                            is_he,
                            source="topbar",
                            override_name=tb_name,
                        ):
                            st.rerun()
                        if has_code:
                            if st.button(T["topbar_back_signin"], key="btn_topbar_back_signin", use_container_width=True):
                                st.session_state["topbar_auth_mode"] = "auto"
                                st.session_state["auth_feedback"] = None
                                st.rerun()
        with h_flag:
            next_label = "🇮🇱 עב" if lang == "en" else "🇺🇸 EN"
            if st.button(next_label, key="corner_flag_toggle", help="Switch Language / החלף שפה"):
                switch_language("he" if lang == "en" else "en")


def render_active_pond_bar(
    active_spec: dict[str, Any],
    cfg: PondConfig,
    is_csv_mode: bool,
) -> None:
    """Render crisp SCADA status bar indicating active pond, dimensions, data source, and autonomy state."""
    p_name = pond_display_name(active_spec, lang)
    vol = cfg.volume_m3
    area = cfg.effective_area_m2
    depth = float(active_spec.get("avg_depth_m", round(vol / max(area, 1.0), 2)))
    dims_badge = T["default_dims_badge"] if active_spec.get("is_default") else T["custom_dims_badge"]
    src_badge = T["source_mode_csv"] if is_csv_mode else T["source_mode_sim"]
    src_cls = "av-pill-csv" if is_csv_mode else "av-pill-sim"

    autonomy_lvl = int(st.session_state.get("autonomy_level", 1))
    is_auth = bool(st.session_state.get("is_authenticated", False))
    perm_txt = T["op_perm_auth"] if is_auth else T["op_perm_ro"]
    perm_cls = "av-pill-auth" if is_auth else "av-pill-ro"
    lvl_txt = T["lvl_short"].format(lvl=ltr(str(autonomy_lvl)))

    dims_str = ltr(f"{vol:.0f} m³ ({area:.0f} m² × {depth:.2f} m)")
    html_block = _clean_html(
        f"""
        <div class="av-active-pond-bar">
          <div class="av-active-pond-main">
            {bidi_html(T["active_pond_prefix"])}: {bidi_html(p_name)} · {bidi_html(dims_str)} · {bidi_html(dims_badge)}
          </div>
          <div class="av-active-pond-pills">
            <span class="av-pill-tag {src_cls}">{bidi_html(src_badge)}</span>
            <span class="av-pill-tag">{bidi_html(lvl_txt)}</span>
            <span class="av-pill-tag {perm_cls}">{bidi_html(perm_txt)}</span>
          </div>
        </div>
        """
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_decisions_panel(
    status: dict,
    decision: dict,
    sev_display: str,
    autonomy_res: dict[str, Any] | None = None,
) -> None:
    """Render controller alerts and feeding/recirculation setpoint cards synced with active autonomy state."""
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

    use_active = bool(
        autonomy_res is not None
        and (
            autonomy_res.get("emergency_override")
            or autonomy_res.get("plc_interlock_active")
            or autonomy_res.get("applied_feed_kg") is not None
        )
    )
    if use_active and autonomy_res is not None:
        feed_kg_num = float(autonomy_res["hmi_feed_kg"])
        feed_pct_num = int(autonomy_res["hmi_feed_pct"])
        recirc_m3_num = float(autonomy_res["hmi_recirc_m3_hr"])
        recirc_pct_num = int(autonomy_res["hmi_recirc_pct"])
        if autonomy_res.get("emergency_override"):
            feed_reason = T["override_active_msg"]
            recirc_reason = T["override_recirc_note"]
        elif autonomy_res.get("plc_interlock_active"):
            feed_reason = T["plc_active_msg"]
            recirc_reason = T["plc_active_msg"]
        else:
            feed_reason = decision["feed_reason"]
            recirc_reason = decision["recirc_reason"]
    else:
        feed_kg_num = float(decision["recommended_daily_feed_kg"])
        feed_pct_num = int(decision["feed_multiplier_pct"])
        recirc_m3_num = float(decision["recommended_recirc_m3_hr"])
        recirc_pct_num = int(decision["recirc_multiplier_pct"])
        feed_reason = decision["feed_reason"]
        recirc_reason = decision["recirc_reason"]

    feed_val = ltr(f"{feed_kg_num:.2f}")
    feed_pct = ltr(f"({feed_pct_num}%)")
    st.markdown(
        f"""
        <div class="av-decision-card">
            <div class="av-decision-kicker">{html_lib.escape(T["feed_ctrl"])}</div>
            <div class="av-decision-val">{bidi_html(feed_val)} {html_lib.escape(T["unit_kg_day"])} {bidi_html(feed_pct)}</div>
            <div class="av-decision-reason">{bidi_html(feed_reason)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    recirc_val = ltr(f"{recirc_m3_num:.1f}")
    recirc_pct = ltr(f"({recirc_pct_num}%)")
    st.markdown(
        f"""
        <div class="av-decision-card">
            <div class="av-decision-kicker">{html_lib.escape(T["recirc_ctrl"])}</div>
            <div class="av-decision-val">{bidi_html(recirc_val)} {html_lib.escape(T["unit_m3_hr"])} {bidi_html(recirc_pct)}</div>
            <div class="av-decision-reason">{bidi_html(recirc_reason)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pixel_hmi(
    state: dict | pd.Series,
    status: dict,
    autonomy_res: dict[str, Any],
    cfg: PondConfig,
    open_temp_c: float,
    sev_display: str,
    scenario_label: str,
    pond_label: str,
) -> None:
    """Render compact Industrial Pixel HMI (<canvas> pixelated cross-section + HTML labels)."""
    sev = status["severity"]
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

    feed_kg = float(autonomy_res["hmi_feed_kg"])
    feed_pct = int(autonomy_res["hmi_feed_pct"])
    recirc_flow = float(autonomy_res["hmi_recirc_m3_hr"])
    recirc_pct = int(autonomy_res["hmi_recirc_pct"])

    sev_badge_cls = {
        "OK": "badge-ok",
        "INFO": "badge-info",
        "WARNING": "badge-warn",
        "CRITICAL": "badge-crit",
    }.get(sev, "badge-ok")

    if feed_pct == 0:
        feeder_tag = T["hmi_feeder_halted"]
        feeder_tag_cls = "badge-crit"
    elif feed_pct < 100:
        feeder_tag = T["hmi_feeder_throttled"]
        feeder_tag_cls = "badge-warn"
    else:
        feeder_tag = T["hmi_feeder_active"]
        feeder_tag_cls = "badge-ok"

    if tan_val >= 1.5 or nh3_val >= 0.05:
        bio_tag = T["hmi_bio_overload"]
        bio_tag_cls = "badge-crit"
    elif recirc_pct > 100:
        bio_tag = T["hmi_bio_boost"]
        bio_tag_cls = "badge-warn"
    else:
        bio_tag = T["hmi_bio_nominal"]
        bio_tag_cls = "badge-ok"

    hmi_cfg = json.dumps(
        {
            "rtl": is_he,
            "shadingPct": float(cfg.shading_pct),
            "pvKw": pv_kw,
            "doMgL": do_val,
            "tanMgL": tan_val,
            "severity": sev,
            "feedPct": feed_pct,
            "recircM3Hr": recirc_flow,
            "nominalRecircM3Hr": float(cfg.nominal_recirculation_m3_hr),
            "recircPct": recirc_pct,
        }
    )

    hmi_dir = "rtl" if is_he else "ltr"
    pond_title_full = f"{T['hmi_pond_lbl']} · {pond_label}"
    hmi_html = f"""
<!DOCTYPE html>
<html dir="{hmi_dir}">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    overflow: hidden;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #e2e8f0;
  }}
  .hmi-shell {{
    background: #0a1322;
    border: 1px solid #283a54;
    border-radius: 10px;
    padding: 10px 12px 11px 12px;
    width: 100%;
  }}
  .hmi-topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 8px;
    margin-bottom: 8px;
    border-bottom: 1px solid #1e2d44;
  }}
  .hmi-title {{
    font-size: 13px;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: 0.01em;
  }}
  .hmi-status-group {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .hmi-badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 700;
    border: 1px solid transparent;
    white-space: nowrap;
  }}
  .badge-ok {{ background: rgba(20, 184, 166, 0.16); border-color: rgba(20, 184, 166, 0.45); color: #5eead4; }}
  .badge-info {{ background: rgba(56, 189, 248, 0.16); border-color: rgba(56, 189, 248, 0.45); color: #7dd3fc; }}
  .badge-warn {{ background: rgba(245, 158, 11, 0.18); border-color: rgba(245, 158, 11, 0.50); color: #fcd34d; }}
  .badge-crit {{ background: rgba(239, 68, 68, 0.20); border-color: rgba(239, 68, 68, 0.55); color: #fca5a5; }}
  .badge-neutral {{ background: rgba(100, 116, 139, 0.20); border-color: rgba(100, 116, 139, 0.42); color: #cbd5e1; }}

  .hmi-stage {{
    width: 100%;
    max-width: 700px;
    margin: 0 auto 8px auto;
  }}
  #av-pixel-hmi {{
    display: block;
    width: 100%;
    height: auto;
    aspect-ratio: 320 / 128;
    image-rendering: -moz-crisp-edges;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    background: #070e1a;
    border: 1px solid #263954;
    border-radius: 6px;
  }}

  .hmi-hud-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 7px;
  }}
  .hmi-card {{
    background: #0f1b2e;
    border: 1px solid #24354d;
    border-radius: 7px;
    padding: 7px 9px;
    min-width: 0;
  }}
  .hmi-card-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    margin-bottom: 4px;
    flex-wrap: wrap;
  }}
  .hmi-card-title {{
    font-size: 11px;
    font-weight: 700;
    color: #94a3b8;
  }}
  .hmi-card-val {{
    font-size: 13px;
    font-weight: 700;
    color: #f8fafc;
    font-variant-numeric: tabular-nums;
    line-height: 1.3;
  }}
  .hmi-card-sub {{
    font-size: 11px;
    color: #cbd5e1;
    opacity: 0.88;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
    line-height: 1.35;
  }}
  .ltr {{
    direction: ltr;
    unicode-bidi: isolate;
    display: inline-block;
    white-space: nowrap;
  }}

  @media (max-width: 720px) {{
    .hmi-shell {{ padding: 8px 9px 9px 9px; }}
    .hmi-hud-grid {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
    }}
    .hmi-card-val {{ font-size: 12px; }}
    .hmi-card-sub {{ font-size: 10.2px; }}
  }}
</style>
</head>
<body>
  <div class="hmi-shell" id="hmi-root">
    <div class="hmi-topbar">
      <div class="hmi-title">{bidi_html(T["hmi_title"])}</div>
      <div class="hmi-status-group">
        <span class="hmi-badge {sev_badge_cls}">{bidi_html(sev_display)}</span>
        <span class="hmi-badge badge-neutral">{bidi_html(pond_label)}</span>
        <span class="hmi-badge badge-neutral">{bidi_html(scenario_label)}</span>
      </div>
    </div>

    <div class="hmi-stage">
      <canvas id="av-pixel-hmi" width="320" height="128"></canvas>
    </div>

    <div class="hmi-hud-grid">
      <div class="hmi-card">
        <div class="hmi-card-hdr">
          <span class="hmi-card-title">{bidi_html(T["hmi_solar_lbl"])}</span>
          <span class="hmi-badge badge-info"><span class="ltr">{cfg.shading_pct:.0f}%</span></span>
        </div>
        <div class="hmi-card-val"><span class="ltr">{pv_kw:.1f} kW</span></div>
        <div class="hmi-card-sub">{bidi_html(T["hmi_cooling"])}: <span class="ltr">{cooling_str}</span></div>
      </div>

      <div class="hmi-card">
        <div class="hmi-card-hdr">
          <span class="hmi-card-title">{bidi_html(pond_title_full)}</span>
          <span class="hmi-badge {sev_badge_cls}">{bidi_html(sev_display)}</span>
        </div>
        <div class="hmi-card-val"><span class="ltr">DO {do_val:.2f} mg/L ({do_pct:.0f}%)</span></div>
        <div class="hmi-card-sub">
          <span class="ltr">{temp_c:.1f}°C</span> · <span class="ltr">TAN {tan_val:.2f}</span> · <span class="ltr">NH₃ {nh3_val:.3f}</span>
        </div>
      </div>

      <div class="hmi-card">
        <div class="hmi-card-hdr">
          <span class="hmi-card-title">{bidi_html(T["hmi_feeder_lbl"])}</span>
          <span class="hmi-badge {feeder_tag_cls}">{bidi_html(feeder_tag)}</span>
        </div>
        <div class="hmi-card-val"><span class="ltr">{feed_kg:.2f}</span> {html_lib.escape(T["unit_kg_day"])}</div>
        <div class="hmi-card-sub">{bidi_html(T["hmi_feed_rate"])}: <span class="ltr">{feed_pct}%</span></div>
      </div>

      <div class="hmi-card">
        <div class="hmi-card-hdr">
          <span class="hmi-card-title">{bidi_html(T["hmi_bio_lbl"])}</span>
          <span class="hmi-badge {bio_tag_cls}">{bidi_html(bio_tag)}</span>
        </div>
        <div class="hmi-card-val"><span class="ltr">{recirc_flow:.1f}</span> {html_lib.escape(T["unit_m3_hr"])}</div>
        <div class="hmi-card-sub"><span class="ltr">{recirc_pct}% · NO₃/TAN {no3_tan:.1f}</span></div>
      </div>
    </div>
  </div>

<script>
(function() {{
  const CFG = {hmi_cfg};
  const canvas = document.getElementById('av-pixel-hmi');
  const ctx = canvas.getContext('2d');
  const W = 320;
  const H = 128;

  function px(x, w) {{
    const xi = Math.round(x);
    const wi = Math.round(w || 1);
    return CFG.rtl ? (W - xi - wi) : xi;
  }}

  function rect(x, y, w, h, color) {{
    ctx.fillStyle = color;
    ctx.fillRect(px(x, w), Math.round(y), Math.round(w), Math.round(h));
  }}

  function rawRect(x, y, w, h, color) {{
    ctx.fillStyle = color;
    ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
  }}

  const isCrit = CFG.severity === 'CRITICAL' || CFG.doMgL <= 4.0;
  const isWarn = CFG.severity === 'WARNING' || CFG.doMgL <= 5.0;
  const bubbleCount = isCrit ? 34 : (isWarn ? 22 : 11);
  const bubbleSpeed = isCrit ? 0.56 : (isWarn ? 0.36 : 0.20);
  const bubbles = [];
  for (let i = 0; i < bubbleCount; i++) {{
    bubbles.push({{
      x: 86 + ((i * 29) % 148),
      y: 48 + ((i * 17) % 52),
      sz: (i % 3 === 0) ? 2 : 1,
      spd: bubbleSpeed * (0.85 + (i % 4) * 0.12),
    }});
  }}

  const fish = [
    {{ x: 105, y: 66, vx: 0.18 }},
    {{ x: 158, y: 78, vx: -0.15 }},
    {{ x: 196, y: 60, vx: 0.14 }},
    {{ x: 132, y: 88, vx: -0.12 }},
  ];

  const pellets = [];
  for (let i = 0; i < 6; i++) {{
    pellets.push({{ phase: i * 5 }});
  }}

  let tick = 0;
  let pipePhase = 0;

  function drawFrame() {{
    tick++;
    const nomRecirc = Math.max(CFG.nominalRecircM3Hr || 45.0, 1.0);
    const recircRatio = Math.max(0.5, CFG.recircM3Hr / nomRecirc);
    pipePhase = (pipePhase + 0.34 * recircRatio) % 16;

    rawRect(0, 0, W, H, '#070e1a');
    for (let gx = 0; gx < W; gx += 16) rawRect(gx, 0, 1, H, '#0b1628');
    for (let gy = 0; gy < H; gy += 16) rawRect(0, gy, W, 1, '#0b1628');

    const spanX = 76;
    const spanW = 168;
    rect(82, 20, 3, 24, '#475569');
    rect(235, 20, 3, 24, '#475569');
    rect(spanX, 18, spanW, 2, '#64748b');

    const activeModules = Math.round((CFG.shadingPct / 100.0) * 12);
    const modW = 12;
    const modGap = 2;
    for (let m = 0; m < 12; m++) {{
      const mx = spanX + 1 + m * (modW + modGap);
      if (m < activeModules) {{
        rect(mx, 10, modW, 8, '#1e3a5f');
        rect(mx + 1, 11, modW - 2, 6, CFG.pvKw > 0.3 ? '#2563eb' : '#172554');
        rect(mx + 5, 11, 1, 6, '#64748b');
        rect(mx + 1, 14, modW - 2, 1, '#64748b');
        rect(mx, 21, modW, 20, 'rgba(15, 23, 42, 0.45)');
      }} else {{
        rect(mx, 13, modW, 2, '#334155');
      }}
    }}

    if (CFG.pvKw > 0.3) {{
      const rayShift = Math.floor(tick / 20) % 2;
      for (let r = 0; r < 6; r++) {{
        const rx = 92 + r * 26 + rayShift * 2;
        rect(rx, 3, 2, 2, '#94a3b8');
        rect(rx + 2, 5, 2, 2, '#64748b');
      }}
    }}
    rect(246, 10, 10, 10, '#1e293b');
    const pvLevel = Math.min(4, Math.ceil((CFG.pvKw / 55.0) * 4));
    for (let l = 0; l < 4; l++) {{
      rect(248 + l * 2, 13, 1, 4, l < pvLevel ? '#38bdf8' : '#334155');
    }}

    const tankX = 80;
    const tankY = 42;
    const tankW = 160;
    const tankH = 64;

    rect(tankX - 2, tankY, 2, tankH + 2, '#475569');
    rect(tankX + tankW, tankY, 2, tankH + 2, '#475569');
    rect(tankX - 2, tankY + tankH, tankW + 4, 3, '#475569');

    let waterBody = '#0b3547';
    let waterDeep = '#072736';
    let waveCrest = '#14b8a6';
    if (isCrit) {{
      waterBody = '#3b151e';
      waterDeep = '#290d14';
      waveCrest = '#ef4444';
    }} else if (isWarn) {{
      waterBody = '#3a2b12';
      waterDeep = '#281d0b';
      waveCrest = '#f59e0b';
    }}

    rect(tankX, tankY + 4, tankW, tankH - 4, waterBody);
    rect(tankX, tankY + 34, tankW, tankH - 34, waterDeep);

    const waveOffset = Math.floor(tick / 10);
    for (let wx = 0; wx < tankW; wx += 4) {{
      const wy = tankY + 4 + (((wx / 4 + waveOffset) % 3 === 0) ? -1 : 0);
      rect(tankX + wx, wy, 4, 1, waveCrest);
    }}

    rect(tankX + 12, tankY + tankH - 4, tankW - 24, 2, '#475569');
    for (let dx = 18; dx < tankW - 18; dx += 18) {{
      rect(tankX + dx, tankY + tankH - 5, 4, 1, isCrit ? '#7dd3fc' : '#38bdf8');
    }}

    for (let f = 0; f < fish.length; f++) {{
      const fi = fish[f];
      fi.x += fi.vx * (isCrit ? 1.5 : 1.0);
      if (fi.x < tankX + 8) {{ fi.x = tankX + 8; fi.vx = Math.abs(fi.vx); }}
      if (fi.x > tankX + tankW - 14) {{ fi.x = tankX + tankW - 14; fi.vx = -Math.abs(fi.vx); }}
      const fy = isCrit ? Math.min(fi.y, tankY + 26) : fi.y;
      rect(fi.x, fy, 5, 2, '#94a3b8');
      const tailX = fi.vx > 0 ? fi.x - 1 : fi.x + 5;
      rect(tailX, fy - 1, 1, 4, '#64748b');
    }}

    for (let b = 0; b < bubbles.length; b++) {{
      const bu = bubbles[b];
      bu.y -= bu.spd;
      if (bu.y < tankY + 6) bu.y = tankY + tankH - 6;
      const bx = bu.x + Math.round(Math.sin((tick + b * 7) * 0.12));
      rect(bx, bu.y, bu.sz, bu.sz, isCrit ? '#bae6fd' : '#7dd3fc');
    }}

    rect(22, 34, 30, 26, '#334155');
    rect(24, 36, 26, 22, '#1e293b');
    const fillCol = CFG.feedPct === 0 ? '#ef4444' : (CFG.feedPct < 100 ? '#f59e0b' : '#14b8a6');
    rect(26, 40, 22, 14, '#0f172a');
    rect(26, 46, 22, 8, fillCol);
    rect(26, 60, 3, 46, '#475569');
    rect(45, 60, 3, 46, '#475569');
    rect(52, 42, 30, 4, '#64748b');
    rect(34, 30, 6, 3, fillCol);

    if (CFG.feedPct === 0) {{
      rect(78, 41, 4, 6, '#ef4444');
    }} else {{
      const stepWait = CFG.feedPct < 100 ? 2 : 1;
      for (let p = 0; p < pellets.length; p++) {{
        if (CFG.feedPct < 100 && p % 2 === 1) continue;
        const py = 46 + ((Math.floor(tick / stepWait) + pellets[p].phase) % 14);
        if (py < tankY + 6) rect(79 + (p % 2), py, 1, 1, '#fbbf24');
      }}
    }}

    rect(240, 88, 28, 4, '#1e293b');
    rect(240, 87, 28, 1, '#475569');
    rect(240, 92, 28, 1, '#475569');

    rect(248, 84, 10, 10, '#334155');
    const rotorColor = CFG.recircPct > 100 ? '#38bdf8' : '#14b8a6';
    const rotorPhase = Math.floor(tick * 0.15 * recircRatio) % 2;
    rect(251 + rotorPhase, 87, 4, 4, rotorColor);

    rect(268, 54, 36, 52, '#334155');
    rect(270, 56, 32, 48, '#0f172a');
    let bioCol = '#0d9488';
    if (CFG.tanMgL >= 1.5) bioCol = '#dc2626';
    else if (CFG.tanMgL >= 1.0) bioCol = '#d97706';
    for (let my = 62; my < 96; my += 6) rect(273, my, 26, 3, bioCol);
    rect(282, 99, 8, 3, bioCol);

    rect(266, 38, 40, 12, '#1e293b');
    rect(266, 48, 40, 2, '#475569');
    for (let ax = 271; ax <= 299; ax += 7) {{
      rect(ax, 32, 2, 6, '#10b981');
      rect(ax - 1, 33, 4, 2, '#34d399');
    }}

    rect(236, 44, 30, 4, '#1e293b');
    rect(236, 43, 30, 1, '#475569');
    rect(236, 48, 30, 1, '#475569');

    const pulseCol = CFG.recircPct > 100 ? '#38bdf8' : '#14b8a6';
    for (let p = 0; p < 3; p++) {{
      const ix = 240 + ((pipePhase + p * 9) % 25);
      rect(ix, 89, 3, 2, pulseCol);
      const rx = 263 - ((pipePhase + p * 9) % 25);
      rect(rx, 45, 3, 2, pulseCol);
    }}

    requestAnimationFrame(drawFrame);
  }}

  function syncHeight() {{
    try {{
      const fe = window.frameElement;
      if (fe) {{
        const rootEl = document.getElementById('hmi-root');
        const h = rootEl ? Math.ceil(rootEl.getBoundingClientRect().height) + 2 : document.documentElement.scrollHeight;
        if (h > 80) {{
          fe.style.setProperty('height', h + 'px', 'important');
          fe.setAttribute('height', String(h));
          let p = fe.parentElement;
          for (let i = 0; i < 4 && p; i++) {{
            if (p.getAttribute && p.getAttribute('data-testid') === 'stVerticalBlock') break;
            p.style.setProperty('height', 'auto', 'important');
            p.style.setProperty('min-height', '0px', 'important');
            p = p.parentElement;
          }}
        }}
      }}
    }} catch (e) {{}}
  }}

  if (typeof ResizeObserver !== 'undefined') {{
    const ro = new ResizeObserver(syncHeight);
    ro.observe(document.getElementById('hmi-root'));
  }}
  window.addEventListener('resize', syncHeight);
  syncHeight();
  setTimeout(syncHeight, 40);
  setTimeout(syncHeight, 180);
  setTimeout(syncHeight, 450);

  drawFrame();
}})();
</script>
</body>
</html>
"""
    components.html(hmi_html, height=405, scrolling=False)


def render_scada_sensor_table(summary_rows: list[dict], title_text: str) -> None:
    """Render compact, high-contrast 24h SCADA sensor matrix with threshold cell highlights."""
    st.markdown(
        f'<div class="av-section-title">{bidi_html(title_text)}</div>',
        unsafe_allow_html=True,
    )
    col_fmt = {
        "do_mg_l": "{:.2f}",
        "temp_c": "{:.1f}",
        "tan_mg_l": "{:.2f}",
        "nh3_mg_l": "{:.3f}",
        "nitrate_mg_l": "{:.1f}",
        "ph": "{:.2f}",
        "pv_power_kw": "{:.1f}",
    }
    headers_html = f"<th>{bidi_html(T['scada_metric_hdr'])}</th>" + "".join(
        f"<th>{bidi_html(T['scada_cols'][col])}</th>" for col in SCADA_METRIC_COLS
    )
    body_rows = []
    for row_entry in summary_rows:
        rkey = row_entry["row_key"]
        row_cls = "av-row-current" if rkey == "current" else ""
        cells_html = f"<th>{bidi_html(T['scada_rows'][rkey])}</th>"
        for col in SCADA_METRIC_COLS:
            cell = row_entry["cells"][col]
            val_str = col_fmt[col].format(cell["value"])
            lvl = cell["level"]
            cell_cls = (
                "av-cell-critical"
                if lvl == "critical"
                else ("av-cell-warning" if lvl == "warning" else "av-cell-ok")
            )
            cells_html += f'<td class="{cell_cls}"><span dir="ltr" class="av-ltr">{val_str}</span></td>'
        body_rows.append(f'<tr class="{row_cls}">{cells_html}</tr>')

    table_dir = "rtl" if is_he else "ltr"
    html_block = _clean_html(
        f"""
        <div class="av-scada-table-wrap" dir="{table_dir}">
          <table class="av-scada-table">
            <thead><tr>{headers_html}</tr></thead>
            <tbody>{"".join(body_rows)}</tbody>
          </table>
        </div>
        """
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_command_and_alarm_log(
    alarm_entries: list[dict[str, str]],
    pond_name: str,
    operator_name: str,
    autonomy_level: int,
    command_history: list[dict[str, Any]],
) -> None:
    """Render formal SCADA Command & Alarm Log combining recent dispatched commands + live findings."""
    st.markdown(
        f'<div class="av-section-title">{bidi_html(T["alarm_log_title"])}</div>',
        unsafe_allow_html=True,
    )
    sev_cls_map = {
        "OK": "av-sev-ok",
        "INFO": "av-sev-info",
        "WARNING": "av-sev-warning",
        "CRITICAL": "av-sev-critical",
        "CMD": "av-sev-cmd",
    }

    merged_rows: list[dict[str, Any]] = []
    # Latest executed commands first
    for cmd_rec in reversed(command_history[-6:]):
        merged_rows.append(cmd_rec)
    # Followed by live sensor findings
    for item in alarm_entries:
        merged_rows.append(
            build_command_log_record(
                timestamp=item["timestamp"],
                pond_name=pond_name,
                operator_name=operator_name,
                autonomy_level=autonomy_level,
                severity=item["severity"],
                finding=item["finding"],
                action=item["action"],
            )
        )

    _unauth_op_names = {TEXT["en"]["op_unauth_name"], TEXT["he"]["op_unauth_name"]}
    _default_op_names = {TEXT["en"]["op_default_name"], TEXT["he"]["op_default_name"]}
    _default_pond_names = {DEFAULT_POND_SPEC["name_en"], DEFAULT_POND_SPEC["name_he"]}
    rows_html = []
    for rec in merged_rows:
        sev = str(rec["severity"])
        sev_label = T["severity_map"].get(sev, sev)
        sev_cls = sev_cls_map.get(sev, "av-sev-info")
        lvl_str = T["lvl_short"].format(lvl=ltr(str(rec["autonomy_level"])))
        raw_pond = str(rec.get("pond_name", ""))
        disp_pond = (
            pond_display_name(DEFAULT_POND_SPEC, lang)
            if raw_pond in _default_pond_names
            else raw_pond
        )
        raw_op = str(rec.get("operator_name", ""))
        if rec.get("op_unauth") or raw_op in _unauth_op_names:
            disp_op = T["op_unauth_name"]
        elif raw_op in _default_op_names:
            disp_op = T["op_default_name"]
        else:
            disp_op = raw_op
        disp_finding = str(rec.get(f"finding_{lang}") or rec.get("finding", ""))
        disp_action = str(rec.get(f"action_{lang}") or rec.get("action", ""))
        rows_html.append(
            f"<tr>"
            f'<td><span class="av-sev-pill {sev_cls}">{html_lib.escape(sev_label)}</span></td>'
            f'<td><span dir="ltr" class="av-ltr">{html_lib.escape(str(rec["timestamp"]))}</span></td>'
            f"<td>{bidi_html(disp_pond)}</td>"
            f"<td>{bidi_html(disp_op)}</td>"
            f"<td>{bidi_html(lvl_str)}</td>"
            f"<td>{bidi_html(disp_finding)}</td>"
            f"<td>{bidi_html(disp_action)}</td>"
            f"</tr>"
        )

    table_dir = "rtl" if is_he else "ltr"
    cols = T["alarm_cols"]
    html_block = _clean_html(
        f"""
        <div class="av-scada-table-wrap" dir="{table_dir}">
          <table class="av-alarm-table">
            <thead>
              <tr>
                <th>{bidi_html(cols["severity"])}</th>
                <th>{bidi_html(cols["timestamp"])}</th>
                <th>{bidi_html(cols["pond"])}</th>
                <th>{bidi_html(cols["operator"])}</th>
                <th>{bidi_html(cols["autonomy"])}</th>
                <th>{bidi_html(cols["finding"])}</th>
                <th>{bidi_html(cols["action"])}</th>
              </tr>
            </thead>
            <tbody>{"".join(rows_html)}</tbody>
          </table>
        </div>
        """
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_operational_summary(summary: dict[str, float], is_csv_mode: bool) -> None:
    """Render purely physical operational summary cards + explicit Simulation/CSV source notice."""
    daily_kwh_str = ltr(f"{summary['daily_pv_kwh']:.0f} kWh/d")
    monthly_kwh_str = ltr(f"~{summary['monthly_pv_kwh']:,.0f} kWh/mo")
    horizon_saved_str = ltr(f"{summary['horizon_feed_saved_kg']:.1f} kg")
    current_saved_str = ltr(f"{summary['current_feed_saved_kg']:.1f} kg/d")
    biomass_str = ltr(f"{summary['protected_biomass_kg']:,.0f} kg")
    lead_str = ltr("6h")
    notice_txt = T["impact_notice_csv"] if is_csv_mode else T["impact_notice_sim"]

    html_block = _clean_html(
        f"""
        <div class="av-impact-shell">
          <div class="av-section-title">{bidi_html(T["impact_title"])}</div>
          <div class="av-impact-grid">
            <div class="av-impact-card">
              <div class="av-impact-kicker">{bidi_html(T["impact_pv_title"])}</div>
              <div class="av-impact-val">{bidi_html(daily_kwh_str)}</div>
              <div class="av-impact-meta">
                {bidi_html(T["impact_pv_mo"])}: <strong>{bidi_html(monthly_kwh_str)}</strong><br/>
                {bidi_html(T["impact_pv_sub"])}
              </div>
            </div>
            <div class="av-impact-card">
              <div class="av-impact-kicker">{bidi_html(T["impact_feed_title"])}</div>
              <div class="av-impact-val">{bidi_html(horizon_saved_str)}</div>
              <div class="av-impact-meta">
                {bidi_html(T["impact_feed_now"])}: <strong>{bidi_html(current_saved_str)}</strong><br/>
                {bidi_html(T["impact_feed_sub"].format(days=ltr(str(summary["sim_days"]))))}
              </div>
            </div>
            <div class="av-impact-card">
              <div class="av-impact-kicker">{bidi_html(T["impact_bio_title"])}</div>
              <div class="av-impact-val">{bidi_html(biomass_str)} · {bidi_html(lead_str)}</div>
              <div class="av-impact-meta">
                {bidi_html(T["impact_bio_sub"])}<br/>
                {bidi_html(T["impact_bio_vs"])}
              </div>
            </div>
          </div>
          <div class="av-impact-notice">{bidi_html(notice_txt)}</div>
        </div>
        """
    )
    st.markdown(html_block, unsafe_allow_html=True)


def _fmt_cmd_actions(
    feed_kg: float, feed_pct: int, recirc_m3: float, recirc_pct: int
) -> tuple[str, str]:
    """Return bilingual (action_en, action_he) command summary strings."""
    f_kg = f"{float(feed_kg):.2f}"
    f_pct = f"{int(feed_pct)}%"
    r_m3 = f"{float(recirc_m3):.1f}"
    r_pct = f"{int(recirc_pct)}%"
    a_en = f"Feed {f_kg} kg/d ({f_pct}) | Recirc {r_m3} m³/hr ({r_pct})"
    a_he = f"האכלה {ltr(f_kg)} ק״ג/יום ({ltr(f_pct)}) | סחרור {ltr(r_m3)} מ״ק/שעה ({ltr(r_pct)})"
    return a_en, a_he


def render_autonomy_controls(
    autonomy_res: dict[str, Any],
    decision: dict[str, Any],
    current_row: dict[str, Any] | pd.Series,
    pond_name: str,
    operator_name: str,
) -> dict[str, Any]:
    """Render Autonomy Level 1-3 actuator bar, Approve button (Level 2), and Emergency Override (Level 3)."""
    lvl = int(autonomy_res["autonomy_level"])
    is_auth = bool(st.session_state.get("is_authenticated", False))
    override_active = bool(st.session_state.get("emergency_override", False))

    if override_active:
        msg = T["override_active_msg"]
        bar_cls = "av-ctrl-bar av-ctrl-bar-crit"
    elif autonomy_res["plc_interlock_active"]:
        msg = T["plc_active_msg"]
        bar_cls = "av-ctrl-bar av-ctrl-bar-crit"
    elif lvl == 1:
        msg = T["lvl1_advisory_msg"]
        bar_cls = "av-ctrl-bar"
    elif lvl == 2:
        if autonomy_res["applied_feed_kg"] is not None:
            msg = T["lvl2_dispatched_msg"].format(
                op=operator_name,
                feed=ltr(f"{autonomy_res['applied_feed_kg']:.2f}"),
                fp=ltr(str(autonomy_res["applied_feed_pct"])),
                rec=ltr(f"{autonomy_res['applied_recirc_m3_hr']:.1f}"),
                rp=ltr(str(autonomy_res["applied_recirc_pct"])),
            )
        else:
            msg = T["lvl2_pending_msg"]
        bar_cls = "av-ctrl-bar"
    else:
        msg = T["lvl3_auto_msg"].format(
            feed=ltr(f"{autonomy_res['applied_feed_kg']:.2f}"),
            fp=ltr(str(autonomy_res["applied_feed_pct"])),
            rec=ltr(f"{autonomy_res['applied_recirc_m3_hr']:.1f}"),
            rp=ltr(str(autonomy_res["applied_recirc_pct"])),
        )
        bar_cls = "av-ctrl-bar"

    st.markdown(
        f'<div class="{bar_cls}"><strong>{bidi_html(T["ctrl_bar_title"])}:</strong> {bidi_html(msg)}</div>',
        unsafe_allow_html=True,
    )

    if lvl == 2 and not override_active and not autonomy_res["plc_interlock_active"]:
        c_app, c_note = st.columns([1.3, 2.7], vertical_alignment="center")
        with c_app:
            if st.button(
                T["approve_cmd_btn"],
                key="btn_approve_dispatch_cmd",
                type="primary",
                disabled=not is_auth,
                use_container_width=True,
            ):
                approved = {
                    "feed_pct": int(decision["feed_multiplier_pct"]),
                    "feed_kg": float(decision["recommended_daily_feed_kg"]),
                    "recirc_pct": int(decision["recirc_multiplier_pct"]),
                    "recirc_m3_hr": float(decision["recommended_recirc_m3_hr"]),
                }
                st.session_state["approved_setpoints"] = approved
                a_en, a_he = _fmt_cmd_actions(
                    approved["feed_kg"],
                    approved["feed_pct"],
                    approved["recirc_m3_hr"],
                    approved["recirc_pct"],
                )
                rec_ok = build_command_log_record(
                    timestamp=current_row.get("timestamp"),
                    pond_name=pond_name,
                    operator_name=operator_name,
                    autonomy_level=2,
                    severity="CMD",
                    finding="אישור פקודה על ידי מפעיל" if is_he else "Operator Command Approval",
                    action=a_he if is_he else a_en,
                )
                rec_ok.update(
                    {
                        "op_unauth": not is_auth,
                        "finding_en": "Operator Command Approval",
                        "finding_he": "אישור פקודה על ידי מפעיל",
                        "action_en": a_en,
                        "action_he": a_he,
                    }
                )
                st.session_state["command_log"].append(rec_ok)
                st.rerun()
        with c_note:
            if not is_auth:
                st.caption(T["approve_locked_msg"])

    if lvl == 3 or override_active:
        ovr_label = T["override_btn_release"] if override_active else T["override_btn_engage"]
        if st.button(
            ovr_label,
            key="btn_manual_override",
            type="secondary" if override_active else "primary",
        ):
            next_ovr = not override_active
            st.session_state["emergency_override"] = next_ovr
            rec_ovr = build_command_log_record(
                timestamp=current_row.get("timestamp"),
                pond_name=pond_name,
                operator_name=operator_name,
                autonomy_level=lvl,
                severity="CRITICAL" if next_ovr else "CMD",
                finding=(
                    ("הופעלה עקיפה ידנית / עצירת חירום" if next_ovr else "שוחררה עקיפה ידנית")
                    if is_he
                    else ("Manual Override Engaged" if next_ovr else "Manual Override Released")
                ),
                action=(
                    ("האכלה ננעלה ל-0% (עצירת חירום)" if next_ovr else "חזרה לבקרה סגורה")
                    if is_he
                    else ("Feed locked at 0% (Emergency Stop)" if next_ovr else "Returned to closed-loop")
                ),
            )
            rec_ovr.update(
                {
                    "op_unauth": not is_auth,
                    "finding_en": "Manual Override Engaged" if next_ovr else "Manual Override Released",
                    "finding_he": "הופעלה עקיפה ידנית / עצירת חירום" if next_ovr else "שוחררה עקיפה ידנית",
                    "action_en": "Feed locked at 0% (Emergency Stop)" if next_ovr else "Returned to closed-loop",
                    "action_he": "האכלה ננעלה ל-0% (עצירת חירום)" if next_ovr else "חזרה לבקרה סגורה",
                }
            )
            st.session_state["command_log"].append(rec_ovr)
            st.rerun()

    # Log autonomous closed-loop changes in Level 3 automatically (deduplicated by signature)
    if lvl == 3 and not override_active and autonomy_res["command_dispatched"]:
        sig = (
            pond_name,
            autonomy_res["applied_feed_pct"],
            autonomy_res["applied_recirc_pct"],
            autonomy_res["plc_interlock_active"],
        )
        if sig != st.session_state.get("last_auto_cmd_sig"):
            st.session_state["last_auto_cmd_sig"] = sig
            f_en = "Hard PLC DO < 4.0 mg/L Interlock" if autonomy_res["plc_interlock_active"] else "Autonomous Closed-Loop Update"
            f_he = "הפעלת הגנת PLC קשיחה (DO < 4.0)" if autonomy_res["plc_interlock_active"] else "עדכון בקרה סגורה אוטונומית"
            a_en, a_he = _fmt_cmd_actions(
                autonomy_res["applied_feed_kg"],
                autonomy_res["applied_feed_pct"],
                autonomy_res["applied_recirc_m3_hr"],
                autonomy_res["applied_recirc_pct"],
            )
            rec_auto = build_command_log_record(
                timestamp=current_row.get("timestamp"),
                pond_name=pond_name,
                operator_name=operator_name,
                autonomy_level=3,
                severity="CRITICAL" if autonomy_res["plc_interlock_active"] else "CMD",
                finding=f_he if is_he else f_en,
                action=a_he if is_he else a_en,
            )
            rec_auto.update(
                {
                    "op_unauth": not is_auth,
                    "finding_en": f_en,
                    "finding_he": f_he,
                    "action_en": a_en,
                    "action_he": a_he,
                }
            )
            st.session_state["command_log"].append(rec_auto)

    return autonomy_res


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
    volume_m3: float,
    surface_area_m2: float | None,
    nominal_recirc_m3_hr: float,
    inject_events: bool,
    use_real_weather: bool,
):
    cfg = PondConfig(
        volume_m3=volume_m3,
        surface_area_m2=surface_area_m2,
        shading_pct=shading_pct,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
        nominal_recirculation_m3_hr=nominal_recirc_m3_hr,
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
        volume_m3=volume_m3,
        surface_area_m2=surface_area_m2,
        shading_pct=0.0,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
        nominal_recirculation_m3_hr=nominal_recirc_m3_hr,
    )
    unshaded_raw = simulate_multiloop_pond(
        days=days, config=unshaded_cfg, inject_events=False, seed=42, external_weather=weather_df
    )
    unshaded_feat = engineer_features(unshaded_raw)

    return cfg, raw, feat, labeled, anomaly_res, ew_hypoxia, ew_tan, unshaded_feat, used_live_weather


# Sidebar Controls & Saved Ponds
st.sidebar.title(T["controls_header"])

st.sidebar.subheader(T["saved_ponds_hdr"])
active_pond_id = st.session_state["active_pond_id"]
if st.sidebar.button(
    pond_display_name(DEFAULT_POND_SPEC, lang),
    key="sidebar_select_default_pond",
    type="primary" if active_pond_id == DEFAULT_POND_ID else "secondary",
    use_container_width=True,
):
    st.session_state["active_pond_id"] = DEFAULT_POND_ID
    _apply_pond_sliders(DEFAULT_POND_SPEC)
    _mark_localstorage_dirty()
    st.rerun()

for pond_item in list(st.session_state["saved_ponds"]):
    pid = str(pond_item["id"])
    p_lbl = f"{pond_display_name(pond_item, lang)} ({float(pond_item['volume_m3']):.0f} m³)"
    sp_col1, sp_col2 = st.sidebar.columns([5, 1], gap="small")
    with sp_col1:
        if st.button(
            p_lbl,
            key=f"sidebar_select_pond_{pid}",
            type="primary" if active_pond_id == pid else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_pond_id"] = pid
            _apply_pond_sliders(pond_item)
            _mark_localstorage_dirty()
            st.rerun()
    with sp_col2:
        if st.button("×", key=f"sidebar_del_pond_{pid}", use_container_width=True):
            st.session_state["saved_ponds"] = [p for p in st.session_state["saved_ponds"] if p.get("id") != pid]
            if st.session_state["active_pond_id"] == pid:
                st.session_state["active_pond_id"] = DEFAULT_POND_ID
                _apply_pond_sliders(DEFAULT_POND_SPEC)
            _mark_localstorage_dirty()
            st.rerun()

active_pond_spec = get_active_pond_spec()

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
    T["salinity"], 0.5, 35.0, float(st.session_state["_salinity_ppt"]), step=0.5, key=f"w_salinity_ppt_{lang}"
)
mullet_kg = st.sidebar.slider(
    T["mullet"], 100, 10000, int(st.session_state["_mullet_kg"]), step=50, key=f"w_mullet_kg_{lang}"
)
prawn_kg = st.sidebar.slider(
    T["prawn"], 0, 3000, int(st.session_state["_prawn_kg"]), step=25, key=f"w_prawn_kg_{lang}"
)
st.session_state["_shading_pct"] = shading_pct
st.session_state["_salinity_ppt"] = salinity_ppt
st.session_state["_mullet_kg"] = mullet_kg
st.session_state["_prawn_kg"] = prawn_kg

if mode_idx != 1:
    days = st.sidebar.slider(
        T["days"], 30, 90, int(st.session_state["_days"]), step=15, key=f"w_days_{lang}"
    )
    inject_events = st.sidebar.checkbox(
        T["inject"], value=bool(st.session_state["_inject_events"]), key=f"w_inject_events_{lang}"
    )
    st.session_state["_days"] = days
    st.session_state["_inject_events"] = inject_events
    use_real_weather = mode_idx == 0
else:
    days = int(st.session_state["_days"])
    inject_events = bool(st.session_state["_inject_events"])
    use_real_weather = False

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

thresholds = WaterQualityThresholds()
is_csv_mode = mode_idx == 1

active_cfg = pond_spec_to_config(
    active_pond_spec,
    shading_override=shading_pct,
    salinity_override=salinity_ppt,
    mullet_override=float(mullet_kg),
    prawn_override=float(prawn_kg),
)
active_pond_name = pond_display_name(active_pond_spec, lang)
active_op_name = active_operator_display(lang)
safety_bounds_dict = st.session_state.get("safety_bounds", {})
safety_limits = SafetyLimits(
    feed_min_pct=int(safety_bounds_dict.get("feed_min_pct", 0)),
    feed_max_pct=int(safety_bounds_dict.get("feed_max_pct", 100)),
    recirc_min_pct=int(safety_bounds_dict.get("recirc_min_pct", 80)),
    recirc_max_pct=int(safety_bounds_dict.get("recirc_max_pct", 140)),
)
autonomy_level = int(st.session_state.get("autonomy_level", 1))
is_authenticated = bool(st.session_state.get("is_authenticated", False))
emergency_override = bool(st.session_state.get("emergency_override", False))

# Compute simulation or prepare CSV state
if not is_csv_mode:
    cfg, raw, feat, labeled, anomaly_res, ew_hypoxia, ew_tan, unshaded_feat, used_live = run_simulated_pipeline(
        days,
        shading_pct,
        salinity_ppt,
        float(mullet_kg),
        float(prawn_kg),
        active_cfg.volume_m3,
        active_cfg.surface_area_m2,
        active_cfg.nominal_recirculation_m3_hr,
        inject_events,
        use_real_weather,
    )
    weather_label = T["weather_live"] if used_live else T["weather_offline"]
    render_sticky_header(T["title"])
    st.markdown(
        f'<div class="av-caption">'
        f'{html_lib.escape(T["caption_prefix"])}: <strong>{bidi_html(weather_label)}</strong> · {bidi_html(T["caption_chem"])}'
        f"</div>",
        unsafe_allow_html=True,
    )
else:
    cfg = active_cfg
    render_sticky_header(T["csv_title"])
    st.markdown(
        f'<div class="av-caption">{bidi_html(T["caption_chem"])}</div>',
        unsafe_allow_html=True,
    )
    use_sample = bool(st.session_state.get("use_sample_csv", False))
    feat_csv = None
    dataset_badge = ""
    if uploaded is not None or use_sample:
        if use_sample or uploaded is None:
            raw_csv = load_real_pond_csv(
                str(SAMPLE_CSV_PATH), default_salinity_ppt=salinity_ppt, shading_pct=shading_pct
            )
            dataset_badge = T["csv_sample_badge"]
        else:
            raw_csv = load_real_pond_csv(
                uploaded, default_salinity_ppt=salinity_ppt, shading_pct=shading_pct
            )
            dataset_badge = T["csv_upload_badge"].format(rows=ltr(str(len(raw_csv))))

        if stress_choice != "None":
            raw_csv = inject_stress_test_event(raw_csv, scenario=stress_choice)
        feat_csv = engineer_features(raw_csv)
        if "pv_power_kw" not in feat_csv.columns:
            hrs_csv = pd.to_datetime(feat_csv["timestamp"]).dt.hour.to_numpy()
            raw_sol_csv = np.maximum(0.0, np.sin(np.pi * (hrs_csv - 6) / 12.0)) * 900.0
            feat_csv["pv_power_kw"] = np.round(
                estimate_solar_pv_power_kw(
                    raw_solar_w_m2=raw_sol_csv,
                    ambient_temp_c=feat_csv["temp_c"].to_numpy(),
                    pond_area_m2=cfg.effective_area_m2,
                    shading_pct=cfg.shading_pct,
                ),
                2,
            )

render_active_pond_bar(active_pond_spec, cfg, is_csv_mode)

tab1, tab2, tab3, tab4, tab5 = st.tabs(T["tabs"])

with tab1:
    if is_csv_mode:
        if feat_csv is None:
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
        else:

            repaired_count = int(feat_csv["sensor_quality_flag"].sum())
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

            if stress_choice != "None" and len(feat_csv) >= 10:
                s_idx = int(np.clip(len(feat_csv) * 0.75, 1, len(feat_csv) - 9))
                if stress_choice == "night_hypoxia":
                    default_csv_idx = int(feat_csv["do_mg_l"].iloc[s_idx : s_idx + 8].idxmin())
                elif stress_choice == "biofilter_failure":
                    default_csv_idx = int(feat_csv["tan_mg_l"].iloc[s_idx : s_idx + 8].idxmax())
                else:
                    default_csv_idx = s_idx
            else:
                default_csv_idx = max(len(feat_csv) - 1, 0)

            csv_hour_idx = st.slider(
                T["csv_hour_slider"],
                0,
                max(len(feat_csv) - 1, 1),
                default_csv_idx,
                key=f"csv_hour_{stress_choice}_{use_sample}_{len(feat_csv)}",
            )
            latest = feat_csv.iloc[csv_hour_idx]
            status = evaluate_pond_status(latest, thresholds, lang=lang)
            decision = recommend_feeding_and_recirculation(latest, cfg, thresholds, lang=lang)
            sev_display = T["severity_map"][status["severity"]]

            autonomy_res = resolve_autonomy_control(
                autonomy_level=autonomy_level,
                is_authenticated=is_authenticated,
                emergency_override=emergency_override,
                recommended_decision=decision,
                current_row=latest,
                config=cfg,
                safety_limits=safety_limits,
                approved_setpoints=st.session_state.get("approved_setpoints"),
            )

            open_temp_csv = float(latest["temp_c"]) + 4.5 * (cfg.shading_pct / 100.0)
            render_pixel_hmi(
                latest,
                status,
                autonomy_res,
                cfg,
                open_temp_csv,
                sev_display,
                T["stress_labels"][stress_choice],
                active_pond_name,
            )
            render_autonomy_controls(autonomy_res, decision, latest, active_pond_name, active_op_name)

            c1, c2, c3, c4 = st.columns(4)
            csv_do_sat = ltr(f"{latest['do_pct_sat']:.0f}%")
            csv_nh3 = ltr(f"NH₃: {latest['nh3_mg_l']:.3f} mg/L")
            c1.metric(T["kpi_do"], f"{latest['do_mg_l']:.2f} mg/L", f"{csv_do_sat} {T['sat']}")
            c2.metric(T["kpi_temp"], f"{latest['temp_c']:.1f}°C")
            c3.metric(T["kpi_tan"], f"{latest['tan_mg_l']:.2f} mg/L", csv_nh3)
            c4.metric(
                T["feed_ctrl"],
                f"{autonomy_res['hmi_feed_kg']:.1f} {T['unit_kg_day']}",
                f"{ltr(str(autonomy_res['hmi_feed_pct']) + '%')} · {sev_display}",
            )

            csv_win_24h = feat_csv.iloc[max(0, csv_hour_idx - 23) : csv_hour_idx + 1]
            csv_summary_rows = compute_24h_sensor_summary(csv_win_24h, latest, thresholds)
            render_scada_sensor_table(csv_summary_rows, T["scada_table_title"])

            csv_alarms = build_alarm_log_entries(latest, status, decision, thresholds, None, lang=lang)
            render_command_and_alarm_log(
                csv_alarms,
                active_pond_name,
                active_op_name,
                autonomy_level,
                st.session_state["command_log"],
            )

            col_c_l, col_c_r = st.columns([2, 1])
            with col_c_l:
                st.subheader(T["csv_chart_title"])
                fig_csv = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.14,
                    subplot_titles=(ltr("DO & TAN (mg/L)"), ltr("NH₃ (mg/L)")),
                )
                fig_csv.add_trace(go.Scatter(x=feat_csv["timestamp"], y=feat_csv["do_mg_l"], name="DO (mg/L)", line=dict(color="#38bdf8", width=2.3)), row=1, col=1)
                repaired_rows = feat_csv[feat_csv["sensor_quality_flag"]]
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
                fig_csv.add_trace(go.Scatter(x=feat_csv["timestamp"], y=feat_csv["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#14b8a6", width=2.2)), row=1, col=1)
                fig_csv.add_trace(go.Scatter(x=feat_csv["timestamp"], y=feat_csv["nh3_mg_l"], name="NH₃ (mg/L)", line=dict(color="#ef4444", width=2.2)), row=2, col=1)
                fig_csv.add_hline(y=thresholds.nh3_critical_mg_l, line_dash="dash", line_color="#ef4444", row=2, col=1)
                fig_csv.add_vline(x=latest["timestamp"], line_dash="dot", line_color="rgba(148,163,184,0.75)")
                st.plotly_chart(style_fig(fig_csv, 430), use_container_width=True, config=PLOTLY_CONFIG)
            with col_c_r:
                render_decisions_panel(status, decision, sev_display, autonomy_res)
    else:
        st.session_state.setdefault("active_scenario", "baseline")
        st.markdown(
            f'<div class="av-scenario-kicker">{bidi_html(T["scenario_kicker"])}</div>',
            unsafe_allow_html=True,
        )
        with st.container(key="av_scenario_pills"):
            p_cols = st.columns(4, gap="small")
            for idx, sc_key in enumerate(SCENARIO_KEYS):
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
        current_row, current_risk, open_pond_temp_c = apply_test_scenario(
            base_row, unshaded_feat, cfg, active_scenario
        )

        status = evaluate_pond_status(current_row, thresholds, lang=lang)
        decision = recommend_feeding_and_recirculation(
            current_row, cfg, thresholds, hypoxia_prob_6h=current_risk, lang=lang
        )
        sev_display = T["severity_map"][status["severity"]]
        avg_daily_kwh = float(feat["pv_power_kw"].sum() / max(len(feat) / 24.0, 1.0))

        autonomy_res = resolve_autonomy_control(
            autonomy_level=autonomy_level,
            is_authenticated=is_authenticated,
            emergency_override=emergency_override,
            recommended_decision=decision,
            current_row=current_row,
            config=cfg,
            safety_limits=safety_limits,
            approved_setpoints=st.session_state.get("approved_setpoints"),
        )

        render_pixel_hmi(
            current_row,
            status,
            autonomy_res,
            cfg,
            open_pond_temp_c,
            sev_display,
            T["scenarios"][active_scenario],
            active_pond_name,
        )

        render_autonomy_controls(autonomy_res, decision, current_row, active_pond_name, active_op_name)

        c1, c2, c3, c4, c5 = st.columns(5)
        do_sat_txt = ltr(f"{current_row['do_pct_sat']:.0f}%")
        shade_txt = ltr(f"{shading_pct}%")
        nh3_txt = ltr(f"NH₃: {current_row['nh3_mg_l']:.3f} mg/L")
        pv_now_txt = ltr(f"{current_row['pv_power_kw']:.1f} kW")
        c1.metric(T["kpi_do"], f"{current_row['do_mg_l']:.2f} mg/L", f"{do_sat_txt} {T['sat']}")
        c2.metric(T["kpi_temp"], f"{current_row['temp_c']:.1f}°C", f"{T['shade_short']}: {shade_txt}")
        c3.metric(T["kpi_tan"], f"{current_row['tan_mg_l']:.2f} mg/L", nh3_txt)
        c4.metric(T["kpi_risk"], f"{current_risk * 100:.1f}%", sev_display)
        c5.metric(T["kpi_pv"], f"{avg_daily_kwh:.0f} kWh/d", f"{T['now']}: {pv_now_txt}")

        win24_start = max(0, hour_idx - 23)
        win24_df = build_scenario_window(
            merged_tail.iloc[win24_start : hour_idx + 1],
            current_row,
            active_scenario,
        )
        scada_rows = compute_24h_sensor_summary(win24_df, current_row, thresholds)
        render_scada_sensor_table(scada_rows, T["scada_table_title"])

        alarm_entries = build_alarm_log_entries(
            current_row, status, decision, thresholds, current_risk, lang=lang
        )
        render_command_and_alarm_log(
            alarm_entries,
            active_pond_name,
            active_op_name,
            autonomy_level,
            st.session_state["command_log"],
        )

        col_left, col_right = st.columns([2, 1])
        with col_left:
            window_start = max(0, hour_idx - 72)
            window_df = build_scenario_window(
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
                go.Scatter(x=window_df["timestamp"], y=window_df["temp_c"], name="Temp (°C)", line=dict(color="#f59e0b", width=1.8, dash="dot")),
                row=1,
                col=1,
                secondary_y=True,
            )
            fig.add_trace(
                go.Scatter(x=window_df["timestamp"], y=window_df["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#14b8a6", width=2.2)),
                row=2,
                col=1,
            )
            fig.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="#ef4444", row=2, col=1)
            st.plotly_chart(style_fig(fig, 440), use_container_width=True, config=PLOTLY_CONFIG)

        with col_right:
            render_decisions_panel(status, decision, sev_display, autonomy_res)

        summary = compute_operational_summary(feat, merged_tail, cfg, decision, thresholds)
        render_operational_summary(summary, is_csv_mode=False)

with tab2:
    if is_csv_mode:
        st.info(T["csv_tabs_notice"])
    else:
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
        m3.metric(T["pv_yield"], f"{avg_daily_kwh:.0f} kWh/d", f"{T['peak']} {pv_peak_txt}")

        fig_shade = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.14,
            subplot_titles=(T["chart_temp_cmp"], T["chart_pv_kw"]),
        )
        fig_shade.add_trace(
            go.Scatter(x=unshaded_sample["timestamp"], y=unshaded_sample["temp_c"], name=T["trace_open_pond"], line=dict(color="#ef4444", dash="dot")),
            row=1,
            col=1,
        )
        fig_shade.add_trace(
            go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["temp_c"], name=f"{T['trace_shaded_pond']} {shade_paren}", line=dict(color="#38bdf8", width=2.4)),
            row=1,
            col=1,
        )
        fig_shade.add_trace(
            go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["pv_power_kw"], name=T["trace_pv_kw"], fill="tozeroy", line=dict(color="#2563eb")),
            row=2,
            col=1,
        )
        st.plotly_chart(style_fig(fig_shade, 450), use_container_width=True, config=PLOTLY_CONFIG)

with tab3:
    if is_csv_mode:
        st.info(T["csv_tabs_notice"])
    else:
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
            go.Scatter(x=tp["timestamp"], y=tp["predicted_risk_prob"], name=T["trace_hypoxia_prob"], fill="tozeroy", line=dict(color="#ef4444")),
            row=2,
            col=1,
        )
        st.plotly_chart(style_fig(fig_ml, 440), use_container_width=True, config=PLOTLY_CONFIG)

        st.subheader(T["feat_imp_title"])
        top_imp = ew_hypoxia["feature_importances"].head(8).iloc[::-1]
        fig_imp = go.Figure(go.Bar(x=top_imp["importance"], y=top_imp["feature"], orientation="h", marker_color="#14b8a6"))
        st.plotly_chart(style_fig(fig_imp, 300, show_legend=False), use_container_width=True, config=PLOTLY_CONFIG)

with tab4:
    if is_csv_mode and feat_csv is None:
        st.markdown(
            f'<div class="av-decision-card"><div class="av-decision-reason">{bidi_html(T["csv_info"])}</div></div>',
            unsafe_allow_html=True,
        )
        if st.button(
            T["load_sample_btn"],
            key="tab4_load_sample_csv",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["use_sample_csv"] = True
            st.rerun()
    else:
        n_df = feat_csv if (is_csv_mode and feat_csv is not None) else feat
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
            go.Scatter(x=n_df["timestamp"], y=n_df["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#ef4444", width=2.2)),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig_n.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="#ef4444", row=1, col=1)
        fig_n.add_trace(
            go.Scatter(x=n_df["timestamp"], y=n_df["nitrate_mg_l"], name="NO₃ (mg/L)", line=dict(color="#14b8a6", width=2.2)),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig_n.add_trace(
            go.Scatter(x=n_df["timestamp"], y=n_df["no3_to_tan_ratio"], name="NO₃ / TAN", line=dict(color="#38bdf8", width=2.2)),
            row=2,
            col=1,
        )
        st.plotly_chart(style_fig(fig_n, 450), use_container_width=True, config=PLOTLY_CONFIG)

with tab5:
    st.subheader(T["settings_title"])

    # Section A: Custom Pond Dimensions & Saved Ponds
    st.markdown(f'<div class="av-section-title">{bidi_html(T["pond_form_title"])}</div>', unsafe_allow_html=True)
    _pond_fb = st.session_state.get("pond_save_feedback")
    if _pond_fb:
        if _pond_fb[0] == "ok":
            st.success(_pond_fb[1])
        else:
            st.warning(_pond_fb[1])
    _cur_prof_for_pond = st.session_state.get("operator_profile", {})
    if not (is_authenticated and has_saved_operator_profile(_cur_prof_for_pond)):
        st.info(T["pond_user_req_info"])
    p_col1, p_col2 = st.columns(2, gap="medium")
    with p_col1:
        f_pond_name = st.text_input(
            T["pond_name_lbl"],
            value="" if active_pond_spec.get("is_default") else str(active_pond_spec.get("name", "")),
            placeholder=T["pond_name_ph"],
            key=f"form_pond_name_{lang}",
        )
        f_area = st.number_input(
            T["pond_area_lbl"],
            min_value=20.0,
            max_value=20000.0,
            value=float(active_pond_spec.get("surface_area_m2", 400.0)),
            step=10.0,
            key=f"form_pond_area_{lang}",
        )
        f_depth = st.number_input(
            T["pond_depth_lbl"],
            min_value=0.3,
            max_value=6.0,
            value=float(active_pond_spec.get("avg_depth_m", 1.25)),
            step=0.05,
            key=f"form_pond_depth_{lang}",
        )
        f_direct_vol = st.checkbox(
            T["pond_direct_vol_chk"],
            value=bool(active_pond_spec.get("direct_volume_override", False)),
            key=f"form_pond_direct_vol_{lang}",
        )
        derived_vol = round(float(f_area) * float(f_depth), 1)
        if f_direct_vol:
            f_volume = st.number_input(
                T["pond_vol_lbl"],
                min_value=10.0,
                max_value=50000.0,
                value=float(active_pond_spec.get("volume_m3", derived_vol)),
                step=10.0,
                key=f"form_pond_vol_{lang}",
            )
        else:
            f_volume = derived_vol
            st.caption(f"{T['pond_vol_derived']}: {ltr(f'{f_volume:.1f} m³')}")

    with p_col2:
        f_recirc = st.number_input(
            T["pond_recirc_lbl"],
            min_value=5.0,
            max_value=500.0,
            value=float(active_pond_spec.get("nominal_recirculation_m3_hr", 45.0)),
            step=2.5,
            key=f"form_pond_recirc_{lang}",
        )
        f_shading = st.slider(
            T["shading"],
            0,
            90,
            int(active_pond_spec.get("shading_pct", 75)),
            step=5,
            key=f"form_pond_shade_{lang}",
        )
        f_mullet = st.number_input(
            T["mullet"],
            min_value=0,
            max_value=50000,
            value=int(active_pond_spec.get("mullet_biomass_kg", 2500)),
            step=50,
            key=f"form_pond_mullet_{lang}",
        )
        f_prawn = st.number_input(
            T["prawn"],
            min_value=0,
            max_value=15000,
            value=int(active_pond_spec.get("prawn_biomass_kg", 350)),
            step=25,
            key=f"form_pond_prawn_{lang}",
        )
        f_salinity = st.number_input(
            T["salinity"],
            min_value=0.0,
            max_value=40.0,
            value=float(active_pond_spec.get("salinity_ppt", 2.5)),
            step=0.5,
            key=f"form_pond_sal_{lang}",
        )

    b_save_col, b_rst_col = st.columns([1.4, 1.2], gap="small")
    with b_save_col:
        if st.button(T["pond_save_btn"], key="btn_save_custom_pond", type="primary", use_container_width=True):
            candidate_spec = {
                "surface_area_m2": float(f_area),
                "avg_depth_m": float(f_depth),
                "volume_m3": float(f_volume),
                "direct_volume_override": bool(f_direct_vol),
                "shading_pct": int(f_shading),
                "nominal_recirculation_m3_hr": float(f_recirc),
                "mullet_biomass_kg": int(f_mullet),
                "prawn_biomass_kg": int(f_prawn),
                "salinity_ppt": float(f_salinity),
            }
            clean_name = f_pond_name.strip()
            if not validate_custom_pond_name(clean_name, candidate_spec):
                st.error(T["pond_err_name"])
            elif not can_save_custom_pond(
                candidate_spec,
                is_authenticated,
                st.session_state.get("operator_profile", {}),
            ):
                st.session_state["pending_custom_pond"] = {
                    "name": clean_name,
                    "spec": candidate_spec,
                }
                st.session_state["pond_save_feedback"] = (
                    "warn",
                    T["pond_err_user_req"].format(name=clean_name),
                )
                st.rerun()
            else:
                if not clean_name and not pond_differs_from_default(candidate_spec):
                    st.session_state["active_pond_id"] = DEFAULT_POND_ID
                    st.session_state["pending_custom_pond"] = None
                    st.session_state["pond_save_feedback"] = None
                    _apply_pond_sliders(DEFAULT_POND_SPEC)
                    _mark_localstorage_dirty()
                    st.rerun()
                else:
                    _commit_custom_pond(clean_name, candidate_spec)
                    st.session_state["pending_custom_pond"] = None
                    st.session_state["pond_save_feedback"] = ("ok", T["pond_saved_msg"].format(name=clean_name))
                    st.rerun()
    with b_rst_col:
        if st.button(T["pond_reset_btn"], key="btn_reset_default_pond", use_container_width=True):
            st.session_state["active_pond_id"] = DEFAULT_POND_ID
            _apply_pond_sliders(DEFAULT_POND_SPEC)
            _mark_localstorage_dirty()
            st.rerun()

    st.divider()

    # Section B: Operator Profile, Access Code (PIN / 3x3 Pattern) & Autonomy Levels 1-3
    st.markdown(f'<div class="av-section-title">{bidi_html(T["op_section_title"])}</div>', unsafe_allow_html=True)

    with st.container(key="av_op_mode_toggle"):
        om_col1, om_col2 = st.columns(2, gap="small")
        with om_col1:
            if st.button(
                T["op_mode_edit"],
                key="btn_op_mode_edit",
                type="primary" if st.session_state["op_ui_mode"] == "edit" else "secondary",
                use_container_width=True,
            ):
                st.session_state["op_ui_mode"] = "edit"
                st.session_state["auth_feedback"] = None
                st.rerun()
        with om_col2:
            if st.button(
                T["op_mode_login"],
                key="btn_op_mode_login",
                type="primary" if st.session_state["op_ui_mode"] == "login" else "secondary",
                use_container_width=True,
            ):
                st.session_state["op_ui_mode"] = "login"
                st.session_state["auth_feedback"] = None
                st.rerun()

    prof = st.session_state["operator_profile"]
    auth_mode_set = str(prof.get("auth_mode", ""))
    has_code = bool(prof.get("auth_hash")) and auth_mode_set in ("pin", "pattern")
    code_status_txt = (
        T["op_code_pin"]
        if auth_mode_set == "pin"
        else (T["op_code_pattern"] if auth_mode_set == "pattern" else T["op_code_none"])
    )
    perm_status_txt = T["op_perm_auth"] if is_authenticated else T["op_perm_ro"]
    perm_pill_cls = "av-pill-auth" if is_authenticated else "av-pill-ro"

    avatar_inner = (
        f'<img src="{html_lib.escape(prof["photo_b64"])}" alt="avatar" />'
        if prof.get("photo_b64")
        else VECTOR_ICON_SVGS.get(prof.get("icon_id", "water"), VECTOR_ICON_SVGS["water"])
    )
    op_shown_name = str(prof.get("name", "")).strip() or T["op_default_name"]

    st.markdown(
        _clean_html(
            f"""
            <div class="av-op-card">
              <div class="av-op-id">
                <div class="av-op-avatar">{avatar_inner}</div>
                <div>
                  <div style="font-weight:700;font-size:0.95rem;">{bidi_html(op_shown_name)}</div>
                  <div style="font-size:0.78rem;opacity:0.82;">{bidi_html(code_status_txt)}</div>
                </div>
              </div>
              <div class="av-active-pond-pills">
                <span class="av-pill-tag {perm_pill_cls}">{bidi_html(perm_status_txt)}</span>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if is_authenticated:
        if st.button(T["op_lock_btn"], key="btn_lock_operator_session"):
            st.session_state["is_authenticated"] = False
            st.session_state["auth_feedback"] = None
            st.rerun()

    if st.session_state.get("auth_feedback"):
        fb_kind, fb_msg = st.session_state["auth_feedback"]
        if fb_kind == "ok":
            st.success(fb_msg)
        else:
            st.error(fb_msg)

    op_left, op_right = st.columns([1.25, 1.0], gap="medium")

    with op_left:
        if st.session_state["op_ui_mode"] == "edit":
            new_op_name = st.text_input(
                T["op_name_lbl"],
                value=str(prof.get("name", "")),
                placeholder=T["op_name_ph"],
                key=f"op_name_input_{lang}",
            )
            if new_op_name != prof.get("name", ""):
                prof["name"] = new_op_name
                st.session_state["operator_profile"] = prof
                _mark_localstorage_dirty()

            up_col, rm_col = st.columns([1.35, 1.0], vertical_alignment="bottom")
            with up_col:
                up_avatar = st.file_uploader(
                    T["op_upload_photo"], type=["png", "jpg", "jpeg", "webp"], key="op_avatar_uploader"
                )
                if up_avatar is not None:
                    sig_av = (up_avatar.name, getattr(up_avatar, "size", 0))
                    if sig_av != st.session_state.get("last_avatar_sig"):
                        st.session_state["last_avatar_sig"] = sig_av
                        try:
                            img = Image.open(up_avatar).convert("RGBA")
                            img.thumbnail((140, 140))
                            buf = io.BytesIO()
                            img.save(buf, format="PNG")
                            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                            prof["photo_b64"] = f"data:image/png;base64,{b64}"
                            st.session_state["operator_profile"] = prof
                            _mark_localstorage_dirty()
                            st.rerun()
                        except Exception:
                            pass
            with rm_col:
                if st.button(T["op_remove_photo"], key="btn_remove_op_photo", use_container_width=True):
                    prof["photo_b64"] = ""
                    st.session_state["operator_profile"] = prof
                    _mark_localstorage_dirty()
                    st.rerun()

            st.caption(T["op_icons_hdr"])
            with st.container(key="av_op_icon_grid"):
                for row_start in (0, 4):
                    icon_cols = st.columns(4, gap="small")
                    for offset in range(4):
                        icon_id = VECTOR_ICON_IDS[row_start + offset]
                        is_sel = prof.get("icon_id", "water") == icon_id and not prof.get("photo_b64")
                        tile_cls = "av-icon-tile av-icon-selected" if is_sel else "av-icon-tile"
                        with icon_cols[offset]:
                            st.markdown(
                                _clean_html(
                                    f"""
                                    <div class="{tile_cls}">
                                      {VECTOR_ICON_SVGS[icon_id]}
                                      <span class="av-icon-lbl">{bidi_html(T["op_icon_names"][icon_id])}</span>
                                    </div>
                                    """
                                ),
                                unsafe_allow_html=True,
                            )
                            if st.button(
                                T["icon_btn_selected"] if is_sel else T["icon_btn_select"],
                                key=f"btn_pick_icon_{icon_id}",
                                type="primary" if is_sel else "secondary",
                                use_container_width=True,
                            ):
                                prof["icon_id"] = icon_id
                                prof["photo_b64"] = ""
                                st.session_state["operator_profile"] = prof
                                _mark_localstorage_dirty()
                                st.rerun()
        else:
            if not has_code:
                st.warning(T["auth_no_code"])
            else:
                st.info(f"{code_status_txt} · {perm_status_txt}")

    with op_right:
        pad_purpose = "set" if st.session_state["op_ui_mode"] == "edit" else "verify"
        if pad_purpose == "verify" and not has_code:
            pass
        else:
            pad_res = _auth_pad_comp(
                rtl=is_he,
                initialMode=auth_mode_set if auth_mode_set in ("pin", "pattern") else "pin",
                purpose=pad_purpose,
                lblPinTab=T["pad_pin_tab"],
                lblPatternTab=T["pad_pattern_tab"],
                lblClear=T["pad_clear"],
                lblDel=T["pad_del"],
                lblBack=T["pad_back"],
                lblPromptPin=T["pad_prompt_set_pin"] if pad_purpose == "set" else T["pad_prompt_ver_pin"],
                lblPromptPattern=T["pad_prompt_set_pat"] if pad_purpose == "set" else T["pad_prompt_ver_pat"],
                lblMinPointsErr=T["pad_min_pts"],
                lblSubmitted=T["pad_captured"],
                key=f"av_auth_pad_{pad_purpose}",
            )
            if _process_auth_pad_event(pad_res, pad_purpose, prof, T, is_he, source="tab5"):
                st.rerun()

    st.divider()

    # Section C: Autonomy Levels 1-3 & Safety Envelope
    st.markdown(f'<div class="av-section-title">{bidi_html(T["autonomy_hdr"])}</div>', unsafe_allow_html=True)
    new_lvl = st.radio(
        T["autonomy_hdr"],
        options=[1, 2, 3],
        index=[1, 2, 3].index(autonomy_level),
        format_func=lambda k: T["autonomy_levels"][k],
        key=f"w_autonomy_lvl_{lang}",
        label_visibility="collapsed",
    )
    if new_lvl != autonomy_level:
        st.session_state["autonomy_level"] = int(new_lvl)
        _mark_localstorage_dirty()
        st.rerun()

    st.caption(T["bounds_hdr"])
    b1, b2, b3, b4 = st.columns(4)
    fmin = b1.number_input(T["bound_feed_min"], 0, 100, int(safety_bounds_dict.get("feed_min_pct", 0)), step=5, key=f"sb_fmin_{lang}")
    fmax = b2.number_input(T["bound_feed_max"], 0, 100, int(safety_bounds_dict.get("feed_max_pct", 100)), step=5, key=f"sb_fmax_{lang}")
    rmin = b3.number_input(T["bound_recirc_min"], 50, 140, int(safety_bounds_dict.get("recirc_min_pct", 80)), step=5, key=f"sb_rmin_{lang}")
    rmax = b4.number_input(T["bound_recirc_max"], 80, 180, int(safety_bounds_dict.get("recirc_max_pct", 140)), step=5, key=f"sb_rmax_{lang}")
    new_bounds = {
        "feed_min_pct": int(min(fmin, fmax)),
        "feed_max_pct": int(max(fmin, fmax)),
        "recirc_min_pct": int(min(rmin, rmax)),
        "recirc_max_pct": int(max(rmin, rmax)),
    }
    if new_bounds != safety_bounds_dict:
        st.session_state["safety_bounds"] = new_bounds
        _mark_localstorage_dirty()

    st.info(T["plc_rule_note"])
