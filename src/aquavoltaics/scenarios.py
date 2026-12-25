"""Scenario simulation, 24h SCADA sensor aggregation, and formal alarm-log helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aquavoltaics.climate_solar import estimate_solar_pv_power_kw
from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.water_chemistry import (
    dissolved_oxygen_saturation,
    do_percent_saturation,
    unionized_ammonia_mg_l,
)

LRI = "\u2066"
PDI = "\u2069"

SCENARIO_KEYS = ("baseline", "heatwave_44c", "night_hypoxia_0300", "biofilter_fault")

SCADA_METRIC_COLS = (
    "do_mg_l",
    "temp_c",
    "tan_mg_l",
    "nh3_mg_l",
    "nitrate_mg_l",
    "ph",
    "pv_power_kw",
)


def _ltr(value: str) -> str:
    return f"{LRI}{value}{PDI}"


def apply_test_scenario(
    base_row: pd.Series | dict[str, Any],
    unshaded_feat: pd.DataFrame,
    config: PondConfig,
    scenario_key: str,
) -> tuple[dict[str, Any], float, float]:
    """Compute physically consistent state overrides using water_chemistry and solar PV equations."""
    state: dict[str, Any] = dict(base_row)
    shade = float(np.clip(config.shading_pct / 100.0, 0.0, 1.0))
    pond_area_m2 = config.effective_area_m2

    ts = state.get("timestamp")
    match = (
        unshaded_feat.loc[unshaded_feat["timestamp"] == ts]
        if ts is not None and not unshaded_feat.empty
        else pd.DataFrame()
    )
    if not match.empty:
        open_temp_c = float(match["temp_c"].iloc[0])
    else:
        open_temp_c = float(state["temp_c"]) + 4.8 * shade

    if scenario_key == "heatwave_44c":
        open_temp_c = 39.2
        temp_c = round(open_temp_c - 8.1 * shade, 2)
        do_sat = float(dissolved_oxygen_saturation(temp_c, config.salinity_ppt))
        do_mg_l = round(
            min(do_sat * 0.88, max(3.6, 4.75 + 0.40 * shade - 0.14 * (temp_c - 32.0))),
            2,
        )
        do_pct_sat = float(do_percent_saturation(do_mg_l, temp_c, config.salinity_ppt))
        ph = round(7.72 + 0.45 * (1.0 - shade), 2)
        tan_mg_l = 1.08
        nh3_mg_l = float(unionized_ammonia_mg_l(tan_mg_l, temp_c, ph, config.salinity_ppt))
        nitrate_mg_l = 28.5
        pv_kw = float(
            estimate_solar_pv_power_kw(
                960.0, 44.0, pond_area_m2=pond_area_m2, shading_pct=config.shading_pct
            )
        )
        risk_prob = float(np.clip(0.78 - 0.18 * (shade - 0.75), 0.55, 0.94))
        ts_val = pd.Timestamp(ts).replace(hour=14, minute=0) if ts is not None else ts
        state.update(
            {
                "timestamp": ts_val,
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
        do_sat = float(dissolved_oxygen_saturation(temp_c, config.salinity_ppt))
        do_mg_l = 3.35
        do_pct_sat = float(do_percent_saturation(do_mg_l, temp_c, config.salinity_ppt))
        ph = 7.32
        tan_mg_l = 0.84
        nh3_mg_l = float(unionized_ammonia_mg_l(tan_mg_l, temp_c, ph, config.salinity_ppt))
        nitrate_mg_l = 21.0
        risk_prob = 0.92
        ts_val = pd.Timestamp(ts).replace(hour=3, minute=0) if ts is not None else ts
        state.update(
            {
                "timestamp": ts_val,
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
        do_sat = float(dissolved_oxygen_saturation(temp_c, config.salinity_ppt))
        do_mg_l = 5.95
        do_pct_sat = float(do_percent_saturation(do_mg_l, temp_c, config.salinity_ppt))
        ph = 7.70
        tan_mg_l = 1.92
        nh3_mg_l = float(unionized_ammonia_mg_l(tan_mg_l, temp_c, ph, config.salinity_ppt))
        nitrate_mg_l = 11.5
        pv_kw = float(
            estimate_solar_pv_power_kw(
                820.0, 32.0, pond_area_m2=pond_area_m2, shading_pct=config.shading_pct
            )
        )
        risk_prob = 0.68
        ts_val = pd.Timestamp(ts).replace(hour=11, minute=0) if ts is not None else ts
        state.update(
            {
                "timestamp": ts_val,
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

    return state, float(state.get("predicted_risk_prob", 0.0)), open_temp_c


def build_scenario_window(
    window_df: pd.DataFrame,
    scenario_state: dict[str, Any],
    scenario_key: str,
) -> pd.DataFrame:
    """Blend trailing hours smoothly toward the active test scenario for coherent charts & 24h stats."""
    if scenario_key == "baseline" or window_df.empty:
        return window_df
    out = window_df.copy().reset_index(drop=True)
    tail_len = min(8, len(out))
    weights = np.linspace(1.0 / tail_len, 1.0, tail_len)
    start = len(out) - tail_len
    for col in ("do_mg_l", "temp_c", "tan_mg_l", "nh3_mg_l", "nitrate_mg_l", "ph", "pv_power_kw"):
        if col in out.columns and col in scenario_state:
            base_vals = out.loc[start:, col].to_numpy(dtype=float)
            target_val = float(scenario_state[col])
            out.loc[start:, col] = np.round((1.0 - weights) * base_vals + weights * target_val, 3)
    return out


def classify_sensor_cell_level(
    col: str,
    val: float,
    thresholds: WaterQualityThresholds,
) -> str:
    """Return 'ok', 'warning', or 'critical' for subtle SCADA table cell highlighting."""
    if col == "do_mg_l":
        if val <= thresholds.do_critical_mg_l:
            return "critical"
        if val <= thresholds.do_warning_mg_l:
            return "warning"
        return "ok"
    if col == "temp_c":
        if val >= thresholds.temp_critical_high_c:
            return "critical"
        if val > thresholds.temp_max_optimal_c or val < thresholds.temp_min_optimal_c:
            return "warning"
        return "ok"
    if col == "tan_mg_l":
        if val >= thresholds.tan_critical_mg_l:
            return "critical"
        if val >= thresholds.tan_warning_mg_l:
            return "warning"
        return "ok"
    if col == "nh3_mg_l":
        if val >= thresholds.nh3_critical_mg_l:
            return "critical"
        if val >= thresholds.nh3_warning_mg_l:
            return "warning"
        return "ok"
    if col == "nitrate_mg_l":
        if val >= thresholds.nitrate_critical_mg_l:
            return "critical"
        if val >= thresholds.nitrate_warning_mg_l:
            return "warning"
        return "ok"
    if col == "ph":
        if val < thresholds.ph_min or val > thresholds.ph_max:
            return "warning"
        return "ok"
    return "ok"


def compute_24h_sensor_summary(
    window_24h: pd.DataFrame,
    current_state: dict[str, Any] | pd.Series,
    thresholds: WaterQualityThresholds | None = None,
) -> list[dict[str, Any]]:
    """Compute Current, Min, Avg, Max rows across the trailing 24h window with breach flags."""
    th = thresholds or WaterQualityThresholds()
    work = window_24h.copy()
    if "pv_power_kw" not in work.columns:
        work["pv_power_kw"] = 0.0

    current_vals = {
        col: float(current_state.get(col, work[col].iloc[-1] if len(work) else 0.0))
        for col in SCADA_METRIC_COLS
    }

    agg_rows: list[tuple[str, dict[str, float]]] = [
        ("current", current_vals),
        (
            "min",
            {col: float(min(work[col].min(), current_vals[col])) for col in SCADA_METRIC_COLS},
        ),
        (
            "avg",
            {col: float(work[col].mean()) for col in SCADA_METRIC_COLS},
        ),
        (
            "max",
            {col: float(max(work[col].max(), current_vals[col])) for col in SCADA_METRIC_COLS},
        ),
    ]

    result: list[dict[str, Any]] = []
    for row_key, values in agg_rows:
        cells: dict[str, dict[str, Any]] = {}
        for col in SCADA_METRIC_COLS:
            val = values[col]
            cells[col] = {
                "value": val,
                "level": classify_sensor_cell_level(col, val, th),
            }
        result.append({"row_key": row_key, "cells": cells})
    return result


def build_alarm_log_entries(
    row: dict[str, Any] | pd.Series,
    status: dict[str, Any],
    decision: dict[str, Any],
    thresholds: WaterQualityThresholds | None = None,
    risk_prob: float | None = None,
    lang: str = "en",
) -> list[dict[str, str]]:
    """Build structured formal SCADA alarm & operating instruction entries."""
    th = thresholds or WaterQualityThresholds()
    is_he = lang == "he"

    ts_raw = row.get("timestamp")
    ts_str = pd.Timestamp(ts_raw).strftime("%Y-%m-%d %H:%M") if ts_raw is not None else "--:--"

    feed_kg = float(decision["recommended_daily_feed_kg"])
    feed_pct = int(decision["feed_multiplier_pct"])
    recirc_flow = float(decision["recommended_recirc_m3_hr"])
    recirc_pct = int(decision["recirc_multiplier_pct"])

    if is_he:
        feed_cmd = (
            f"האכלה: עצירה ({_ltr('0%')})"
            if feed_pct == 0
            else f"האכלה: {_ltr(f'{feed_kg:.1f} kg/d ({feed_pct}%)')}"
        )
        recirc_cmd = f"סחרור: {_ltr(f'{recirc_flow:.1f} m³/hr ({recirc_pct}%)')}"
        combined_action = f"{feed_cmd} | {recirc_cmd}"
    else:
        feed_cmd = "Feed: STOP (0%)" if feed_pct == 0 else f"Feed: {feed_kg:.1f} kg/d ({feed_pct}%)"
        recirc_cmd = f"Recirculation: {recirc_flow:.1f} m³/hr ({recirc_pct}%)"
        combined_action = f"{feed_cmd} | {recirc_cmd}"

    do_val = float(row["do_mg_l"])
    temp_val = float(row["temp_c"])
    tan_val = float(row["tan_mg_l"])
    nh3_val = float(row.get("nh3_mg_l", 0.0))
    ph_val = float(row["ph"])
    no3_val = float(row.get("nitrate_mg_l", 0.0))

    entries: list[dict[str, str]] = []

    if bool(row.get("sensor_quality_flag", False)):
        entries.append(
            {
                "severity": "WARNING",
                "timestamp": ts_str,
                "finding": (
                    "זוהתה קפיצת רגש או קריאה תקועה — הוחל תיקון סיבתי מהשעה הקודמת."
                    if is_he
                    else "Sensor spike/flatline detected — causal hold applied."
                ),
                "action": combined_action,
            }
        )

    if do_val <= th.do_critical_mg_l:
        entries.append(
            {
                "severity": "CRITICAL",
                "timestamp": ts_str,
                "finding": (
                    f"ירידת חמצן קריטית: {_ltr(f'{do_val:.2f} mg/L')} (סף {_ltr(f'{th.do_critical_mg_l:g} mg/L')})"
                    if is_he
                    else f"Critical DO drop: {do_val:.2f} mg/L (threshold <= {th.do_critical_mg_l:g} mg/L)"
                ),
                "action": (
                    f"{combined_action} | הפעלת אוורור גיבוי מיידית"
                    if is_he
                    else f"{combined_action} | Activate backup aeration immediately"
                ),
            }
        )
    elif do_val <= th.do_warning_mg_l:
        entries.append(
            {
                "severity": "WARNING",
                "timestamp": ts_str,
                "finding": (
                    f"חמצן מומס נמוך: {_ltr(f'{do_val:.2f} mg/L')} (סף {_ltr(f'{th.do_warning_mg_l:g} mg/L')})"
                    if is_he
                    else f"Low DO warning: {do_val:.2f} mg/L (threshold <= {th.do_warning_mg_l:g} mg/L)"
                ),
                "action": (
                    f"{combined_action} | תגבור אוורור בבריכה"
                    if is_he
                    else f"{combined_action} | Increase pond aeration"
                ),
            }
        )

    if tan_val >= th.tan_critical_mg_l:
        entries.append(
            {
                "severity": "CRITICAL",
                "timestamp": ts_str,
                "finding": (
                    f"עומס אמוניה כללית ({_ltr('TAN')}): {_ltr(f'{tan_val:.2f} mg/L')} (יעד < {_ltr(f'{th.tan_critical_mg_l:g} mg/L')})"
                    if is_he
                    else f"TAN KPI breach: {tan_val:.2f} mg/L (target < {th.tan_critical_mg_l:g} mg/L)"
                ),
                "action": (
                    f"{combined_action} | בדיקת ביו-פילטר והפניית עומס לאקוופוניקה"
                    if is_he
                    else f"{combined_action} | Inspect biofilter blowers & aquaponic stripping"
                ),
            }
        )
    elif tan_val >= th.tan_warning_mg_l:
        entries.append(
            {
                "severity": "WARNING",
                "timestamp": ts_str,
                "finding": (
                    f"עלייה באמוניה כללית ({_ltr('TAN')}): {_ltr(f'{tan_val:.2f} mg/L')}"
                    if is_he
                    else f"Elevated TAN: {tan_val:.2f} mg/L (>= {th.tan_warning_mg_l:g} mg/L)"
                ),
                "action": combined_action,
            }
        )

    if nh3_val >= th.nh3_critical_mg_l:
        entries.append(
            {
                "severity": "CRITICAL",
                "timestamp": ts_str,
                "finding": (
                    f"אמוניה רעילה גבוהה ({_ltr('NH₃')}): {_ltr(f'{nh3_val:.3f} mg/L')}"
                    if is_he
                    else f"Critical toxic NH3: {nh3_val:.3f} mg/L (>= {th.nh3_critical_mg_l:g} mg/L)"
                ),
                "action": combined_action,
            }
        )
    elif nh3_val >= th.nh3_warning_mg_l:
        entries.append(
            {
                "severity": "WARNING",
                "timestamp": ts_str,
                "finding": (
                    f"עלייה באמוניה רעילה ({_ltr('NH₃')}): {_ltr(f'{nh3_val:.3f} mg/L')}"
                    if is_he
                    else f"Elevated unionized NH3: {nh3_val:.3f} mg/L"
                ),
                "action": combined_action,
            }
        )

    if temp_val >= th.temp_critical_high_c:
        entries.append(
            {
                "severity": "CRITICAL",
                "timestamp": ts_str,
                "finding": (
                    f"עומס חום קיצוני במים: {_ltr(f'{temp_val:.1f}°C')}"
                    if is_he
                    else f"High water temperature stress: {temp_val:.1f}°C"
                ),
                "action": (
                    f"{combined_action} | וידוא קירוי סולארי וערבול עומק"
                    if is_he
                    else f"{combined_action} | Verify canopy shade & deep mixing"
                ),
            }
        )
    elif temp_val > th.temp_max_optimal_c or temp_val < th.temp_min_optimal_c:
        entries.append(
            {
                "severity": "INFO",
                "timestamp": ts_str,
                "finding": (
                    f"טמפרטורת מים מחוץ לטווח אופטימלי ({_ltr(f'{th.temp_min_optimal_c:.0f}–{th.temp_max_optimal_c:.0f}°C')}): {_ltr(f'{temp_val:.1f}°C')}"
                    if is_he
                    else f"Water temp outside optimal band ({th.temp_min_optimal_c:.0f}-{th.temp_max_optimal_c:.0f}°C): {temp_val:.1f}°C"
                ),
                "action": combined_action,
            }
        )

    if ph_val < th.ph_min or ph_val > th.ph_max:
        entries.append(
            {
                "severity": "WARNING",
                "timestamp": ts_str,
                "finding": (
                    f"חומציות ({_ltr('pH')}) מחוץ לתחום: {_ltr(f'{ph_val:.2f}')}"
                    if is_he
                    else f"pH outside target range: {ph_val:.2f}"
                ),
                "action": combined_action,
            }
        )

    if no3_val >= th.nitrate_critical_mg_l:
        entries.append(
            {
                "severity": "WARNING",
                "timestamp": ts_str,
                "finding": (
                    f"חנקות גבוהות ({_ltr('NO₃')}): {_ltr(f'{no3_val:.1f} mg/L')}"
                    if is_he
                    else f"High nitrate NO3: {no3_val:.1f} mg/L"
                ),
                "action": combined_action,
            }
        )

    if risk_prob is not None and risk_prob >= 0.65:
        entries.append(
            {
                "severity": "WARNING" if status["severity"] != "CRITICAL" else "CRITICAL",
                "timestamp": ts_str,
                "finding": (
                    f"הסתברות גבוהה לירידת חמצן בטווח {_ltr('6')} שעות: {_ltr(f'{risk_prob * 100:.0f}%')}"
                    if is_he
                    else f"Elevated 6h oxygen drop probability: {risk_prob * 100:.0f}%"
                ),
                "action": combined_action,
            }
        )

    if not entries:
        entries.append(
            {
                "severity": "OK",
                "timestamp": ts_str,
                "finding": (
                    f"כל הרגשים בטווח תפעול תקין (חמצן {_ltr(f'{do_val:.2f} mg/L')} · אמוניה {_ltr(f'{tan_val:.2f} mg/L')})"
                    if is_he
                    else f"All sensors within operating limits (DO {do_val:.2f} mg/L · TAN {tan_val:.2f} mg/L)"
                ),
                "action": combined_action,
            }
        )

    return entries


def compute_operational_summary(
    feat_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    cfg: PondConfig,
    decision: dict[str, Any],
    th: WaterQualityThresholds,
) -> dict[str, float]:
    """Compute daily solar PV output, feed reduction during stress, and 6h early-warning coverage."""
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
    current_saved_kg = max(
        0.0,
        float(decision["baseline_daily_feed_kg"]) - float(decision["recommended_daily_feed_kg"]),
    )

    return {
        "sim_days": round(sim_days),
        "daily_pv_kwh": daily_pv_kwh,
        "monthly_pv_kwh": monthly_pv_kwh,
        "horizon_feed_saved_kg": horizon_saved_kg,
        "current_feed_saved_kg": current_saved_kg,
        "protected_biomass_kg": float(cfg.total_biomass_kg),
    }
