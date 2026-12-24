"""Biological rule engine: multi-tier alerts, feeding optimizer, and recirculation controller."""

from __future__ import annotations

from typing import Any

import pandas as pd

from aquavoltaics.config import PondConfig, WaterQualityThresholds


def evaluate_pond_status(
    row: pd.Series | dict[str, Any],
    thresholds: WaterQualityThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate current pond health and return severity level plus actionable alerts."""
    th = thresholds or WaterQualityThresholds()
    alerts: list[str] = []
    severity = "OK"

    def escalate(level: str, msg: str) -> None:
        nonlocal severity
        order = {"OK": 0, "INFO": 1, "WARNING": 2, "CRITICAL": 3}
        if order[level] > order[severity]:
            severity = level
        alerts.append(f"[{level}] {msg}")

    do_val = float(row["do_mg_l"])
    tan_val = float(row["tan_mg_l"])
    nh3_val = float(row.get("nh3_mg_l", 0.0))
    temp_val = float(row["temp_c"])
    ph_val = float(row["ph"])
    no3_val = float(row.get("nitrate_mg_l", 0.0))

    if bool(row.get("sensor_quality_flag", False)):
        escalate("WARNING", "Sensor anomaly/flatline detected — using forward-filled estimate.")

    # Dissolved Oxygen checks
    if do_val <= th.do_critical_mg_l:
        escalate("CRITICAL", f"Hypoxia risk: DO={do_val:.2f} mg/L (<= {th.do_critical_mg_l} mg/L).")
    elif do_val <= th.do_warning_mg_l:
        escalate("WARNING", f"Low DO: {do_val:.2f} mg/L (<= {th.do_warning_mg_l} mg/L).")

    # TAN KPI check (<1.5 mg/L)
    if tan_val >= th.tan_critical_mg_l:
        escalate("CRITICAL", f"TAN KPI breach: {tan_val:.2f} mg/L (>= {th.tan_critical_mg_l} mg/L).")
    elif tan_val >= th.tan_warning_mg_l:
        escalate("WARNING", f"Elevated TAN: {tan_val:.2f} mg/L (>= {th.tan_warning_mg_l} mg/L).")

    # Toxic NH3 check
    if nh3_val >= th.nh3_critical_mg_l:
        escalate("CRITICAL", f"Toxic NH3 level: {nh3_val:.3f} mg/L (>= {th.nh3_critical_mg_l} mg/L).")
    elif nh3_val >= th.nh3_warning_mg_l:
        escalate("WARNING", f"Rising unionized NH3: {nh3_val:.3f} mg/L.")

    # Temperature & pH checks
    if temp_val >= th.temp_critical_high_c:
        escalate("CRITICAL", f"Thermal stress: Temp={temp_val:.1f} C.")
    elif temp_val > th.temp_max_optimal_c or temp_val < th.temp_min_optimal_c:
        escalate("INFO", f"Temperature outside optimal band ({th.temp_min_optimal_c}-{th.temp_max_optimal_c} C): {temp_val:.1f} C.")

    if ph_val < th.ph_min or ph_val > th.ph_max:
        escalate("WARNING", f"pH outside target band ({th.ph_min}-{th.ph_max}): {ph_val:.2f}.")

    if no3_val >= th.nitrate_critical_mg_l:
        escalate("WARNING", f"High Nitrate ({no3_val:.1f} mg/L) — inspect denitrification/aquaponics loop.")

    if not alerts:
        alerts.append("[OK] All Multi-Loop parameters within optimal operating bands.")

    return {"severity": severity, "alerts": alerts}


def recommend_feeding_and_recirculation(
    row: pd.Series | dict[str, Any],
    config: PondConfig | None = None,
    thresholds: WaterQualityThresholds | None = None,
    hypoxia_prob_6h: float | None = None,
) -> dict[str, Any]:
    """Compute recommended daily feeding ration and Multi-Loop recirculation rate."""
    cfg = config or PondConfig()
    th = thresholds or WaterQualityThresholds()

    temp_val = float(row["temp_c"])
    do_val = float(row["do_mg_l"])
    tan_val = float(row["tan_mg_l"])
    nh3_val = float(row.get("nh3_mg_l", 0.0))
    no3_val = float(row.get("nitrate_mg_l", 20.0))
    activity = float(row.get("feeding_activity_idx", 0.75))

    # 1. Baseline daily feed (% of total biomass) adjusted by temperature
    if 25.0 <= temp_val <= 29.5:
        base_pct = 0.022
    elif 22.0 <= temp_val < 25.0 or 29.5 < temp_val <= 31.5:
        base_pct = 0.017
    else:
        base_pct = 0.010

    baseline_daily_kg = cfg.total_biomass_kg * base_pct

    # 2. Safety & ML early-warning throttle
    feed_factor = 1.0
    feed_reason = "Optimal water quality — standard ration."

    if do_val <= th.do_critical_mg_l or tan_val >= th.tan_critical_mg_l or nh3_val >= th.nh3_critical_mg_l:
        feed_factor = 0.0
        feed_reason = "STOP FEEDING: Critical DO, TAN (>=1.5 mg/L), or toxic NH3 threshold reached."
    elif (hypoxia_prob_6h is not None and hypoxia_prob_6h >= 0.65) or do_val <= th.do_warning_mg_l or tan_val >= th.tan_warning_mg_l or nh3_val >= th.nh3_warning_mg_l:
        feed_factor = 0.5
        feed_reason = "REDUCE FEEDING (-50%): Water quality warning or elevated 6h hypoxia risk."
    elif activity < 0.45:
        feed_factor = 0.75
        feed_reason = "REDUCE FEEDING (-25%): Low acoustic/visual feeding activity index."

    recommended_daily_feed_kg = round(baseline_daily_kg * feed_factor, 2)

    # 3. Multi-Loop water recirculation controller
    recirc_factor = 1.0
    recirc_reason = "Nominal Multi-Loop recirculation flow."

    if tan_val >= th.tan_critical_mg_l or nh3_val >= th.nh3_critical_mg_l:
        recirc_factor = 1.40
        recirc_reason = "BOOST RECIRCULATION (+40%): Maximize aerobic biofilter & aquaponic stripping."
    elif tan_val >= th.tan_warning_mg_l or no3_val >= th.nitrate_warning_mg_l:
        recirc_factor = 1.20
        recirc_reason = "INCREASE RECIRCULATION (+20%): Elevated nitrogen load in Multi-Loop system."
    elif do_val <= th.do_warning_mg_l:
        recirc_factor = 1.15
        recirc_reason = "INCREASE RECIRCULATION (+15%): Support oxygenation & water mixing."

    recommended_recirc_m3_hr = round(cfg.nominal_recirculation_m3_hr * recirc_factor, 1)

    return {
        "baseline_daily_feed_kg": round(baseline_daily_kg, 2),
        "recommended_daily_feed_kg": recommended_daily_feed_kg,
        "feed_multiplier_pct": int(round(feed_factor * 100)),
        "feed_reason": feed_reason,
        "recommended_recirc_m3_hr": recommended_recirc_m3_hr,
        "recirc_multiplier_pct": int(round(recirc_factor * 100)),
        "recirc_reason": recirc_reason,
    }
