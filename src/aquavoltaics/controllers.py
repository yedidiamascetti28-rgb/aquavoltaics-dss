"""Biological rule engine: multi-tier alerts, feeding optimizer, and recirculation controller (EN/HE)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from aquavoltaics.config import PondConfig, WaterQualityThresholds

LRI = "\u2066"
PDI = "\u2069"


def _ltr(value: str) -> str:
    """Isolate LTR numbers, units, ranges, and Latin terms inside RTL Hebrew strings."""
    return f"{LRI}{value}{PDI}"


def evaluate_pond_status(
    row: pd.Series | dict[str, Any],
    thresholds: WaterQualityThresholds | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Evaluate current pond health and return severity level plus actionable alerts."""
    th = thresholds or WaterQualityThresholds()
    is_he = lang == "he"
    alerts: list[str] = []
    severity = "OK"

    def escalate(level: str, msg_en: str, msg_he: str) -> None:
        nonlocal severity
        order = {"OK": 0, "INFO": 1, "WARNING": 2, "CRITICAL": 3}
        if order[level] > order[severity]:
            severity = level
        alerts.append(msg_he if is_he else f"[{level}] {msg_en}")

    do_val = float(row["do_mg_l"])
    tan_val = float(row["tan_mg_l"])
    nh3_val = float(row.get("nh3_mg_l", 0.0))
    temp_val = float(row["temp_c"])
    ph_val = float(row["ph"])
    no3_val = float(row.get("nitrate_mg_l", 0.0))

    if bool(row.get("sensor_quality_flag", False)):
        escalate(
            "WARNING",
            "Sensor anomaly/flatline detected — using forward-filled estimate.",
            "זוהתה חריגת חיישן או קיפאון קריאה — נעשה שימוש בהערכה סיבתית מהשעה הקודמת.",
        )

    if do_val <= th.do_critical_mg_l:
        escalate(
            "CRITICAL",
            f"Hypoxia risk: DO={do_val:.2f} mg/L (<= {th.do_critical_mg_l} mg/L).",
            f"סכנת היפוקסיה קריטית: חמצן מומס {_ltr(f'{do_val:.2f} mg/L')} (מתחת לסף {_ltr(f'{th.do_critical_mg_l:g} mg/L')}).",
        )
    elif do_val <= th.do_warning_mg_l:
        escalate(
            "WARNING",
            f"Low DO: {do_val:.2f} mg/L (<= {th.do_warning_mg_l} mg/L).",
            f"חמצן מומס נמוך: {_ltr(f'{do_val:.2f} mg/L')} (מתחת לסף {_ltr(f'{th.do_warning_mg_l:g} mg/L')}).",
        )

    if tan_val >= th.tan_critical_mg_l:
        escalate(
            "CRITICAL",
            f"TAN KPI breach: {tan_val:.2f} mg/L (>= {th.tan_critical_mg_l} mg/L).",
            f"חריגה מיעד האמוניה ({_ltr('TAN')}): {_ltr(f'{tan_val:.2f} mg/L')} (מעל סף {_ltr(f'{th.tan_critical_mg_l:g} mg/L')}).",
        )
    elif tan_val >= th.tan_warning_mg_l:
        escalate(
            "WARNING",
            f"Elevated TAN: {tan_val:.2f} mg/L (>= {th.tan_warning_mg_l} mg/L).",
            f"עלייה ברמת האמוניה הכללית ({_ltr('TAN')}): {_ltr(f'{tan_val:.2f} mg/L')}.",
        )

    if nh3_val >= th.nh3_critical_mg_l:
        escalate(
            "CRITICAL",
            f"Toxic NH3 level: {nh3_val:.3f} mg/L (>= {th.nh3_critical_mg_l} mg/L).",
            f"רמת אמוניה רעילה גבוהה ({_ltr('NH₃')}): {_ltr(f'{nh3_val:.3f} mg/L')} (מעל סף {_ltr(f'{th.nh3_critical_mg_l:g} mg/L')}).",
        )
    elif nh3_val >= th.nh3_warning_mg_l:
        escalate(
            "WARNING",
            f"Rising unionized NH3: {nh3_val:.3f} mg/L.",
            f"אמוניה רעילה בעלייה ({_ltr('NH₃')}): {_ltr(f'{nh3_val:.3f} mg/L')}.",
        )

    if temp_val >= th.temp_critical_high_c:
        escalate(
            "CRITICAL",
            f"Thermal stress: Temp={temp_val:.1f} C.",
            f"עקת חום חמורה: טמפרטורת מים {_ltr(f'{temp_val:.1f}°C')}.",
        )
    elif temp_val > th.temp_max_optimal_c or temp_val < th.temp_min_optimal_c:
        escalate(
            "INFO",
            f"Temperature outside optimal band ({th.temp_min_optimal_c}-{th.temp_max_optimal_c} C): {temp_val:.1f} C.",
            f"טמפרטורת המים מחוץ לטווח האופטימלי ({_ltr(f'{th.temp_min_optimal_c:.0f}–{th.temp_max_optimal_c:.0f}°C')}): כעת {_ltr(f'{temp_val:.1f}°C')}.",
        )

    if ph_val < th.ph_min or ph_val > th.ph_max:
        escalate(
            "WARNING",
            f"pH outside target band ({th.ph_min}-{th.ph_max}): {ph_val:.2f}.",
            f"רמת החומציות ({_ltr('pH')}) מחוץ לטווח היעד ({_ltr(f'{th.ph_min:g}–{th.ph_max:g}')}): כעת {_ltr(f'{ph_val:.2f}')}.",
        )

    if no3_val >= th.nitrate_critical_mg_l:
        escalate(
            "WARNING",
            f"High Nitrate ({no3_val:.1f} mg/L) — inspect denitrification/aquaponics loop.",
            f"ריכוז חנקות גבוה ({_ltr(f'{no3_val:.1f} mg/L')}) — מומלץ לבדוק את מעגל הדניטריפיקציה והאקוופוניקה.",
        )

    if not alerts:
        alerts.append(
            "כל מדדי איכות המים והסינון הביולוגי נמצאים בטווח האופטימלי."
            if is_he
            else "[OK] All Multi-Loop parameters within optimal operating bands."
        )

    return {"severity": severity, "alerts": alerts}


def recommend_feeding_and_recirculation(
    row: pd.Series | dict[str, Any],
    config: PondConfig | None = None,
    thresholds: WaterQualityThresholds | None = None,
    hypoxia_prob_6h: float | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Compute recommended daily feeding ration and Multi-Loop recirculation rate."""
    cfg = config or PondConfig()
    th = thresholds or WaterQualityThresholds()
    is_he = lang == "he"

    temp_val = float(row["temp_c"])
    do_val = float(row["do_mg_l"])
    tan_val = float(row["tan_mg_l"])
    nh3_val = float(row.get("nh3_mg_l", 0.0))
    no3_val = float(row.get("nitrate_mg_l", 20.0))
    activity = float(row.get("feeding_activity_idx", 0.75))

    if 25.0 <= temp_val <= 29.5:
        base_pct = 0.022
    elif 22.0 <= temp_val < 25.0 or 29.5 < temp_val <= 31.5:
        base_pct = 0.017
    else:
        base_pct = 0.010

    baseline_daily_kg = cfg.total_biomass_kg * base_pct

    feed_factor = 1.0
    feed_reason = (
        "איכות מים אופטימלית — מנה יומית מלאה לפי ביומסה וטמפרטורה."
        if is_he
        else "Optimal water quality — standard ration."
    )

    if do_val <= th.do_critical_mg_l or tan_val >= th.tan_critical_mg_l or nh3_val >= th.nh3_critical_mg_l:
        feed_factor = 0.0
        feed_reason = (
            "עצירת האכלה מלאה: נמדדה חריגה קריטית בחמצן, באמוניה כללית או באמוניה רעילה."
            if is_he
            else "STOP FEEDING: Critical DO, TAN (>=1.5 mg/L), or toxic NH3 threshold reached."
        )
    elif (hypoxia_prob_6h is not None and hypoxia_prob_6h >= 0.65) or do_val <= th.do_warning_mg_l or tan_val >= th.tan_warning_mg_l or nh3_val >= th.nh3_warning_mg_l:
        feed_factor = 0.5
        feed_reason = (
            f"הפחתת האכלה ב-{_ltr('50%')}: אזהרת איכות מים או סיכון מוגבר להיפוקסיה ב-{_ltr('6')} השעות הקרובות."
            if is_he
            else "REDUCE FEEDING (-50%): Water quality warning or elevated 6h hypoxia risk."
        )
    elif activity < 0.45:
        feed_factor = 0.75
        feed_reason = (
            f"הפחתת האכלה ב-{_ltr('25%')}: זוהתה ירידה בפעילות האכלה של הדגים."
            if is_he
            else "REDUCE FEEDING (-25%): Low acoustic/visual feeding activity index."
        )

    recommended_daily_feed_kg = round(baseline_daily_kg * feed_factor, 2)

    recirc_factor = 1.0
    recirc_reason = (
        "זרימה נומינלית דרך מערכת הסינון הביולוגי והאקוופוניקה."
        if is_he
        else "Nominal Multi-Loop recirculation flow."
    )

    if tan_val >= th.tan_critical_mg_l or nh3_val >= th.nh3_critical_mg_l:
        recirc_factor = 1.40
        recirc_reason = (
            f"הגברת סחרור ({_ltr('+40%')}): האצת סינון אמוניה דרך הפילטר האירובי והאקוופוניקה."
            if is_he
            else "BOOST RECIRCULATION (+40%): Maximize aerobic biofilter & aquaponic stripping."
        )
    elif tan_val >= th.tan_warning_mg_l or no3_val >= th.nitrate_warning_mg_l:
        recirc_factor = 1.20
        recirc_reason = (
            f"הגברת סחרור ({_ltr('+20%')}): עומס חנקן מוגבר במעגל הביולוגי."
            if is_he
            else "INCREASE RECIRCULATION (+20%): Elevated nitrogen load in Multi-Loop system."
        )
    elif do_val <= th.do_warning_mg_l:
        recirc_factor = 1.15
        recirc_reason = (
            f"הגברת סחרור ({_ltr('+15%')}): תמיכה בחמצון וערבול המים בבריכה."
            if is_he
            else "INCREASE RECIRCULATION (+15%): Support oxygenation & water mixing."
        )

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
