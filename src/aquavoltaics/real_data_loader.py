"""Adapter for real-world aquaculture/aquaponics sensor CSVs + stress-test fault injection."""

from __future__ import annotations

from typing import BinaryIO, Union

import numpy as np
import pandas as pd

from aquavoltaics.water_chemistry import salinity_to_ec_ms_cm

# Flexible column aliases for Kaggle Aquaponics, AquaSustain-Bench, and custom field logs
COLUMN_ALIASES: dict[str, list[str]] = {
    "timestamp": ["timestamp", "created_at", "date", "datetime", "time"],
    "temp_c": ["temp_c", "temperature(c)", "temperature", "temp", "water_temp"],
    "do_mg_l": ["do_mg_l", "dissolved_oxygen(g/ml)", "dissolved_oxygen", "do", "oxygen"],
    "ph": ["ph", "ph_value"],
    "tan_mg_l": ["tan_mg_l", "ammonia(g/ml)", "ammonia", "tan", "nh4"],
    "nitrate_mg_l": ["nitrate_mg_l", "nitrate(g/ml)", "nitrate", "no3"],
    "turbidity_ntu": ["turbidity_ntu", "turbidity(ntu)", "turbidity"],
    "salinity_ppt": ["salinity_ppt", "salinity", "sal"],
    "ec_ms_cm": ["ec_ms_cm", "ec", "conductivity"],
}


def load_real_pond_csv(
    source: Union[str, BinaryIO],
    default_salinity_ppt: float = 2.5,
    shading_pct: float = 75.0,
) -> pd.DataFrame:
    """Load and normalize a real aquaculture/aquaponics CSV into the AquaVoltaics schema.

    Supports Kaggle 'Sensor Based Aquaponics Fish Pond Datasets', AquaSustain-Bench,
    or manual field logs. Missing optional columns are safely populated with defaults.
    """
    raw = pd.read_csv(source)
    lower_map = {c.strip().lower().replace(" ", "_"): c for c in raw.columns}

    rename_dict: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_map:
                rename_dict[lower_map[alias]] = canonical
                break

    df = raw.rename(columns=rename_dict).copy()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    else:
        df["timestamp"] = pd.date_range(start="2026-06-01", periods=len(df), freq="h")

    # Coerce numeric columns
    defaults = {
        "temp_c": 27.0,
        "do_mg_l": 6.2,
        "ph": 7.5,
        "tan_mg_l": 0.5,
        "nitrate_mg_l": 20.0,
        "turbidity_ntu": 25.0,
        "salinity_ppt": default_salinity_ppt,
    }
    for col, fallback in defaults.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").ffill().fillna(fallback)
        else:
            df[col] = fallback

    if "ec_ms_cm" not in df.columns:
        df["ec_ms_cm"] = salinity_to_ec_ms_cm(df["salinity_ppt"].to_numpy(), df["temp_c"].to_numpy())
    else:
        df["ec_ms_cm"] = pd.to_numeric(df["ec_ms_cm"], errors="coerce").ffill().fillna(4.0)

    df["shading_pct"] = float(shading_pct)
    if "solar_irradiance_w_m2" not in df.columns:
        hrs = df["timestamp"].dt.hour.to_numpy()
        df["solar_irradiance_w_m2"] = np.maximum(0.0, np.sin(np.pi * (hrs - 6) / 12.0)) * 900.0 * (1.0 - 0.85 * (shading_pct / 100.0))
    if "feeding_activity_idx" not in df.columns:
        df["feeding_activity_idx"] = 0.78
    if "feed_kg_hr" not in df.columns:
        hrs = df["timestamp"].dt.hour.to_numpy()
        df["feed_kg_hr"] = np.where(np.isin(hrs, [7, 12, 17]), 20.0, 0.0)
    if "recirculation_m3_hr" not in df.columns:
        df["recirculation_m3_hr"] = 45.0
    if "is_sensor_fault" not in df.columns:
        df["is_sensor_fault"] = False

    return df


def inject_stress_test_event(
    df: pd.DataFrame,
    scenario: str = "night_hypoxia",
    start_frac: float = 0.75,
    duration_hours: int = 8,
) -> pd.DataFrame:
    """Overlay a synthetic stress-test event onto real pond telemetry to validate alert logic."""
    stressed = df.copy()
    n = len(stressed)
    if n < duration_hours + 2:
        return stressed

    s = int(np.clip(n * start_frac, 1, n - duration_hours - 1))
    e = s + duration_hours

    if scenario == "night_hypoxia":
        drop = np.linspace(0.4, 3.2, duration_hours)
        stressed.loc[s : e - 1, "do_mg_l"] = np.clip(
            stressed.loc[s : e - 1, "do_mg_l"].to_numpy() - drop, 1.8, 12.0
        )
    elif scenario == "biofilter_failure":
        surge = np.linspace(0.3, 1.8, duration_hours)
        stressed.loc[s : e - 1, "tan_mg_l"] = stressed.loc[s : e - 1, "tan_mg_l"].to_numpy() + surge
    elif scenario == "sensor_spike":
        stressed.loc[s, "do_mg_l"] = 18.9
        stressed.loc[s, "is_sensor_fault"] = True

    return stressed
