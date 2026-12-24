"""Causal sensor cleaning and aquaculture feature engineering pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aquavoltaics.water_chemistry import (
    dissolved_oxygen_saturation,
    do_percent_saturation,
    unionized_ammonia_mg_l,
)


def clean_sensor_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly causal sensor cleaning (no future look-ahead / no bfill).

    Detects:
    1. Out-of-bounds physical sensor spikes (e.g., DO < 0.5 or > 15 mg/L, pH < 5.5 or > 10.0).
    2. Flatline stuck DO sensor (4+ consecutive identical readings).

    Replaces invalid readings with forward-filled values (`ffill`) so no future
    information leaks into past timestamps.
    """
    cleaned = df.copy()

    do_spike = (cleaned["do_mg_l"] < 0.5) | (cleaned["do_mg_l"] > 15.0)
    ph_spike = (cleaned["ph"] < 5.5) | (cleaned["ph"] > 10.0)
    # Causal rolling std over last 4 hours detects stuck sensor
    do_flatline = (
        cleaned["do_mg_l"].rolling(window=4, min_periods=4).std().fillna(1.0) == 0.0
    )

    cleaned["sensor_quality_flag"] = do_spike | ph_spike | do_flatline

    cleaned.loc[do_spike | do_flatline, "do_mg_l"] = np.nan
    cleaned.loc[ph_spike, "ph"] = np.nan

    # Strictly causal imputation (forward-fill only, never backward-fill)
    cleaned["do_mg_l"] = cleaned["do_mg_l"].ffill(limit=8)
    cleaned["ph"] = cleaned["ph"].ffill(limit=8)

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical-chemical and time-series features for control and ML."""
    feat = clean_sensor_data(df)

    # 1. Derived water chemistry
    feat["do_sat_mg_l"] = dissolved_oxygen_saturation(
        feat["temp_c"].to_numpy(), feat["salinity_ppt"].to_numpy()
    )
    feat["do_pct_sat"] = do_percent_saturation(
        feat["do_mg_l"].to_numpy(),
        feat["temp_c"].to_numpy(),
        feat["salinity_ppt"].to_numpy(),
    )
    feat["nh3_mg_l"] = unionized_ammonia_mg_l(
        feat["tan_mg_l"].to_numpy(),
        feat["temp_c"].to_numpy(),
        feat["ph"].to_numpy(),
        feat["salinity_ppt"].to_numpy(),
    )

    # 2. Cyclical time-of-day encoding
    hours = pd.to_datetime(feat["timestamp"]).dt.hour
    feat["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)

    # 3. Causal rates of change (derivatives)
    feat["do_delta_1h"] = feat["do_mg_l"].diff(1)
    feat["do_delta_3h"] = feat["do_mg_l"].diff(3)
    feat["tan_delta_3h"] = feat["tan_mg_l"].diff(3)
    feat["temp_delta_3h"] = feat["temp_c"].diff(3)
    feat["ph_delta_3h"] = feat["ph"].diff(3)

    # 4. Causal rolling windows (3h, 6h, 24h)
    feat["do_roll_mean_6h"] = feat["do_mg_l"].rolling(6, min_periods=1).mean()
    feat["do_roll_min_6h"] = feat["do_mg_l"].rolling(6, min_periods=1).min()
    feat["do_roll_std_6h"] = feat["do_mg_l"].rolling(6, min_periods=1).std().fillna(0.0)
    feat["tan_roll_mean_6h"] = feat["tan_mg_l"].rolling(6, min_periods=1).mean()
    feat["temp_roll_mean_24h"] = feat["temp_c"].rolling(24, min_periods=1).mean()

    # 5. Multi-Loop biofilter health & feed load indicators
    feat["no3_to_tan_ratio"] = feat["nitrate_mg_l"] / (feat["tan_mg_l"] + 0.05)
    feat["feed_6h_sum"] = feat["feed_kg_hr"].rolling(6, min_periods=1).sum()

    return feat


def create_early_warning_targets(
    df: pd.DataFrame,
    horizon_hours: int = 6,
    hypoxia_threshold_mg_l: float = 4.3,
    tan_threshold_mg_l: float = 1.5,
) -> pd.DataFrame:
    """Create strictly forward-looking binary labels for early warning ML models.

    Labels are 1 if a critical event occurs within the NEXT `horizon_hours` (t+1 .. t+h).
    """
    out = df.copy()

    # Forward-looking min DO and max TAN over [t+1, t+horizon_hours]
    future_do_min = (
        out["do_mg_l"]
        .shift(-1)
        .iloc[::-1]
        .rolling(horizon_hours, min_periods=1)
        .min()
        .iloc[::-1]
    )
    future_tan_max = (
        out["tan_mg_l"]
        .shift(-1)
        .iloc[::-1]
        .rolling(horizon_hours, min_periods=1)
        .max()
        .iloc[::-1]
    )

    out[f"target_hypoxia_{horizon_hours}h"] = (future_do_min < hypoxia_threshold_mg_l).astype(int)
    out[f"target_tan_breach_{horizon_hours}h"] = (future_tan_max >= tan_threshold_mg_l).astype(int)

    # Drop the final `horizon_hours` rows where the future window is incomplete
    return out.iloc[:-horizon_hours].copy()
