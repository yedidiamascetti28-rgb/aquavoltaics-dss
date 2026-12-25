"""Real-world solar irradiance & desert climate integration (Open-Meteo API) + PV yield model."""

from __future__ import annotations

import json
from typing import Optional
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

# Default coordinates: Central Arava, Israel (arid solar-aquaculture benchmark)
DEFAULT_ARAVA_LAT = 30.770008
DEFAULT_ARAVA_LON = 35.286150


def fetch_open_meteo_hourly(
    lat: float = DEFAULT_ARAVA_LAT,
    lon: float = DEFAULT_ARAVA_LON,
    past_days: int = 30,
    forecast_days: int = 3,
    timeout_sec: int = 8,
) -> Optional[pd.DataFrame]:
    """Fetch real hourly ambient temperature and shortwave solar radiation from Open-Meteo (free, no key).

    Returns a DataFrame with columns ['timestamp', 'ambient_temp_c', 'raw_solar_w_m2'],
    or None if offline/unreachable so callers can fall back gracefully.
    """
    params = urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,shortwave_radiation",
            "past_days": min(max(past_days, 1), 92),
            "forecast_days": min(max(forecast_days, 1), 7),
            "timezone": "Asia/Jerusalem",
        }
    )
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    req = Request(url, headers={"User-Agent": "AquaVoltaics-DSS/1.0"})

    try:
        with urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        hourly = payload.get("hourly", {})
        if not hourly or "time" not in hourly:
            return None
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(hourly["time"]),
                "ambient_temp_c": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
                "raw_solar_w_m2": pd.to_numeric(hourly["shortwave_radiation"], errors="coerce"),
            }
        )
        return df.dropna().reset_index(drop=True)
    except (URLError, TimeoutError, ValueError, KeyError):
        return None


def estimate_solar_pv_power_kw(
    raw_solar_w_m2: np.ndarray | float,
    ambient_temp_c: np.ndarray | float,
    pond_area_m2: float = 400.0,
    shading_pct: float = 75.0,
    panel_efficiency: float = 0.205,
    system_loss_factor: float = 0.86,
) -> np.ndarray | float:
    """Estimate hourly solar PV electrical output (kW) from panels covering the pond.

    Accounts for:
    - Active PV canopy area = pond_area_m2 * (shading_pct / 100)
    - Cell temperature derating (-0.38% per C above 25C STC)
    - Inverter/wiring/soiling performance ratio (system_loss_factor)
    """
    irradiance = np.clip(np.asarray(raw_solar_w_m2, dtype=float), 0.0, None)
    amb_t = np.asarray(ambient_temp_c, dtype=float)

    pv_area_m2 = pond_area_m2 * np.clip(shading_pct / 100.0, 0.0, 1.0)
    # Approximate NOCT cell temperature model
    cell_temp_c = amb_t + (irradiance / 800.0) * 20.0
    temp_derate = np.clip(1.0 - 0.0038 * np.maximum(0.0, cell_temp_c - 25.0), 0.70, 1.0)

    power_kw = (irradiance * pv_area_m2 * panel_efficiency * system_loss_factor * temp_derate) / 1000.0
    return float(power_kw) if np.ndim(power_kw) == 0 else power_kw
