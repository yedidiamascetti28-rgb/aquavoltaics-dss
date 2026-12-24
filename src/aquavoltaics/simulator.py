"""Synthetic hourly time-series simulator for a solar-covered Multi-Loop RAS pond."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aquavoltaics.config import PondConfig
from aquavoltaics.water_chemistry import (
    dissolved_oxygen_saturation,
    salinity_to_ec_ms_cm,
)


def simulate_multiloop_pond(
    days: int = 90,
    config: PondConfig | None = None,
    inject_events: bool = True,
    seed: int = 42,
    start_date: str = "2026-06-01",
) -> pd.DataFrame:
    """Generate realistic hourly sensor telemetry for a solar-covered Multi-Loop RAS pond.

    Models:
    - Desert diurnal ambient temperature and solar irradiance.
    - Solar shading effect: lowers peak water temperature (up to ~6-7C) and suppresses
      phytoplankton/algae blooms (cutting diurnal DO/pH swings by >50%).
    - Scheduled feeding events driving acoustic/visual feeding activity, oxygen demand,
      and delayed TAN excretion.
    - Multi-Loop nitrogen dynamics: aerobic nitrification (TAN -> NO3), anaerobic
      denitrification, and aquaponic nutrient uptake.
    - Optional fault/stress injection: nighttime hypoxia, biofilter drop, heatwave,
      and sensor faults (spikes and flatlines).
    """
    cfg = config or PondConfig()
    rng = np.random.default_rng(seed)

    n_hours = days * 24
    timestamps = pd.date_range(start=start_date, periods=n_hours, freq="h")
    hours_of_day = timestamps.hour.to_numpy()
    day_index = np.arange(n_hours) / 24.0

    # Shading factor: 0.0 (unshaded) -> 1.0 (fully shaded)
    shade = np.clip(cfg.shading_pct / 100.0, 0.0, 1.0)
    algae_factor = 1.0 - 0.68 * shade  # Solar shading suppresses uncontrolled algae blooms

    # 1. Ambient climate & solar irradiance (desert summer profile)
    seasonal_drift = 2.0 * np.sin(2.0 * np.pi * day_index / 90.0)
    ambient_temp = (
        cfg.base_ambient_temp_c
        + seasonal_drift
        + cfg.ambient_diurnal_amp_c * np.sin(2.0 * np.pi * (hours_of_day - 9) / 24.0)
        + rng.normal(0.0, 0.5, n_hours)
    )
    raw_solar = np.maximum(0.0, np.sin(np.pi * (hours_of_day - 6) / 12.0)) * 950.0
    under_panel_solar = raw_solar * (1.0 - 0.85 * shade) + rng.normal(0.0, 8.0, n_hours)
    under_panel_solar = np.clip(under_panel_solar, 0.0, None)

    # 2. Prepare event masks (ground truth)
    event_type = np.full(n_hours, "normal", dtype=object)
    is_sensor_fault = np.zeros(n_hours, dtype=bool)
    aeration_mult = np.ones(n_hours, dtype=float)
    biofilter_mult = np.ones(n_hours, dtype=float)
    heatwave_offset = np.zeros(n_hours, dtype=float)

    if inject_events and days >= 15:
        # Inject nighttime hypoxia events (~1 every 7 days, progressive aeration loss)
        hypoxia_starts = np.arange(4 * 24 + 20, n_hours - 14, 7 * 24)
        for s in hypoxia_starts:
            dur = int(rng.integers(9, 13))
            aeration_mult[s : s + dur] = np.linspace(0.60, 0.05, dur)
            event_type[s : s + dur] = "hypoxia_event"

        # Inject biofilter efficiency drops (~1 every 15 days)
        bio_starts = np.arange(7 * 24 + 8, n_hours - 24, 15 * 24)
        for s in bio_starts:
            dur = int(rng.integers(14, 22))
            biofilter_mult[s : s + dur] = 0.20
            event_type[s : s + dur] = "biofilter_drop"

        # Inject heatwaves (~1 every 24 days)
        heat_starts = np.arange(12 * 24, n_hours - 48, 24 * 24)
        for s in heat_starts:
            dur = 36
            heatwave_offset[s : s + dur] = 4.5 * np.sin(np.linspace(0, np.pi, dur))
            event_type[s : s + dur] = "heatwave"

    # 3. State-space hourly simulation
    temp_c = np.zeros(n_hours)
    do_mg_l = np.zeros(n_hours)
    ph = np.zeros(n_hours)
    salinity_ppt = np.zeros(n_hours)
    tan_mg_l = np.zeros(n_hours)
    nitrate_mg_l = np.zeros(n_hours)
    turbidity_ntu = np.zeros(n_hours)
    feed_kg_hr = np.zeros(n_hours)
    feeding_activity_idx = np.zeros(n_hours)
    recirculation_m3_hr = np.full(n_hours, cfg.nominal_recirculation_m3_hr)

    # Initial states
    temp_c[0] = 26.0 + (1.0 - shade) * 5.5
    do_mg_l[0] = 6.6
    ph[0] = 7.55
    salinity_ppt[0] = cfg.salinity_ppt
    tan_mg_l[0] = 0.45
    nitrate_mg_l[0] = 18.0
    turbidity_ntu[0] = 28.0

    # Daily feed rate ~2.2% of total biomass split into 3 feedings (07:00, 12:00, 17:00)
    feed_per_meal = (cfg.total_biomass_kg * 0.022) / 3.0
    feeding_hours = {7, 12, 17}

    for t in range(1, n_hours):
        hr = hours_of_day[t]

        # Water temperature with thermal inertia & strong solar shading cooling (~6-7C peak reduction)
        target_water_temp = (
            25.0
            + 0.45 * (ambient_temp[t] - 26.0) * (1.0 - 0.55 * shade)
            + 8.5 * (1.0 - shade) * (0.45 + 0.55 * (raw_solar[t] / 950.0))
            + heatwave_offset[t] * (1.0 - 0.45 * shade)
        )
        temp_c[t] = 0.84 * temp_c[t - 1] + 0.16 * target_water_temp + rng.normal(0.0, 0.08)

        # Salinity (very slight evaporation drift, minimized by solar cover)
        evap_drift = 0.0004 * (1.0 - 0.75 * shade)
        salinity_ppt[t] = np.clip(
            salinity_ppt[t - 1] + evap_drift + rng.normal(0.0, 0.015),
            0.5,
            35.0,
        )

        # Feeding event & acoustic/visual "boil effect" activity index
        if hr in feeding_hours:
            feed_kg_hr[t] = feed_per_meal
            stress_penalty = 0.45 if do_mg_l[t - 1] < 4.5 else 0.0
            feeding_activity_idx[t] = np.clip(
                0.85 - stress_penalty + rng.normal(0.0, 0.06), 0.1, 1.0
            )
        else:
            feeding_activity_idx[t] = np.clip(0.18 + rng.normal(0.0, 0.04), 0.05, 0.45)

        # Dissolved oxygen dynamics (mg/L)
        do_sat = float(dissolved_oxygen_saturation(temp_c[t], salinity_ppt[t]))
        recent_feed = feed_kg_hr[max(0, t - 3) : t + 1].sum()
        temp_q10 = 1.0 + 0.055 * (temp_c[t] - 26.0)
        respiration = (0.58 + 0.014 * recent_feed) * temp_q10

        # Algae photosynthesis (day) vs algae respiration (night) — suppressed by shading
        algae_photo = 0.90 * algae_factor * (raw_solar[t] / 950.0)
        algae_night_resp = 0.35 * algae_factor * (1.0 if raw_solar[t] < 20 else 0.0)

        # Mechanical aeration pushes DO toward ~92% saturation
        aeration_input = 0.32 * aeration_mult[t] * (do_sat * 0.92 - do_mg_l[t - 1])

        do_next = (
            do_mg_l[t - 1]
            + aeration_input
            + algae_photo
            - respiration * 0.65
            - algae_night_resp
            + rng.normal(0.0, 0.08)
        )
        do_mg_l[t] = np.clip(do_next, 1.5, do_sat * 1.25)

        # pH dynamics: daytime CO2 uptake by algae raises pH; respiration & nitrification lower pH
        ph_target = (
            7.50
            + 0.95 * algae_factor * (raw_solar[t] / 950.0)
            - 0.25 * algae_factor * (1.0 if raw_solar[t] < 20 else 0.0)
            - 0.08 * (tan_mg_l[t - 1] - 0.5)
        )
        ph[t] = np.clip(0.80 * ph[t - 1] + 0.20 * ph_target + rng.normal(0.0, 0.03), 6.2, 9.4)

        # Multi-Loop Nitrogen Chain: Feeding -> TAN -> Nitrification -> NO3 -> Denit + Aquaponics
        lagged_feed = feed_kg_hr[t - 2] if t >= 2 else 0.0
        tan_input = (lagged_feed * 30.0) / cfg.volume_m3 + 0.025
        nitrification_rate = 0.22 * cfg.nitrification_efficiency * biofilter_mult[t]
        tan_oxidized = tan_mg_l[t - 1] * nitrification_rate
        tan_mg_l[t] = np.clip(
            tan_mg_l[t - 1] + tan_input - tan_oxidized + rng.normal(0.0, 0.02),
            0.05,
            4.5,
        )

        # Nitrate accumulates from nitrification, removed by anaerobic denitrification + aquaponics
        no3_removal_rate = 0.06 * (cfg.denitrification_efficiency + cfg.aquaponics_uptake_efficiency)
        nitrate_mg_l[t] = np.clip(
            nitrate_mg_l[t - 1]
            + tan_oxidized * 3.8
            - nitrate_mg_l[t - 1] * no3_removal_rate
            + rng.normal(0.0, 0.25),
            2.0,
            120.0,
        )

        # Turbidity (biofloc + suspended solids, controlled by drum filter)
        turbidity_ntu[t] = np.clip(
            0.92 * turbidity_ntu[t - 1]
            + 0.08 * (24.0 + 18.0 * algae_factor + 0.3 * recent_feed)
            + rng.normal(0.0, 0.6),
            8.0,
            120.0,
        )

    ec_ms_cm = salinity_to_ec_ms_cm(salinity_ppt, temp_c)

    # 4. Inject sensor faults (spikes & flatlines) cleanly on top of true readings
    if inject_events and days >= 15:
        spike_indices = rng.choice(np.arange(48, n_hours - 24), size=max(4, days // 12), replace=False)
        for idx in spike_indices:
            if rng.random() < 0.5:
                do_mg_l[idx] = float(rng.choice([0.1, 18.5]))
            else:
                ph[idx] = float(rng.choice([3.2, 11.4]))
            is_sensor_fault[idx] = True
            event_type[idx] = "sensor_fault"

        flatline_starts = np.arange(8 * 24 + 4, n_hours - 10, 22 * 24)
        for s in flatline_starts:
            stuck_val = do_mg_l[s]
            do_mg_l[s : s + 6] = stuck_val
            is_sensor_fault[s : s + 6] = True
            event_type[s : s + 6] = "sensor_fault"

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "ambient_temp_c": np.round(ambient_temp, 2),
            "solar_irradiance_w_m2": np.round(under_panel_solar, 1),
            "shading_pct": float(cfg.shading_pct),
            "temp_c": np.round(temp_c, 2),
            "do_mg_l": np.round(do_mg_l, 2),
            "ph": np.round(ph, 2),
            "salinity_ppt": np.round(salinity_ppt, 2),
            "ec_ms_cm": np.round(ec_ms_cm, 2),
            "tan_mg_l": np.round(tan_mg_l, 3),
            "nitrate_mg_l": np.round(nitrate_mg_l, 2),
            "turbidity_ntu": np.round(turbidity_ntu, 1),
            "feeding_activity_idx": np.round(feeding_activity_idx, 2),
            "feed_kg_hr": np.round(feed_kg_hr, 2),
            "recirculation_m3_hr": np.round(recirculation_m3_hr, 1),
            "event_type": event_type,
            "is_sensor_fault": is_sensor_fault,
        }
    )
