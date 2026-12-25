"""Configuration dataclasses for solar-covered Multi-Loop RAS simulation and control."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PondConfig:
    """Physical, biological, and operational parameters of a simulated pond."""

    volume_m3: float = 500.0
    mullet_biomass_kg: float = 2500.0
    prawn_biomass_kg: float = 350.0
    shading_pct: float = 75.0
    salinity_ppt: float = 2.5
    nominal_recirculation_m3_hr: float = 45.0
    base_ambient_temp_c: float = 31.0
    ambient_diurnal_amp_c: float = 7.5
    nitrification_efficiency: float = 0.88
    denitrification_efficiency: float = 0.72
    aquaponics_uptake_efficiency: float = 0.20
    surface_area_m2: float | None = None

    @property
    def total_biomass_kg(self) -> float:
        return self.mullet_biomass_kg + self.prawn_biomass_kg

    @property
    def effective_area_m2(self) -> float:
        return self.surface_area_m2 if self.surface_area_m2 is not None else (self.volume_m3 / 1.25)


@dataclass(frozen=True)
class WaterQualityThresholds:
    """Operational and biological water-quality thresholds for polyculture RAS."""

    # Dissolved oxygen (mg/L)
    do_warning_mg_l: float = 5.0
    do_critical_mg_l: float = 4.0

    # Total Ammonia Nitrogen (mg/L) — aligned with <1.5 mg/L pilot KPI
    tan_warning_mg_l: float = 1.0
    tan_critical_mg_l: float = 1.5

    # Toxic unionized ammonia NH3-N (mg/L)
    nh3_warning_mg_l: float = 0.03
    nh3_critical_mg_l: float = 0.05

    # Nitrate NO3-N (mg/L)
    nitrate_warning_mg_l: float = 45.0
    nitrate_critical_mg_l: float = 70.0

    # Temperature (C) for mullet + Macrobrachium rosenbergii polyculture
    temp_min_optimal_c: float = 24.0
    temp_max_optimal_c: float = 30.0
    temp_critical_high_c: float = 33.0

    # pH bounds
    ph_min: float = 6.8
    ph_max: float = 8.4
