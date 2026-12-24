"""Unit tests for hybrid solar PV yield, real CSV adapter, and stress-testing."""

import io

import numpy as np
import pytest

from aquavoltaics.climate_solar import estimate_solar_pv_power_kw
from aquavoltaics.real_data_loader import inject_stress_test_event, load_real_pond_csv


def test_solar_pv_yield_scales_with_irradiance_and_shading():
    p_night = estimate_solar_pv_power_kw(0.0, 22.0, pond_area_m2=400.0, shading_pct=75.0)
    p_noon = estimate_solar_pv_power_kw(900.0, 35.0, pond_area_m2=400.0, shading_pct=75.0)
    p_half_shade = estimate_solar_pv_power_kw(900.0, 35.0, pond_area_m2=400.0, shading_pct=37.5)

    assert p_night == 0.0
    assert p_noon > 35.0  # ~300 m2 PV canopy at 900 W/m2 yields ~40-48 kW
    assert p_half_shade == pytest.approx(p_noon / 2.0, rel=1e-4)


def test_real_csv_loader_normalizes_kaggle_style_columns():
    csv_text = """created_at,Temperature(C),Dissolved_Oxygen(g/ml),PH,Ammonia(g/ml),Nitrate(g/ml),Turbidity(NTU)
2026-06-01 00:00:00,26.5,6.4,7.5,0.42,18.0,22.0
2026-06-01 01:00:00,26.3,6.3,7.5,0.45,18.5,22.5
2026-06-01 02:00:00,26.1,6.2,7.4,0.48,19.0,23.0
"""
    df = load_real_pond_csv(io.StringIO(csv_text))
    assert len(df) == 3
    assert {"timestamp", "temp_c", "do_mg_l", "ph", "tan_mg_l", "nitrate_mg_l", "ec_ms_cm"}.issubset(df.columns)
    assert df["do_mg_l"].iloc[0] == pytest.approx(6.4)


def test_stress_test_injection_creates_hypoxia_and_tan_breach():
    rows = "\n".join(
        [f"2026-06-01 {h:02d}:00:00,27.0,6.5,7.5,0.5,20.0" for h in range(24)]
    )
    csv_text = "timestamp,temp_c,do_mg_l,ph,tan_mg_l,nitrate_mg_l\n" + rows
    base = load_real_pond_csv(io.StringIO(csv_text))

    hyp = inject_stress_test_event(base, scenario="night_hypoxia", start_frac=0.5, duration_hours=6)
    bio = inject_stress_test_event(base, scenario="biofilter_failure", start_frac=0.5, duration_hours=6)

    assert hyp["do_mg_l"].min() < 4.0
    assert bio["tan_mg_l"].max() > 1.5
