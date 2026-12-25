"""Unit tests for hybrid solar PV yield, real CSV adapter, external weather, and stress-testing."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aquavoltaics.climate_solar import estimate_solar_pv_power_kw
from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)
from aquavoltaics.features import create_early_warning_targets, engineer_features
from aquavoltaics.models import train_early_warning_model
from aquavoltaics.real_data_loader import inject_stress_test_event, load_real_pond_csv
from aquavoltaics.simulator import simulate_multiloop_pond

SAMPLE_CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_real_pond.csv"



def test_solar_pv_yield_scales_with_irradiance_and_shading():
    p_night = estimate_solar_pv_power_kw(0.0, 22.0, pond_area_m2=400.0, shading_pct=75.0)
    p_noon = estimate_solar_pv_power_kw(900.0, 35.0, pond_area_m2=400.0, shading_pct=75.0)
    p_half_shade = estimate_solar_pv_power_kw(900.0, 35.0, pond_area_m2=400.0, shading_pct=37.5)

    assert p_night == 0.0
    assert p_noon > 35.0
    assert p_half_shade == pytest.approx(p_noon / 2.0, rel=1e-4)


def test_simulator_accepts_external_weather_series_without_error():
    ts = pd.date_range("2026-12-01", periods=20 * 24, freq="h")
    weather = pd.DataFrame(
        {
            "timestamp": ts,
            "ambient_temp_c": 18.0 + 6.0 * np.sin(2 * np.pi * ts.hour / 24.0),
            "raw_solar_w_m2": np.maximum(0.0, np.sin(np.pi * (ts.hour - 6) / 12.0)) * 650.0,
        }
    )
    raw = simulate_multiloop_pond(days=20, config=PondConfig(shading_pct=75.0), external_weather=weather)
    assert len(raw) == 20 * 24
    feat = engineer_features(raw)
    labeled = create_early_warning_targets(feat, horizon_hours=6)
    res = train_early_warning_model(labeled, target_col="target_hypoxia_6h")
    assert "metrics" in res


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


def test_sample_real_pond_csv_loads_cleans_and_drives_controllers():
    assert SAMPLE_CSV_PATH.exists(), f"Missing sample CSV at {SAMPLE_CSV_PATH}"

    raw = load_real_pond_csv(str(SAMPLE_CSV_PATH), default_salinity_ppt=2.5, shading_pct=75.0)
    assert len(raw) == 7 * 24
    # Confirm raw telemetry includes the realistic faults prior to causal cleaning
    assert raw["do_mg_l"].max() > 15.0
    assert raw["ph"].max() > 10.0

    feat = engineer_features(raw)
    assert feat["sensor_quality_flag"].sum() >= 3
    assert feat["do_mg_l"].between(0.5, 15.0).all()
    assert feat["ph"].between(5.5, 10.0).all()
    assert not feat[["do_mg_l", "nh3_mg_l", "do_pct_sat", "no3_to_tan_ratio"]].isna().any().any()

    cfg = PondConfig(shading_pct=75.0, salinity_ppt=2.5)
    thresholds = WaterQualityThresholds()
    latest = feat.iloc[-1]

    for lang in ("en", "he"):
        status = evaluate_pond_status(latest, thresholds, lang=lang)
        decision = recommend_feeding_and_recirculation(latest, cfg, thresholds, lang=lang)
        assert status["severity"] in {"OK", "INFO", "WARNING", "CRITICAL"}
        assert status["alerts"]
        assert decision["recommended_daily_feed_kg"] >= 0.0
        assert decision["recommended_recirc_m3_hr"] > 0.0


def test_sample_real_pond_csv_with_injected_stress_triggers_critical_control():
    raw = load_real_pond_csv(str(SAMPLE_CSV_PATH))
    cfg = PondConfig()
    thresholds = WaterQualityThresholds()

    hyp_feat = engineer_features(inject_stress_test_event(raw, scenario="night_hypoxia"))
    hyp_peak = hyp_feat.loc[hyp_feat["do_mg_l"].idxmin()]
    hyp_status = evaluate_pond_status(hyp_peak, thresholds, lang="en")
    hyp_decision = recommend_feeding_and_recirculation(hyp_peak, cfg, thresholds, lang="en")
    assert hyp_status["severity"] == "CRITICAL"
    assert hyp_decision["feed_multiplier_pct"] == 0
    assert hyp_decision["recirc_multiplier_pct"] > 100

    bio_feat = engineer_features(inject_stress_test_event(raw, scenario="biofilter_failure"))
    bio_peak = bio_feat.loc[bio_feat["tan_mg_l"].idxmax()]
    bio_status = evaluate_pond_status(bio_peak, thresholds, lang="he")
    bio_decision = recommend_feeding_and_recirculation(bio_peak, cfg, thresholds, lang="he")
    assert bio_status["severity"] == "CRITICAL"
    assert bio_decision["feed_multiplier_pct"] == 0
    assert bio_decision["recirc_multiplier_pct"] == 140

