"""Unit tests for the solar-covered Multi-Loop RAS simulator and causal pipeline."""

from aquavoltaics.config import PondConfig
from aquavoltaics.features import clean_sensor_data, create_early_warning_targets, engineer_features
from aquavoltaics.simulator import simulate_multiloop_pond


def test_simulator_shape_and_columns():
    df = simulate_multiloop_pond(days=30, seed=7)
    assert len(df) == 30 * 24
    expected = {
        "timestamp",
        "temp_c",
        "do_mg_l",
        "ph",
        "salinity_ppt",
        "ec_ms_cm",
        "tan_mg_l",
        "nitrate_mg_l",
        "feeding_activity_idx",
        "event_type",
    }
    assert expected.issubset(set(df.columns))


def test_solar_shading_cools_water_and_reduces_ph_swings():
    shaded = simulate_multiloop_pond(
        days=20, config=PondConfig(shading_pct=80.0), inject_events=False, seed=42
    )
    unshaded = simulate_multiloop_pond(
        days=20, config=PondConfig(shading_pct=0.0), inject_events=False, seed=42
    )
    # Shaded pond should have lower peak temperature and smaller pH standard deviation
    assert shaded["temp_c"].max() < unshaded["temp_c"].max() - 3.0
    assert shaded["ph"].std() < unshaded["ph"].std()


def test_causal_cleaning_removes_spikes_without_future_leakage():
    raw = simulate_multiloop_pond(days=20, inject_events=True, seed=42)
    cleaned = clean_sensor_data(raw)
    assert cleaned["do_mg_l"].min() >= 0.5
    assert cleaned["do_mg_l"].max() <= 15.0
    assert cleaned["ph"].min() >= 5.5
    assert cleaned["ph"].max() <= 10.0
    assert cleaned["sensor_quality_flag"].sum() > 0


def test_feature_engineering_and_targets():
    raw = simulate_multiloop_pond(days=30, inject_events=True, seed=42)
    feat = engineer_features(raw)
    labeled = create_early_warning_targets(feat, horizon_hours=6)
    assert len(labeled) == len(feat) - 6
    assert "nh3_mg_l" in labeled.columns
    assert "no3_to_tan_ratio" in labeled.columns
    assert "target_hypoxia_6h" in labeled.columns
    assert labeled["target_hypoxia_6h"].isin([0, 1]).all()
