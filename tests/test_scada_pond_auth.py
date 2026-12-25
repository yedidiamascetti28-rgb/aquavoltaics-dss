"""Unit tests for Arava coordinates, custom pond scaling, PIN/3x3 pattern auth, and Autonomy Levels 1-3."""

from __future__ import annotations

import pandas as pd
import pytest

from aquavoltaics.auth_autonomy import (
    DEFAULT_POND_SPEC,
    SafetyLimits,
    build_command_log_record,
    generate_salt,
    hash_access_secret,
    pond_differs_from_default,
    pond_spec_to_config,
    resolve_autonomy_control,
    can_save_custom_pond,
    has_saved_operator_profile,
    validate_custom_pond_name,
    validate_pattern_code,
    validate_pin_code,
    verify_access_secret,
)
from aquavoltaics.climate_solar import (
    DEFAULT_ARAVA_LAT,
    DEFAULT_ARAVA_LON,
    estimate_solar_pv_power_kw,
)
from aquavoltaics.config import PondConfig
from aquavoltaics.controllers import recommend_feeding_and_recirculation
from aquavoltaics.scenarios import apply_test_scenario
from aquavoltaics.simulator import simulate_multiloop_pond


def test_exact_arava_coordinates():
    assert DEFAULT_ARAVA_LAT == pytest.approx(30.770008, abs=1e-6)
    assert DEFAULT_ARAVA_LON == pytest.approx(35.286150, abs=1e-6)


def test_default_vs_custom_pond_dimensions_and_physics():
    default_cfg = PondConfig()
    assert default_cfg.volume_m3 == 500.0
    assert default_cfg.effective_area_m2 == pytest.approx(400.0)

    df_default = simulate_multiloop_pond(days=2, config=default_cfg, seed=42)

    # Custom pond with smaller surface area (320 m2) and smaller volume (320 m3)
    custom_area_cfg = PondConfig(volume_m3=320.0, surface_area_m2=320.0)
    assert custom_area_cfg.effective_area_m2 == pytest.approx(320.0)
    df_scaled = simulate_multiloop_pond(days=2, config=custom_area_cfg, seed=42)

    # Direct solar estimation scales strictly with pond_area_m2 * (shading/100)
    kw_400 = estimate_solar_pv_power_kw(
        raw_solar_w_m2=900.0, ambient_temp_c=35.0, pond_area_m2=400.0, shading_pct=75.0
    )
    kw_320 = estimate_solar_pv_power_kw(
        raw_solar_w_m2=900.0, ambient_temp_c=35.0, pond_area_m2=320.0, shading_pct=75.0
    )
    assert kw_320 / kw_400 == pytest.approx(320.0 / 400.0, abs=1e-6)

    # Daytime simulated PV power scales proportionally to surface_area_m2 (within 2-decimal rounding)
    day_mask = df_default["pv_power_kw"] > 1.0
    assert day_mask.any()
    ratio = df_scaled.loc[day_mask, "pv_power_kw"] / df_default.loc[day_mask, "pv_power_kw"]
    assert (ratio - 0.8).abs().max() < 1e-3

    # Smaller water volume increases TAN concentration for identical biomass & shading
    assert df_scaled["tan_mg_l"].mean() > df_default["tan_mg_l"].mean()

    # Full custom pond with changed biomass and nominal recirculation
    custom_full_cfg = PondConfig(
        volume_m3=320.0,
        surface_area_m2=320.0,
        nominal_recirculation_m3_hr=60.0,
        mullet_biomass_kg=1200.0,
        prawn_biomass_kg=150.0,
    )
    row_default = df_default.iloc[-1].to_dict()
    rec_default = recommend_feeding_and_recirculation(row_default, default_cfg)
    rec_custom = recommend_feeding_and_recirculation(row_default, custom_full_cfg)

    assert rec_custom["baseline_daily_feed_kg"] / rec_default["baseline_daily_feed_kg"] == pytest.approx(
        1350.0 / 2850.0, abs=1e-2
    )
    assert rec_custom["recommended_recirc_m3_hr"] > rec_default["recommended_recirc_m3_hr"]

    # Scenario helper respects custom surface_area_m2 in PV kW scaling
    state_def, _, _ = apply_test_scenario(row_default, df_default, default_cfg, "heatwave_44c")
    state_cust, _, _ = apply_test_scenario(
        df_scaled.iloc[-1].to_dict(), df_scaled, custom_full_cfg, "heatwave_44c"
    )
    assert float(state_cust["pv_power_kw"]) / float(state_def["pv_power_kw"]) == pytest.approx(0.8, abs=1e-2)


def test_custom_pond_name_validation_and_spec_conversion():
    assert pond_differs_from_default(DEFAULT_POND_SPEC) is False
    assert validate_custom_pond_name("", DEFAULT_POND_SPEC) is True

    custom_spec = dict(DEFAULT_POND_SPEC)
    custom_spec.update(
        {
            "id": "pond_1",
            "is_default": False,
            "surface_area_m2": 320.0,
            "avg_depth_m": 1.0,
            "volume_m3": 320.0,
            "nominal_recirculation_m3_hr": 60.0,
        }
    )
    assert pond_differs_from_default(custom_spec) is True
    assert validate_custom_pond_name("   ", custom_spec) is False
    assert validate_custom_pond_name("Pond 1", custom_spec) is True

    cfg_default = pond_spec_to_config(DEFAULT_POND_SPEC)
    assert cfg_default.surface_area_m2 is None
    assert cfg_default.effective_area_m2 == pytest.approx(400.0)

    cfg_custom = pond_spec_to_config(custom_spec, shading_override=65.0)
    assert cfg_custom.surface_area_m2 == pytest.approx(320.0)
    assert cfg_custom.volume_m3 == pytest.approx(320.0)
    assert cfg_custom.nominal_recirculation_m3_hr == pytest.approx(60.0)
    assert cfg_custom.shading_pct == pytest.approx(65.0)


def test_pin_and_pattern_validation_and_salted_hashing():
    assert validate_pin_code("1234") is True
    assert validate_pin_code("0007") is True
    assert validate_pin_code("123") is False
    assert validate_pin_code("12345") is False
    assert validate_pin_code("12a4") is False
    assert validate_pin_code("") is False

    assert validate_pattern_code([0, 1, 2]) is False  # fewer than 4 nodes
    assert validate_pattern_code([0, 1, 4, 1]) is False  # duplicate node
    assert validate_pattern_code([0, 9, 4, 7]) is False  # out of range
    assert validate_pattern_code([0, 1, 4, 7]) is True
    assert validate_pattern_code("0-1-4-7-8") is True

    salt = generate_salt()
    pin_hash = hash_access_secret("pin", "4829", salt)
    assert len(pin_hash) == 64
    assert verify_access_secret("pin", "4829", pin_hash, salt) is True
    assert verify_access_secret("pin", "4820", pin_hash, salt) is False
    assert verify_access_secret("pattern", "4-8-2-9", pin_hash, salt) is False

    pat_salt = generate_salt()
    pat_hash = hash_access_secret("pattern", [0, 1, 4, 7], pat_salt)
    assert verify_access_secret("pattern", "0-1-4-7", pat_hash, pat_salt) is True
    assert verify_access_secret("pattern", [0, 1, 4], pat_hash, pat_salt) is False
    assert verify_access_secret("pattern", [0, 1, 4, 8], pat_hash, pat_salt) is False
    assert verify_access_secret("pattern", "0-1-4-7", pat_hash, "") is False


def test_autonomy_levels_plc_interlock_and_manual_override():
    cfg = PondConfig(nominal_recirculation_m3_hr=50.0)
    healthy_row = {"do_mg_l": 6.4}
    critical_row = {"do_mg_l": 3.5}  # below 4.0 mg/L hard PLC threshold
    rec = {
        "feed_multiplier_pct": 100,
        "recommended_daily_feed_kg": 60.5,
        "baseline_daily_feed_kg": 60.5,
        "recirc_multiplier_pct": 100,
        "recommended_recirc_m3_hr": 50.0,
    }

    # Level 1: Advisory only, never dispatches under normal DO
    lvl1 = resolve_autonomy_control(
        autonomy_level=1,
        is_authenticated=True,
        emergency_override=False,
        recommended_decision=rec,
        current_row=healthy_row,
        config=cfg,
    )
    assert lvl1["command_dispatched"] is False
    assert lvl1["action_status"] == "advisory"
    assert lvl1["applied_feed_pct"] is None
    assert lvl1["applied_recirc_pct"] is None

    # Level 2: Unauthenticated click must be rejected
    lvl2_unauth = resolve_autonomy_control(
        autonomy_level=2,
        is_authenticated=False,
        emergency_override=False,
        recommended_decision=rec,
        current_row=healthy_row,
        config=cfg,
        approve_clicked=True,
    )
    assert lvl2_unauth["auth_rejected"] is True
    assert lvl2_unauth["command_dispatched"] is False
    assert lvl2_unauth["applied_feed_pct"] is None

    # Level 2: Authenticated click dispatches recommended setpoints
    lvl2_ok = resolve_autonomy_control(
        autonomy_level=2,
        is_authenticated=True,
        emergency_override=False,
        recommended_decision=rec,
        current_row=healthy_row,
        config=cfg,
        approve_clicked=True,
    )
    assert lvl2_ok["auth_rejected"] is False
    assert lvl2_ok["command_dispatched"] is True
    assert lvl2_ok["action_status"] == "operator_approved"
    assert lvl2_ok["applied_feed_pct"] == 100
    assert lvl2_ok["applied_recirc_m3_hr"] == pytest.approx(50.0)

    # Level 3: Autonomous bounded control clamps setpoints within SafetyLimits
    tight_limits = SafetyLimits(feed_min_pct=20, feed_max_pct=70, recirc_min_pct=90, recirc_max_pct=110)
    extreme_rec = {
        "feed_multiplier_pct": 100,
        "recommended_daily_feed_kg": 60.5,
        "baseline_daily_feed_kg": 60.5,
        "recirc_multiplier_pct": 135,
        "recommended_recirc_m3_hr": 67.5,
    }
    lvl3_bounded = resolve_autonomy_control(
        autonomy_level=3,
        is_authenticated=False,
        emergency_override=False,
        recommended_decision=extreme_rec,
        current_row=healthy_row,
        config=cfg,
        safety_limits=tight_limits,
    )
    assert lvl3_bounded["command_dispatched"] is True
    assert lvl3_bounded["action_status"] == "autonomous"
    assert lvl3_bounded["applied_feed_pct"] == 70
    assert lvl3_bounded["applied_recirc_pct"] == 110
    assert lvl3_bounded["applied_recirc_m3_hr"] == pytest.approx(55.0)

    # Level 3 + Emergency Manual Override cuts feeding to 0%
    lvl3_override = resolve_autonomy_control(
        autonomy_level=3,
        is_authenticated=True,
        emergency_override=True,
        recommended_decision=rec,
        current_row=healthy_row,
        config=cfg,
    )
    assert lvl3_override["command_dispatched"] is True
    assert lvl3_override["action_status"] == "manual_override"
    assert lvl3_override["applied_feed_pct"] == 0
    assert lvl3_override["applied_feed_kg"] == 0.0

    # Hard PLC interlock at DO < 4.0 mg/L overrides all levels (including Level 1 & unauthenticated Level 2)
    for level in (1, 2, 3):
        plc_res = resolve_autonomy_control(
            autonomy_level=level,
            is_authenticated=False,
            emergency_override=False,
            recommended_decision=rec,
            current_row=critical_row,
            config=cfg,
            safety_limits=tight_limits,
        )
        assert plc_res["plc_interlock_active"] is True
        assert plc_res["command_dispatched"] is True
        assert plc_res["action_status"] == "plc_interlock"
        assert plc_res["applied_feed_pct"] == 0
        assert plc_res["applied_recirc_pct"] >= 115

    # Log record formatting check
    record = build_command_log_record(
        timestamp=pd.Timestamp("2026-06-15 14:00:00"),
        pond_name="Pond 1",
        operator_name="Operator A",
        autonomy_level=2,
        severity="WARNING",
        finding="High water temperature",
        action="Feed 50% | Recirc 115%",
    )
    assert record["timestamp"] == "2026-06-15 14:00"
    assert record["pond_name"] == "Pond 1"
    assert record["operator_name"] == "Operator A"
    assert record["autonomy_level"] == 2


def test_has_saved_operator_profile_validation():
    assert has_saved_operator_profile(None) is False
    assert has_saved_operator_profile({}) is False
    assert (
        has_saved_operator_profile(
            {"name": "", "auth_mode": "pin", "auth_hash": "abc", "auth_salt": "xyz"}
        )
        is False
    )
    assert (
        has_saved_operator_profile(
            {"name": "Yedidia", "auth_mode": "pin", "auth_hash": "", "auth_salt": "xyz"}
        )
        is False
    )
    assert (
        has_saved_operator_profile(
            {"name": "Yedidia", "auth_mode": "invalid", "auth_hash": "abc", "auth_salt": "xyz"}
        )
        is False
    )
    assert (
        has_saved_operator_profile(
            {"name": "Yedidia", "auth_mode": "pin", "auth_hash": "abc", "auth_salt": "xyz"}
        )
        is True
    )
    assert (
        has_saved_operator_profile(
            {"name": "Yedidia", "auth_mode": "pattern", "auth_hash": "abc", "auth_salt": "xyz"}
        )
        is True
    )


def test_can_save_custom_pond_requires_saved_authenticated_user():
    default_spec = dict(DEFAULT_POND_SPEC)
    custom_spec = {**DEFAULT_POND_SPEC, "surface_area_m2": 650.0, "volume_m3": 812.5}
    saved_profile = {
        "name": "Yedidia",
        "auth_mode": "pin",
        "auth_hash": "deadbeef",
        "auth_salt": "salty",
    }
    unsaved_profile = {
        "name": "",
        "auth_mode": "",
        "auth_hash": "",
        "auth_salt": "",
    }

    # Default dimensions do not require an authenticated saved user
    assert can_save_custom_pond(default_spec, False, unsaved_profile) is True

    # Custom dimensions are blocked without auth or without a saved profile
    assert can_save_custom_pond(custom_spec, False, unsaved_profile) is False
    assert can_save_custom_pond(custom_spec, True, unsaved_profile) is False
    assert can_save_custom_pond(custom_spec, False, saved_profile) is False

    # Custom dimensions are allowed once the user has a saved profile and is authenticated
    assert can_save_custom_pond(custom_spec, True, saved_profile) is True
