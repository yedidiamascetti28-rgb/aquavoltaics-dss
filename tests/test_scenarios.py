"""Unit tests for test scenarios, 24h SCADA sensor summary table, and formal alarm log."""

from pathlib import Path

import pandas as pd

from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)
from aquavoltaics.features import engineer_features
from aquavoltaics.real_data_loader import load_real_pond_csv
from aquavoltaics.scenarios import (
    SCADA_METRIC_COLS,
    SCENARIO_KEYS,
    apply_test_scenario,
    build_alarm_log_entries,
    build_scenario_window,
    compute_24h_sensor_summary,
)
from aquavoltaics.simulator import simulate_multiloop_pond

SAMPLE_CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_real_pond.csv"



def test_all_four_test_scenarios_drive_physics_and_controllers():
    cfg = PondConfig(shading_pct=75.0, salinity_ppt=2.5)
    th = WaterQualityThresholds()
    raw = simulate_multiloop_pond(days=10, config=cfg, inject_events=False, seed=42)
    feat = engineer_features(raw)
    feat["predicted_risk_prob"] = 0.08

    unshaded_raw = simulate_multiloop_pond(
        days=10, config=PondConfig(shading_pct=0.0, salinity_ppt=2.5), inject_events=False, seed=42
    )
    unshaded_feat = engineer_features(unshaded_raw)
    base_row = feat.iloc[-1]

    for sc_key in SCENARIO_KEYS:
        state, risk, open_temp = apply_test_scenario(base_row, unshaded_feat, cfg, sc_key)
        status = evaluate_pond_status(state, th, lang="he")
        decision = recommend_feeding_and_recirculation(
            state, cfg, th, hypoxia_prob_6h=risk, lang="he"
        )
        assert status["severity"] in {"OK", "INFO", "WARNING", "CRITICAL"}
        assert open_temp >= state["temp_c"]

        if sc_key == "heatwave_44c":
            assert state["temp_c"] >= 33.0
            assert open_temp > state["temp_c"] + 5.0
            assert status["severity"] == "CRITICAL"
            assert decision["feed_multiplier_pct"] == 0
            assert decision["recirc_multiplier_pct"] == 140
        elif sc_key == "night_hypoxia_0300":
            assert state["pv_power_kw"] == 0.0
            assert state["do_mg_l"] < 4.0
            assert status["severity"] == "CRITICAL"
            assert decision["feed_multiplier_pct"] == 0
            assert decision["recirc_multiplier_pct"] == 115
        elif sc_key == "biofilter_fault":
            assert state["tan_mg_l"] >= 1.5
            assert state["no3_to_tan_ratio"] < 10.0
            assert status["severity"] == "CRITICAL"
            assert decision["feed_multiplier_pct"] == 0
            assert decision["recirc_multiplier_pct"] == 140


def test_24h_scada_sensor_summary_and_alarm_log_on_sample_csv():
    raw = load_real_pond_csv(str(SAMPLE_CSV_PATH), default_salinity_ppt=2.5, shading_pct=75.0)
    feat = engineer_features(raw)
    feat["predicted_risk_prob"] = 0.05

    cfg = PondConfig()
    th = WaterQualityThresholds()
    unshaded = pd.DataFrame({"timestamp": feat["timestamp"], "temp_c": feat["temp_c"] + 4.0})

    # Routine baseline check
    base_state, risk, _ = apply_test_scenario(feat.iloc[-1], unshaded, cfg, "baseline")
    summary_ok = compute_24h_sensor_summary(feat.tail(24), base_state, th)
    assert [r["row_key"] for r in summary_ok] == ["current", "min", "avg", "max"]
    for col in SCADA_METRIC_COLS:
        assert col in summary_ok[0]["cells"]
        assert summary_ok[0]["cells"][col]["level"] in {"ok", "warning", "critical"}
    assert summary_ok[1]["cells"]["do_mg_l"]["value"] <= summary_ok[2]["cells"]["do_mg_l"]["value"]
    assert summary_ok[2]["cells"]["do_mg_l"]["value"] <= summary_ok[3]["cells"]["do_mg_l"]["value"]

    # Crisis check highlights out-of-range cells and generates structured alarm rows
    hyp_state, hyp_risk, _ = apply_test_scenario(feat.iloc[-1], unshaded, cfg, "night_hypoxia_0300")
    hyp_win = build_scenario_window(feat.tail(24), hyp_state, "night_hypoxia_0300")
    summary_crit = compute_24h_sensor_summary(hyp_win, hyp_state, th)
    assert summary_crit[0]["cells"]["do_mg_l"]["level"] == "critical"

    hyp_status = evaluate_pond_status(hyp_state, th, lang="en")
    hyp_dec = recommend_feeding_and_recirculation(
        hyp_state, cfg, th, hypoxia_prob_6h=hyp_risk, lang="en"
    )
    alarms = build_alarm_log_entries(hyp_state, hyp_status, hyp_dec, th, hyp_risk, lang="en")
    assert len(alarms) >= 2
    assert any(entry["severity"] == "CRITICAL" for entry in alarms)
    assert all(set(entry.keys()) == {"severity", "timestamp", "finding", "action"} for entry in alarms)
