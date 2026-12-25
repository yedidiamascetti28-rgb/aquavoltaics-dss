"""Unit tests for the biological rule engine and feeding/recirculation controllers."""

from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)


def test_optimal_pond_status_and_full_feeding():
    row = {
        "do_mg_l": 6.8,
        "tan_mg_l": 0.45,
        "nh3_mg_l": 0.01,
        "temp_c": 27.0,
        "ph": 7.5,
        "nitrate_mg_l": 18.0,
        "feeding_activity_idx": 0.85,
        "sensor_quality_flag": False,
    }
    status = evaluate_pond_status(row)
    decision = recommend_feeding_and_recirculation(row)

    assert status["severity"] == "OK"
    assert decision["feed_multiplier_pct"] == 100
    assert decision["recirc_multiplier_pct"] == 100


def test_tan_kpi_breach_stops_feeding_and_boosts_recirculation():
    row = {
        "do_mg_l": 6.2,
        "tan_mg_l": 1.65,  # Breaches >= 1.5 mg/L KPI
        "nh3_mg_l": 0.04,
        "temp_c": 27.5,
        "ph": 7.6,
        "nitrate_mg_l": 25.0,
        "feeding_activity_idx": 0.80,
        "sensor_quality_flag": False,
    }
    status = evaluate_pond_status(row)
    decision = recommend_feeding_and_recirculation(row)

    assert status["severity"] == "CRITICAL"
    assert decision["recommended_daily_feed_kg"] == 0.0
    assert decision["recirc_multiplier_pct"] == 140


def test_high_ml_hypoxia_risk_throttles_feeding():
    row = {
        "do_mg_l": 5.4,
        "tan_mg_l": 0.6,
        "nh3_mg_l": 0.01,
        "temp_c": 27.5,
        "ph": 7.6,
        "nitrate_mg_l": 20.0,
        "feeding_activity_idx": 0.80,
        "sensor_quality_flag": False,
    }
    decision = recommend_feeding_and_recirculation(row, hypoxia_prob_6h=0.80)
    assert decision["feed_multiplier_pct"] == 50


def test_hebrew_alerts_isolate_ltr_ranges_and_units():
    row = {
        "do_mg_l": 6.4,
        "tan_mg_l": 1.2,
        "nh3_mg_l": 0.02,
        "temp_c": 23.6,
        "ph": 7.5,
        "nitrate_mg_l": 20.0,
        "feeding_activity_idx": 0.80,
        "sensor_quality_flag": False,
    }
    status = evaluate_pond_status(row, lang="he")
    decision = recommend_feeding_and_recirculation(row, lang="he")

    joined_alerts = " ".join(status["alerts"])
    assert "\u206624–30°C\u2069" in joined_alerts
    assert "\u206623.6°C\u2069" in joined_alerts
    assert "\u20661.20 mg/L\u2069" in joined_alerts
    assert "\u206650%\u2069" in decision["feed_reason"]
    assert "\u2066+20%\u2069" in decision["recirc_reason"]
