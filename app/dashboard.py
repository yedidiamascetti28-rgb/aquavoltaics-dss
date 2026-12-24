"""Interactive Streamlit Control Center for AquaVoltaics Hybrid Multi-Loop RAS DSS."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aquavoltaics.climate_solar import estimate_solar_pv_power_kw, fetch_open_meteo_hourly
from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)
from aquavoltaics.features import create_early_warning_targets, engineer_features
from aquavoltaics.models import train_anomaly_detector, train_early_warning_model
from aquavoltaics.real_data_loader import inject_stress_test_event, load_real_pond_csv
from aquavoltaics.simulator import simulate_multiloop_pond

st.set_page_config(
    page_title="AquaVoltaics DSS — Hybrid Multi-Loop RAS Control Center",
    page_icon="🐟",
    layout="wide",
)


@st.cache_data(show_spinner=False, ttl=3600)
def load_arava_weather(past_days: int):
    return fetch_open_meteo_hourly(past_days=past_days, forecast_days=3)


@st.cache_data(show_spinner=False)
def run_simulated_pipeline(
    days: int,
    shading_pct: float,
    salinity_ppt: float,
    mullet_kg: float,
    prawn_kg: float,
    inject_events: bool,
    use_real_weather: bool,
):
    cfg = PondConfig(
        shading_pct=shading_pct,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
    )
    weather_df = load_arava_weather(min(days, 90)) if use_real_weather else None
    weather_source = (
        "Live Open-Meteo Arava Climate (30.77°N, 35.24°E)"
        if weather_df is not None
        else "Synthetic Arava Summer Profile (Offline Fallback)"
    )

    raw = simulate_multiloop_pond(
        days=days, config=cfg, inject_events=inject_events, seed=42, external_weather=weather_df
    )
    feat = engineer_features(raw)
    labeled = create_early_warning_targets(feat, horizon_hours=6)

    anomaly_res = train_anomaly_detector(raw)
    ew_hypoxia = train_early_warning_model(labeled, target_col="target_hypoxia_6h")
    ew_tan = train_early_warning_model(labeled, target_col="target_tan_breach_6h")

    unshaded_cfg = PondConfig(
        shading_pct=0.0,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
    )
    unshaded_raw = simulate_multiloop_pond(
        days=days, config=unshaded_cfg, inject_events=False, seed=42, external_weather=weather_df
    )
    unshaded_feat = engineer_features(unshaded_raw)

    return cfg, raw, feat, labeled, anomaly_res, ew_hypoxia, ew_tan, unshaded_feat, weather_source


# Sidebar Controls
st.sidebar.title("☀️ AquaVoltaics Controls")
mode = st.sidebar.radio(
    "Data Mode (Hybrid Architecture)",
    [
        "Hybrid: Real Arava Solar (Open-Meteo) + Multi-Loop Sim",
        "Real Pond CSV Upload (Kaggle / Field) + Stress-Test",
        "Offline Synthetic Multi-Loop Simulator",
    ],
)

shading_pct = st.sidebar.slider("Solar Panel Shading (%)", 0, 90, 75, step=5)
salinity_ppt = st.sidebar.slider("Water Salinity (ppt)", 0.5, 15.0, 2.5, step=0.5)
mullet_kg = st.sidebar.slider("Mullet Biomass (kg)", 500, 5000, 2500, step=250)
prawn_kg = st.sidebar.slider("Macrobrachium Biomass (kg)", 50, 1000, 350, step=50)

thresholds = WaterQualityThresholds()

if mode == "Real Pond CSV Upload (Kaggle / Field) + Stress-Test":
    uploaded = st.sidebar.file_uploader(
        "Upload Pond Sensor CSV (Kaggle Aquaponics / AquaSustain / Field Log)", type=["csv"]
    )
    stress_choice = st.sidebar.selectbox(
        "Optional Stress-Test Injection on Real Data",
        ["None", "night_hypoxia", "biofilter_failure", "sensor_spike"],
    )
    st.title("🐟 AquaVoltaics — Real Pond CSV Analyzer & Stress-Tester")
    if uploaded is None:
        st.info(
            "Upload any CSV containing pond sensor columns (e.g., `temperature`, `dissolved_oxygen`, "
            "`ph`, `ammonia`, `nitrate` from Kaggle's *Sensor Based Aquaponics Fish Pond Datasets* or field logs) "
            "to run causal cleaning, Emerson NH₃ toxicity calculation, biological control decisions, and stress-testing."
        )
        st.stop()

    cfg = PondConfig(
        shading_pct=shading_pct,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=float(mullet_kg),
        prawn_biomass_kg=float(prawn_kg),
    )
    raw = load_real_pond_csv(uploaded, default_salinity_ppt=salinity_ppt, shading_pct=shading_pct)
    if stress_choice != "None":
        raw = inject_stress_test_event(raw, scenario=stress_choice)
    feat = engineer_features(raw)

    latest = feat.iloc[-1]
    status = evaluate_pond_status(latest, thresholds)
    decision = recommend_feeding_and_recirculation(latest, cfg, thresholds)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest DO", f"{latest['do_mg_l']:.2f} mg/L", f"{latest['do_pct_sat']:.0f}% sat")
    c2.metric("Latest Temp", f"{latest['temp_c']:.1f} °C")
    c3.metric("Latest TAN", f"{latest['tan_mg_l']:.2f} mg/L", f"NH3: {latest['nh3_mg_l']:.3f}")
    c4.metric("Recommended Feed", f"{decision['recommended_daily_feed_kg']:.1f} kg/d", status["severity"])

    st.subheader("Uploaded Telemetry + Causal Cleaning & NH₃ Toxicity")
    fig_csv = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("DO (mg/L) & TAN (mg/L)", "Computed Toxic NH3 (mg/L)"))
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["do_mg_l"], name="DO (mg/L)"), row=1, col=1)
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)"), row=1, col=1)
    fig_csv.add_trace(go.Scatter(x=feat["timestamp"], y=feat["nh3_mg_l"], name="Toxic NH3 (mg/L)", line=dict(color="red")), row=2, col=1)
    fig_csv.add_hline(y=thresholds.nh3_critical_mg_l, line_dash="dash", line_color="red", row=2, col=1)
    fig_csv.update_layout(height=480)
    st.plotly_chart(fig_csv, use_container_width=True)
    st.stop()

# Hybrid or Offline Simulator Flow
days = st.sidebar.slider("Simulation Horizon (days)", 30, 90, 60, step=15)
inject_events = st.sidebar.checkbox("Inject Stress & Sensor Fault Events", value=True)
use_real_weather = mode.startswith("Hybrid:")

cfg, raw, feat, labeled, anomaly_res, ew_hypoxia, ew_tan, unshaded_feat, weather_source = run_simulated_pipeline(
    days, shading_pct, salinity_ppt, float(mullet_kg), float(prawn_kg), inject_events, use_real_weather
)

st.title("🐟 AquaVoltaics — Hybrid Multi-Loop RAS Decision Support System")
st.caption(f"Weather & Solar Source: **{weather_source}** | Water Chemistry: Benson & Krause (1984) + Emerson (1975)")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎛️ Live Control Center",
        "☀️ Solar Shading & PV Yield",
        "🤖 AI Early Warning (DO & TAN)",
        "🧪 Multi-Loop Nitrogen Cycle",
    ]
)

with tab1:
    test_preds = ew_hypoxia["test_predictions"]
    merged_tail = feat.merge(
        test_preds[["timestamp", "predicted_risk_prob"]], on="timestamp", how="inner"
    )
    hour_idx = st.slider(
        "Inspect Operating Hour (Chronological Holdout Window)",
        0,
        len(merged_tail) - 1,
        len(merged_tail) - 1,
    )
    current_row = merged_tail.iloc[hour_idx]
    current_risk = float(current_row["predicted_risk_prob"])

    status = evaluate_pond_status(current_row, thresholds)
    decision = recommend_feeding_and_recirculation(
        current_row, cfg, thresholds, hypoxia_prob_6h=current_risk
    )
    avg_daily_kwh = float(feat["pv_power_kw"].sum() / max(len(feat) / 24.0, 1.0))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dissolved Oxygen", f"{current_row['do_mg_l']:.2f} mg/L", f"{current_row['do_pct_sat']:.0f}% sat")
    c2.metric("Water Temperature", f"{current_row['temp_c']:.1f} °C", f"Shade: {shading_pct}%")
    c3.metric("TAN (KPI < 1.5)", f"{current_row['tan_mg_l']:.2f} mg/L", f"NH3: {current_row['nh3_mg_l']:.3f}")
    c4.metric("6h Hypoxia Risk (AI)", f"{current_risk * 100:.1f}%", status["severity"])
    c5.metric("Solar PV Yield", f"{avg_daily_kwh:.0f} kWh/d", f"Now: {current_row['pv_power_kw']:.1f} kW")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        window_start = max(0, hour_idx - 72)
        window_df = merged_tail.iloc[window_start : hour_idx + 1]
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("Dissolved Oxygen (mg/L) & Temperature (°C)", "TAN (mg/L) vs. 1.5 mg/L KPI"),
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        )
        fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["do_mg_l"], name="DO (mg/L)", line=dict(color="#1f77b4", width=2.5)), row=1, col=1, secondary_y=False)
        fig.add_hline(y=thresholds.do_critical_mg_l, line_dash="dash", line_color="red", row=1, col=1)
        fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["temp_c"], name="Temp (°C)", line=dict(color="#ff7f0e", width=1.8, dash="dot")), row=1, col=1, secondary_y=True)
        fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#2ca02c", width=2.2)), row=2, col=1)
        fig.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="red", row=2, col=1)
        fig.update_layout(height=460, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Biological Control Decisions")
        if status["severity"] == "CRITICAL":
            st.error(f"**Status: {status['severity']}**")
        elif status["severity"] == "WARNING":
            st.warning(f"**Status: {status['severity']}**")
        else:
            st.success(f"**Status: {status['severity']}**")
        for alert in status["alerts"]:
            st.write(f"- {alert}")
        st.markdown("**Feeding Controller**")
        st.info(f"**{decision['recommended_daily_feed_kg']} kg/day** ({decision['feed_multiplier_pct']}%)\n\n{decision['feed_reason']}")
        st.markdown("**Multi-Loop Recirculation Controller**")
        st.info(f"**{decision['recommended_recirc_m3_hr']} m³/hr** ({decision['recirc_multiplier_pct']}%)\n\n{decision['recirc_reason']}")

with tab2:
    st.subheader(f"Solar-Covered ({shading_pct}% Shade) vs. Open Pond (0% Shade) + Clean PV Output")
    sample_n = min(14 * 24, len(feat))
    shaded_sample = feat.iloc[:sample_n]
    unshaded_sample = unshaded_feat.iloc[:sample_n]

    peak_temp_drop = unshaded_sample["temp_c"].max() - shaded_sample["temp_c"].max()
    ph_swing_reduction = (1.0 - shaded_sample["ph"].std() / max(unshaded_sample["ph"].std(), 1e-6)) * 100
    avg_daily_kwh = float(shaded_sample["pv_power_kw"].sum() / max(len(shaded_sample) / 24.0, 1.0))

    m1, m2, m3 = st.columns(3)
    m1.metric("Peak Water Cooling", f"-{peak_temp_drop:.1f} °C", "vs. Open Pond")
    m2.metric("Algae pH Swing Reduction", f"{ph_swing_reduction:.0f}%", "Suppressed Blooms")
    m3.metric("Estimated Solar PV Yield", f"{avg_daily_kwh:.0f} kWh/day", f"Peak {shaded_sample['pv_power_kw'].max():.1f} kW")

    fig_shade = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Water Temperature (°C): Shaded vs. Open Pond", "Hourly Solar PV Power Generation (kW)"),
    )
    fig_shade.add_trace(go.Scatter(x=unshaded_sample["timestamp"], y=unshaded_sample["temp_c"], name="Open Pond (0% Shade)", line=dict(color="#d62728", dash="dot")), row=1, col=1)
    fig_shade.add_trace(go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["temp_c"], name=f"Solar-Covered ({shading_pct}% Shade)", line=dict(color="#1f77b4", width=2.5)), row=1, col=1)
    fig_shade.add_trace(go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["pv_power_kw"], name="PV Output (kW)", fill="tozeroy", line=dict(color="#f59e0b")), row=2, col=1)
    fig_shade.update_layout(height=500, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_shade, use_container_width=True)

with tab3:
    st.subheader("Leakage-Free Time-Series ML Evaluation (Chronological Holdout)")
    em = ew_hypoxia["metrics"]
    tm = ew_tan["metrics"]
    am = anomaly_res["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Hypoxia 6h PR-AUC", f"{em['holdout_pr_auc']:.3f}", f"Recall: {em['holdout_recall']*100:.0f}%")
    k2.metric("Hypoxia 6h ROC-AUC", f"{em['holdout_roc_auc']:.3f}", f"Precision: {em['holdout_precision']*100:.0f}%")
    k3.metric("TAN >= 1.5 (6h) PR-AUC", f"{tm['holdout_pr_auc']:.3f}", f"Recall: {tm['holdout_recall']*100:.0f}%")
    k4.metric("Sensor Fault IsoForest", f"{am.get('test_recall', 0)*100:.0f}% Recall", f"Flagged: {am.get('flagged_pct', 0):.1f}%")

    tp = ew_hypoxia["test_predictions"]
    fig_ml = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Actual DO (mg/L) on Unseen Holdout Period", "Predicted 6-Hour Hypoxia Risk Probability"),
    )
    fig_ml.add_trace(go.Scatter(x=tp["timestamp"], y=tp["do_mg_l"], name="Actual DO (mg/L)", line=dict(color="#1f77b4")), row=1, col=1)
    fig_ml.add_hline(y=4.3, line_dash="dash", line_color="red", row=1, col=1)
    fig_ml.add_trace(go.Scatter(x=tp["timestamp"], y=tp["predicted_risk_prob"], name="6h Hypoxia Risk", fill="tozeroy", line=dict(color="#d62728")), row=2, col=1)
    fig_ml.update_layout(height=450, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_ml, use_container_width=True)

with tab4:
    st.subheader("Multi-Loop Biological Filtration: TAN → NO3 & Toxic NH3")
    fig_n = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("TAN (mg/L) & Nitrate NO3 (mg/L)", "Biofilter Health Ratio (NO3 / TAN)"),
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    )
    fig_n.add_trace(go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#d62728")), row=1, col=1, secondary_y=False)
    fig_n.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="red", row=1, col=1)
    fig_n.add_trace(go.Scatter(x=feat["timestamp"], y=feat["nitrate_mg_l"], name="Nitrate NO3 (mg/L)", line=dict(color="#2ca02c")), row=1, col=1, secondary_y=True)
    fig_n.add_trace(go.Scatter(x=feat["timestamp"], y=feat["no3_to_tan_ratio"], name="NO3 / TAN Ratio", line=dict(color="#9467bd")), row=2, col=1)
    fig_n.update_layout(height=480, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_n, use_container_width=True)
