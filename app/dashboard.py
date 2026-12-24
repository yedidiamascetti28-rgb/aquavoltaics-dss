"""Interactive Streamlit Control Center for AquaVoltaics Multi-Loop RAS DSS."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure `src/` is importable when running `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aquavoltaics.config import PondConfig, WaterQualityThresholds
from aquavoltaics.controllers import (
    evaluate_pond_status,
    recommend_feeding_and_recirculation,
)
from aquavoltaics.features import create_early_warning_targets, engineer_features
from aquavoltaics.models import train_anomaly_detector, train_early_warning_model
from aquavoltaics.simulator import simulate_multiloop_pond

st.set_page_config(
    page_title="AquaVoltaics DSS — Multi-Loop RAS Control Center",
    page_icon="🐟",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def run_pipeline(
    days: int,
    shading_pct: float,
    salinity_ppt: float,
    mullet_kg: float,
    prawn_kg: float,
    inject_events: bool,
):
    cfg = PondConfig(
        shading_pct=shading_pct,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
    )
    raw = simulate_multiloop_pond(days=days, config=cfg, inject_events=inject_events, seed=42)
    feat = engineer_features(raw)
    labeled = create_early_warning_targets(feat, horizon_hours=6)

    anomaly_res = train_anomaly_detector(raw)
    ew_res = train_early_warning_model(labeled, target_col="target_hypoxia_6h")

    # Baseline unshaded comparison (same seed, 0% shading)
    unshaded_cfg = PondConfig(
        shading_pct=0.0,
        salinity_ppt=salinity_ppt,
        mullet_biomass_kg=mullet_kg,
        prawn_biomass_kg=prawn_kg,
    )
    unshaded_raw = simulate_multiloop_pond(
        days=days, config=unshaded_cfg, inject_events=False, seed=42
    )
    unshaded_feat = engineer_features(unshaded_raw)

    return cfg, raw, feat, labeled, anomaly_res, ew_res, unshaded_feat


# Sidebar Controls
st.sidebar.title("☀️ AquaVoltaics Controls")
st.sidebar.caption("Synthetic Solar-Covered Multi-Loop RAS Simulator")

days = st.sidebar.slider("Simulation Horizon (days)", 30, 120, 90, step=15)
shading_pct = st.sidebar.slider("Solar Panel Shading (%)", 0, 90, 75, step=5)
salinity_ppt = st.sidebar.slider("Water Salinity (ppt)", 0.5, 15.0, 2.5, step=0.5)
mullet_kg = st.sidebar.slider("Mullet Biomass (kg)", 500, 5000, 2500, step=250)
prawn_kg = st.sidebar.slider("Macrobrachium Biomass (kg)", 50, 1000, 350, step=50)
inject_events = st.sidebar.checkbox("Inject Stress & Sensor Fault Events", value=True)

cfg, raw, feat, labeled, anomaly_res, ew_res, unshaded_feat = run_pipeline(
    days, shading_pct, salinity_ppt, float(mullet_kg), float(prawn_kg), inject_events
)
thresholds = WaterQualityThresholds()

# Header
st.title("🐟 AquaVoltaics — Multi-Loop RAS Decision Support System")
st.markdown(
    "Real-time monitoring, biological control, and ML early warning for **solar-covered, zero-discharge "
    "mullet & *Macrobrachium rosenbergii* polyculture** *(100% synthetic telemetry based on public water-chemistry models)*."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎛️ Live Control Center",
        "☀️ Solar Shading Impact",
        "🤖 AI Early Warning & Anomalies",
        "🧪 Multi-Loop Nitrogen Cycle",
    ]
)

# ---------------- TAB 1: LIVE CONTROL CENTER ----------------
with tab1:
    test_preds = ew_res["test_predictions"]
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

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dissolved Oxygen", f"{current_row['do_mg_l']:.2f} mg/L", f"{current_row['do_pct_sat']:.0f}% sat")
    c2.metric("Water Temperature", f"{current_row['temp_c']:.1f} °C", f"Shade: {shading_pct}%")
    c3.metric("TAN (KPI < 1.5)", f"{current_row['tan_mg_l']:.2f} mg/L", f"NH3: {current_row['nh3_mg_l']:.3f}")
    c4.metric("6h Hypoxia Risk (AI)", f"{current_risk * 100:.1f}%", status["severity"])
    c5.metric(
        "Recommended Feed",
        f"{decision['recommended_daily_feed_kg']:.1f} kg/d",
        f"{decision['feed_multiplier_pct']}% of base",
    )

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
        fig.add_trace(
            go.Scatter(x=window_df["timestamp"], y=window_df["do_mg_l"], name="DO (mg/L)", line=dict(color="#1f77b4", width=2.5)),
            row=1, col=1, secondary_y=False,
        )
        fig.add_hline(y=thresholds.do_critical_mg_l, line_dash="dash", line_color="red", row=1, col=1)
        fig.add_trace(
            go.Scatter(x=window_df["timestamp"], y=window_df["temp_c"], name="Temp (°C)", line=dict(color="#ff7f0e", width=1.8, dash="dot")),
            row=1, col=1, secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(x=window_df["timestamp"], y=window_df["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#2ca02c", width=2.2)),
            row=2, col=1,
        )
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
        st.info(
            f"**{decision['recommended_daily_feed_kg']} kg/day** "
            f"({decision['feed_multiplier_pct']}% of {decision['baseline_daily_feed_kg']} kg baseline)\n\n"
            f"{decision['feed_reason']}"
        )

        st.markdown("**Multi-Loop Recirculation Controller**")
        st.info(
            f"**{decision['recommended_recirc_m3_hr']} m³/hr** "
            f"({decision['recirc_multiplier_pct']}% nominal)\n\n"
            f"{decision['recirc_reason']}"
        )

# ---------------- TAB 2: SOLAR SHADING IMPACT ----------------
with tab2:
    st.subheader(f"Solar-Covered ({shading_pct}% Shade) vs. Unshaded Open Pond (0% Shade)")
    sample_n = min(14 * 24, len(feat))
    shaded_sample = feat.iloc[:sample_n]
    unshaded_sample = unshaded_feat.iloc[:sample_n]

    peak_temp_drop = unshaded_sample["temp_c"].max() - shaded_sample["temp_c"].max()
    ph_swing_reduction = (1.0 - shaded_sample["ph"].std() / max(unshaded_sample["ph"].std(), 1e-6)) * 100
    nh3_peak_reduction = (1.0 - shaded_sample["nh3_mg_l"].max() / max(unshaded_sample["nh3_mg_l"].max(), 1e-6)) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Peak Water Cooling", f"-{peak_temp_drop:.1f} °C", "vs. Open Pond")
    m2.metric("Algae pH Swing Reduction", f"{ph_swing_reduction:.0f}%", "Suppressed Blooms")
    m3.metric("Peak Toxic NH3 Reduction", f"{nh3_peak_reduction:.0f}%", "Lower Temp + Stable pH")

    fig_shade = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Water Temperature (°C): Shaded vs. Open Pond", "Toxic Unionized Ammonia NH3 (mg/L): Shaded vs. Open Pond"),
    )
    fig_shade.add_trace(
        go.Scatter(x=unshaded_sample["timestamp"], y=unshaded_sample["temp_c"], name="Open Pond (0% Shade)", line=dict(color="#d62728", dash="dot")),
        row=1, col=1,
    )
    fig_shade.add_trace(
        go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["temp_c"], name=f"Solar-Covered ({shading_pct}% Shade)", line=dict(color="#1f77b4", width=2.5)),
        row=1, col=1,
    )
    fig_shade.add_trace(
        go.Scatter(x=unshaded_sample["timestamp"], y=unshaded_sample["nh3_mg_l"], name="Open Pond NH3", line=dict(color="#ff7f0e", dash="dot")),
        row=2, col=1,
    )
    fig_shade.add_trace(
        go.Scatter(x=shaded_sample["timestamp"], y=shaded_sample["nh3_mg_l"], name="Solar-Covered NH3", line=dict(color="#2ca02c", width=2.5)),
        row=2, col=1,
    )
    fig_shade.add_hline(y=thresholds.nh3_critical_mg_l, line_dash="dash", line_color="red", row=2, col=1)
    fig_shade.update_layout(height=500, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_shade, use_container_width=True)

# ---------------- TAB 3: AI EARLY WARNING & ANOMALIES ----------------
with tab3:
    st.subheader("Leakage-Free Time-Series ML Evaluation (Chronological Holdout)")
    em = ew_res["metrics"]
    am = anomaly_res["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Hypoxia 6h PR-AUC", f"{em['holdout_pr_auc']:.3f}", f"CV mean: {em['cv_pr_auc_mean']:.3f}")
    k2.metric("Hypoxia 6h Recall", f"{em['holdout_recall'] * 100:.1f}%", f"Precision: {em['holdout_precision'] * 100:.1f}%")
    k3.metric("Hypoxia 6h ROC-AUC", f"{em['holdout_roc_auc']:.3f}")
    k4.metric("Sensor Fault Recall (IsoForest)", f"{am.get('test_recall', 0) * 100:.1f}%", f"Flagged: {am.get('flagged_pct', 0):.1f}%")

    tp = ew_res["test_predictions"]
    fig_ml = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Actual DO (mg/L) on Unseen Holdout Period", "Predicted 6-Hour Hypoxia Risk Probability"),
    )
    fig_ml.add_trace(
        go.Scatter(x=tp["timestamp"], y=tp["do_mg_l"], name="Actual DO (mg/L)", line=dict(color="#1f77b4")),
        row=1, col=1,
    )
    fig_ml.add_hline(y=4.3, line_dash="dash", line_color="red", row=1, col=1)
    fig_ml.add_trace(
        go.Scatter(
            x=tp["timestamp"],
            y=tp["predicted_risk_prob"],
            name="6h Hypoxia Risk",
            fill="tozeroy",
            line=dict(color="#d62728"),
        ),
        row=2, col=1,
    )
    fig_ml.add_hline(y=0.5, line_dash="dot", line_color="orange", row=2, col=1)
    fig_ml.update_layout(height=460, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_ml, use_container_width=True)

    st.subheader("Top Predictive Features (Permutation Importance)")
    top_imp = ew_res["feature_importances"].head(10).iloc[::-1]
    fig_imp = go.Figure(
        go.Bar(x=top_imp["importance"], y=top_imp["feature"], orientation="h", marker_color="#1f77b4")
    )
    fig_imp.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20), xaxis_title="PR-AUC Drop when Permuted")
    st.plotly_chart(fig_imp, use_container_width=True)

# ---------------- TAB 4: MULTI-LOOP NITROGEN CYCLE ----------------
with tab4:
    st.subheader("Multi-Loop Biological Filtration: TAN → NO3 & Toxic NH3")
    fig_n = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("TAN (mg/L) & Nitrate NO3 (mg/L)", "Biofilter Health Ratio (NO3 / TAN)"),
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    )
    fig_n.add_trace(
        go.Scatter(x=feat["timestamp"], y=feat["tan_mg_l"], name="TAN (mg/L)", line=dict(color="#d62728")),
        row=1, col=1, secondary_y=False,
    )
    fig_n.add_hline(y=thresholds.tan_critical_mg_l, line_dash="dash", line_color="red", row=1, col=1)
    fig_n.add_trace(
        go.Scatter(x=feat["timestamp"], y=feat["nitrate_mg_l"], name="Nitrate NO3 (mg/L)", line=dict(color="#2ca02c")),
        row=1, col=1, secondary_y=True,
    )
    fig_n.add_trace(
        go.Scatter(x=feat["timestamp"], y=feat["no3_to_tan_ratio"], name="NO3 / TAN Ratio", line=dict(color="#9467bd")),
        row=2, col=1,
    )
    fig_n.update_layout(height=480, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_n, use_container_width=True)
