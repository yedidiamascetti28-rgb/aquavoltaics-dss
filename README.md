# AquaVoltaics DSS — Hybrid Solar-Covered Multi-Loop RAS Decision Support System

A modular Python data-science, simulation, and decision-support system for **solar-covered, zero-discharge Multi-Loop Recirculating Aquaculture Systems (RAS) & Aquaponics** — modeled around desert polyculture of grey mullet (*Mugil cephalus*) and freshwater prawns (*Macrobrachium rosenbergii*).

## Hybrid Architecture (Real Climate + Real Pond CSVs + Physics + ML)

1. **Real Desert Climate & Solar PV Layer (`src/aquavoltaics/climate_solar.py`)**
   - Integrates live hourly ambient temperature and shortwave solar irradiance from the **Open-Meteo API** (Arava desert coordinates, with automatic offline fallback).
   - Computes hourly and daily **Solar PV electrical yield (kW / kWh)** accounting for canopy shading ratio and thermal cell derating.
2. **Real Pond Sensor CSV Adapter & Stress-Tester (`src/aquavoltaics/real_data_loader.py`)**
   - Normalizes real aquaculture/aquaponics sensor CSVs (e.g., Kaggle *Sensor Based Aquaponics Fish Pond Datasets*, *AquaSustain-Bench*, or manual field logs).
   - Supports **Stress-Testing** by overlaying synthetic nighttime hypoxia, biofilter drop, or sensor spike events onto real pond telemetry to validate alerting reliability.
3. **Physical-Chemical Water Quality Engine (`src/aquavoltaics/water_chemistry.py`)**
   - Dissolved oxygen saturation as a function of temperature and salinity (Benson & Krause, 1984).
   - Toxic unionized ammonia ($\text{NH}_3\text{-N}$) equilibrium from TAN, temperature, pH, and salinity (Emerson et al., 1975 with ionic-strength correction).
4. **Causal Pipeline, Biological Controllers & Leakage-Free ML (`features.py`, `controllers.py`, `models.py`)**
   - Strictly causal sensor cleaning (spike & flatline detection + `ffill` only — zero future leakage).
   - Multi-tier alerting (`TAN < 1.5 mg/L` KPI, $\text{NH}_3$ toxicity, DO thresholds) driving automated **feeding** and **Multi-Loop recirculation** recommendations.
   - `IsolationForest` sensor anomaly detection + dual `HistGradientBoostingClassifier` early-warning models (6-hour **Hypoxia** & **TAN KPI breach**) evaluated via chronological `TimeSeriesSplit`.
5. **Interactive Control Center (`app/dashboard.py`)**
   - Streamlit + Plotly web application supporting Hybrid Live Arava Weather mode, Real CSV Upload + Stress-Testing mode, and Offline Simulator mode.

## Quickstart

```bash
source .venv/bin/activate
pip install -r requirements.txt

# Run automated unit tests (CI-verified)
PYTHONPATH=src pytest -v

# Launch the interactive dashboard
streamlit run app/dashboard.py
```

> **IP & Data Notice:** All built-in simulation parameters use published scientific equations and open weather APIs. No proprietary farm or commercial datasets are included.
