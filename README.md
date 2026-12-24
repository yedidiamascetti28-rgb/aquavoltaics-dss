# AquaVoltaics DSS — Solar-Covered Multi-Loop RAS Decision Support System

A modular Python data-science and decision-support system for **solar-covered, zero-discharge Multi-Loop Recirculating Aquaculture Systems (RAS) & Aquaponics** — modeled around desert polyculture of grey mullet (*Mugil cephalus*) and freshwater prawns (*Macrobrachium rosenbergii*).

> **Note:** All telemetry datasets in this repository are **100% synthetic**, generated from published physical-chemical aquaculture equations (Benson & Krause, 1984; Emerson et al., 1975) for open-source portfolio, research, and educational demonstration.

## System Architecture

1. **Physical-Chemical Water Quality Engine (`src/aquavoltaics/water_chemistry.py`)**
   - Dissolved oxygen saturation as a function of temperature and salinity (Benson & Krause, 1984).
   - Toxic unionized ammonia ($\text{NH}_3\text{-N}$) equilibrium from TAN, temperature, pH, and salinity (Emerson et al., 1975 with ionic-strength correction).
   - Salinity-to-EC conversion.
2. **Solar-Covered Multi-Loop Pond Simulator (`src/aquavoltaics/simulator.py`)**
   - Generates realistic hourly sensor streams (`temp_c`, `do_mg_l`, `ph`, `salinity_ppt`, `ec_ms_cm`, `tan_mg_l`, `nitrate_mg_l`, `turbidity_ntu`, `solar_irradiance_w_m2`, and acoustic/visual `feeding_activity_idx`).
   - Models solar shading cooling (up to ~6–7 °C peak reduction) and algae-bloom suppression alongside Multi-Loop nitrogen dynamics (aerobic nitrification $\to$ anaerobic denitrification + aquaponic uptake).
   - Injects realistic fault regimes: nighttime hypoxia, biofilter efficiency drops (`TAN > 1.5 mg/L`), heatwaves, and sensor spikes/flatlines.
3. **Causal Data Pipeline & Feature Engineering (`src/aquavoltaics/features.py`)**
   - Strictly causal sensor cleaning (out-of-bounds spike rejection, flatline stuck-sensor detection, forward-fill only — zero future leakage).
   - Domain-specific time-series features: DO % saturation, $\text{NH}_3$ toxicity, `dDO/dt` slopes, `NO3/TAN` biofilter health ratio, rolling statistics, and cyclical time encodings.
4. **Biological Control Engine (`src/aquavoltaics/controllers.py`)**
   - Multi-tier alerting (`OK` / `INFO` / `WARNING` / `CRITICAL`) anchored to `TAN < 1.5 mg/L`, $\text{NH}_3$ toxicity, and DO safety thresholds.
   - Dynamic feeding ration optimizer (biomass, temperature, feeding activity, and AI risk throttling) and Multi-Loop recirculation flow controller.
5. **Leakage-Free Time-Series ML (`src/aquavoltaics/models.py`)**
   - Unsupervised `IsolationForest` for real-time sensor anomaly detection.
   - `HistGradientBoostingClassifier` evaluated with chronological `TimeSeriesSplit` and a strict 75/25 chronological holdout to forecast hypoxia risk 6 hours ahead.
6. **Interactive Control Center (`app/dashboard.py`)**
   - Streamlit + Plotly dashboard featuring live KPI cards, biological control recommendations, shaded vs. unshaded pond comparisons, ML risk timelines, and Multi-Loop nitrogen diagnostics.

## Quickstart

```bash
# 1. Activate virtual environment & install dependencies
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run automated unit tests
PYTHONPATH=src pytest -v

# 3. Launch the interactive dashboard in your browser
streamlit run app/dashboard.py
```

## Project Structure

```text
aquavoltaics-dss/
  README.md
  requirements.txt
  src/aquavoltaics/
    config.py
    water_chemistry.py
    simulator.py
    features.py
    controllers.py
    models.py
  app/
    dashboard.py
  tests/
    test_water_chemistry.py
    test_simulator.py
    test_controllers.py
```
