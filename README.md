# SolarShield AI

SolarShield AI is a Python and Streamlit application for forecasting energetic electron and solar-wind plasma variables from NASA CDAWeb CDF downloads and CSV datasets. It implements an end-to-end space-weather forecasting pipeline: CDF/CSV ingestion, cadence-aware cleaning, plasma & temporal feature engineering, residual-based multi-horizon forecasting, validation metrics, and an interactive Plotly dashboard.

## Features

- **Local `combined/` CDF folder & multi-file upload:** Reads all CDAWeb `.cdf` files in `combined/` (including daily Wind SWE H5 files such as `wi_h5_swe_20250227_v01.cdf`) or uploaded `.csv`/`.cdf` files and merges them into one timestamp-indexed dataset.
- **Full Wind SWE schema support:** Flattens vector/tensor CDAWeb variables (such as `U_eGSE_0..2`, `UceGSE_0..2`, and the 6-component pressure tensor `P_eGSE_0..5`) and maps Wind SWE fields (`N_elec`, `NcElec`, `T_elec`, `TcElec`, `W_elec`, `WcElec`, `Te_pal`, `Te_per`, `TecPal`, `TecPer`, `Te_ani`, `TecAni`, `Gyrtrp`) to readable model-facing names.
- **Cadence-aware cleaning & horizons:** Resamples to `5min`, `10min`, or `15min`, masks common CDF fill sentinels (`±1e30`, `±1e31`), and automatically scales forecast step counts for **30–45 min**, **6 hours**, and **12 hours** to match the selected cadence.
- **Feature engineering:** Builds lag (`1, 3, 6, 12`), difference (`1, 6, 12`), rolling mean/std (`3, 12, 36`), exponential moving average (`12, 36`), cyclical time-of-day (`hour_sin`, `hour_cos`), vector magnitude, and plasma-coupling features.
- **Residual forecasting models:** Supports **Gradient Boosting** (`HistGradientBoostingRegressor`), **Random Forest**, and **XGBoost** wrapped with residual (delta) forecasting (`target[t + horizon] - target[t]`) so predictions remain anchored across solar-wind regime shifts.
- **Built-in sample demo & graceful fallbacks:** Includes a deterministic GOES/Wind-like sample dataset and surfaces clear UI messages if `combined/` is missing or a dataset is too short for a horizon.

## Quick start

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
PYTHONPATH=src streamlit run app.py
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
streamlit run app.py
```

## Using CDAWeb CDF files

1. Download daily CDF files from NASA CDAWeb / SPDF (for example Wind SWE `wi_h5_swe_YYYYMMDD_v01.cdf`).
2. Place the `.cdf` files into a folder named `combined/` at the repository root (or enter a custom folder path in the sidebar). Note: `combined/*.cdf` is git-ignored so large raw data files are not committed.
3. Start the app with **Input mode** set to **Local combined folder** (or switch to **Sample demo data** / **Upload files**).
4. Choose the forecast target (such as `electron_density` or any numeric CDAWeb variable) and input fields in the sidebar.

## CSV input schema

CSV uploads must include a timestamp column named `timestamp`, `time`, `datetime`, or `date`, plus any numeric columns to forecast from. The built-in sample dataset uses:

- `electron_flux`
- `solar_wind_speed`
- `proton_density`
- `imf_bz`

## Running tests

```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
```

## Project layout

```text
app.py                                 Streamlit dashboard
src/solarshield_ai/data.py             CSV/CDF/folder readers and sample data generation
src/solarshield_ai/pipeline.py         CDF read, extract, rename, and merge pipeline
src/solarshield_ai/preprocessing.py    Cleaning, cadence-aware horizons, and feature engineering
src/solarshield_ai/modeling.py         Residual forecast models, training, and evaluation
src/solarshield_ai/visualization.py    Plotly charts
tests/test_pipeline.py                 Unit tests for the forecasting pipeline
docs/development-document.md           Project architecture and problem statement
```
