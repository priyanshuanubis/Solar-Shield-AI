"""Cleaning and feature engineering for energetic electron flux forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from solarshield_ai.data import SAMPLE_REQUIRED_COLUMNS, numeric_columns

HORIZON_TIMEDELTAS = {
    "30-45 min": pd.Timedelta(minutes=45),
    "6 hours": pd.Timedelta(hours=6),
    "12 hours": pd.Timedelta(hours=12),
}

HORIZON_STEPS = {
    "30-45 min": 9,
    "6 hours": 72,
    "12 hours": 144,
}


def horizon_steps_for_freq(freq: str = "5min") -> dict[str, int]:
    """Compute forecast horizon step counts matching the resampling cadence."""

    step_delta = pd.Timedelta(freq)
    if step_delta <= pd.Timedelta(0):
        raise ValueError(f"Resampling frequency must be positive, got {freq!r}.")
    return {
        horizon: max(1, round(target_delta / step_delta))
        for horizon, target_delta in HORIZON_TIMEDELTAS.items()
    }


def clean_space_weather_data(
    frame: pd.DataFrame,
    freq: str = "5min",
    selected_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Normalize cadence, repair missing values, and keep selected numeric signal columns."""

    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Input dataframe must use a DatetimeIndex.")

    if selected_columns is None:
        selected_columns = SAMPLE_REQUIRED_COLUMNS if set(SAMPLE_REQUIRED_COLUMNS).issubset(frame.columns) else numeric_columns(frame)
    missing_columns = [column for column in selected_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    if not selected_columns:
        raise ValueError("At least one numeric column is required for preprocessing.")

    cleaned = frame.sort_index()[selected_columns]
    cleaned = cleaned.resample(freq).median(numeric_only=True)
    cleaned = cleaned.interpolate(method="time", limit_direction="both")
    cleaned = cleaned.ffill().bfill()
    return cleaned.dropna(axis=1, how="all")


def build_features(frame: pd.DataFrame, target_column: str = "electron_flux") -> pd.DataFrame:
    """Create lag, rolling, and plasma-coupling features for forecasting models."""

    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is not available in the cleaned data.")

    featured = frame.copy()
    source_columns = list(frame.columns)
    engineered: dict[str, pd.Series] = {}
    for column in source_columns:
        series = featured[column]
        for lag in (1, 3, 6, 12):
            engineered[f"{column}_lag_{lag}"] = series.shift(lag)
        for diff_step in (1, 6, 12):
            engineered[f"{column}_diff_{diff_step}"] = series.diff(diff_step)
        for window in (3, 12, 36):
            engineered[f"{column}_roll_mean_{window}"] = series.rolling(window).mean()
            engineered[f"{column}_roll_std_{window}"] = series.rolling(window).std()
        engineered[f"{column}_ewm_12"] = series.ewm(span=12, adjust=False).mean()
        engineered[f"{column}_ewm_36"] = series.ewm(span=36, adjust=False).mean()

    if isinstance(featured.index, pd.DatetimeIndex):
        hour_of_day = featured.index.hour + featured.index.minute / 60.0
        angle = 2.0 * np.pi * hour_of_day / 24.0
        engineered["hour_sin"] = pd.Series(np.sin(angle), index=featured.index)
        engineered["hour_cos"] = pd.Series(np.cos(angle), index=featured.index)

    featured = pd.concat([featured, pd.DataFrame(engineered, index=featured.index)], axis=1)

    if {"imf_bz", "solar_wind_speed"}.issubset(featured.columns):
        featured["southward_imf"] = featured["imf_bz"].clip(upper=0).abs()
        featured["solar_wind_coupling"] = featured["southward_imf"] * featured["solar_wind_speed"]
    if {"proton_density", "solar_wind_speed"}.issubset(featured.columns):
        featured["density_pressure_proxy"] = featured["proton_density"] * featured["solar_wind_speed"] ** 2
    _add_vector_magnitude(
        featured,
        ["U_eGSE_0", "U_eGSE_1", "U_eGSE_2"],
        "wind_speed_magnitude",
    )
    _add_vector_magnitude(
        featured,
        ["electron_velocity_gse_x", "electron_velocity_gse_y", "electron_velocity_gse_z"],
        "wind_speed_magnitude",
    )
    _add_vector_magnitude(
        featured,
        ["P_eGSE_0", "P_eGSE_1", "P_eGSE_2"],
        "pressure_vector_magnitude",
    )
    _add_vector_magnitude(
        featured,
        ["electron_pressure_gse_x", "electron_pressure_gse_y", "electron_pressure_gse_z"],
        "pressure_vector_magnitude",
    )
    if "wind_speed_magnitude" in featured.columns:
        density_col = "N_elec" if "N_elec" in featured.columns else ("electron_density" if "electron_density" in featured.columns else None)
        if density_col is not None:
            featured["electron_dynamic_pressure_proxy"] = featured[density_col] * featured["wind_speed_magnitude"] ** 2

    return featured.dropna()


def build_supervised_dataset(featured: pd.DataFrame, horizon_steps: int, target_column: str = "electron_flux") -> tuple[pd.DataFrame, pd.Series]:
    """Create X/y data where y is the future value of the selected target column."""

    if horizon_steps <= 0:
        raise ValueError("horizon_steps must be positive.")
    if target_column not in featured.columns:
        raise ValueError(f"Target column {target_column!r} is not available in the feature table.")
    dataset = featured.copy()
    dataset["forecast_target"] = dataset[target_column].shift(-horizon_steps)
    dataset = dataset.dropna()
    x = dataset.drop(columns=["forecast_target"])
    y = dataset["forecast_target"]
    return x, y


def _add_vector_magnitude(frame: pd.DataFrame, components: list[str], output_column: str) -> None:
    if set(components).issubset(frame.columns) and output_column not in frame.columns:
        frame[output_column] = sum(frame[component] ** 2 for component in components) ** 0.5
