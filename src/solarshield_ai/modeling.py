"""Model training, forecasting, and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from importlib.util import find_spec

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from solarshield_ai.preprocessing import build_supervised_dataset, horizon_steps_for_freq

SUPPORTED_MODELS = ("Gradient Boosting", "Random Forest", "XGBoost")


class ResidualForecastModel:
    """Forecast target residuals relative to the current value so models stay anchored under regime shifts."""

    def __init__(self, base_model, target_column: str) -> None:
        self.base_model = base_model
        self.target_column = target_column

    def fit(self, x: pd.DataFrame, y: pd.Series) -> ResidualForecastModel:
        delta = y - x[self.target_column]
        self.base_model.fit(x, delta)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return x[self.target_column].to_numpy() + self.base_model.predict(x)


@dataclass
class ForecastResult:
    """Forecast output and metrics for one horizon."""

    horizon: str
    model_name: str
    prediction: float
    mae: float
    rmse: float
    r2: float
    actual: pd.Series
    predicted: pd.Series


def train_forecast_models(
    featured: pd.DataFrame,
    model_name: str = "Gradient Boosting",
    target_column: str = "electron_flux",
    freq: str = "5min",
) -> list[ForecastResult]:
    """Train one model for each configured forecast horizon."""

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model {model_name!r}. Choose from: {', '.join(SUPPORTED_MODELS)}.")

    results: list[ForecastResult] = []
    horizon_steps = horizon_steps_for_freq(freq)
    for horizon, steps in horizon_steps.items():
        x, y = build_supervised_dataset(featured, steps, target_column=target_column)
        split_index = int(len(x) * 0.8)
        if len(x) < 10 or split_index < 1 or split_index >= len(x):
            raise ValueError(
                f"Not enough rows ({len(x)}) to train and validate the {horizon} model at {freq} cadence."
            )

        x_train, x_test = x.iloc[:split_index], x.iloc[split_index:]
        y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
        model = ResidualForecastModel(_make_model(model_name), target_column=target_column)
        model.fit(x_train, y_train)
        predictions = pd.Series(model.predict(x_test), index=y_test.index, name="predicted_flux")
        latest_prediction = float(model.predict(featured.tail(1))[0])
        results.append(
            ForecastResult(
                horizon=horizon,
                model_name=model_name,
                prediction=latest_prediction,
                mae=float(mean_absolute_error(y_test, predictions)),
                rmse=float(np.sqrt(mean_squared_error(y_test, predictions))),
                r2=float(r2_score(y_test, predictions)),
                actual=y_test.rename(f"actual_{target_column}"),
                predicted=predictions,
            )
        )
    return results


def _make_model(model_name: str):
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=10,
            max_features=0.4,
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "XGBoost":
        if find_spec("xgboost") is None:
            raise ImportError("xgboost is required for the XGBoost model. Install dependencies from requirements.txt.")
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=5.0,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "Gradient Boosting":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        max_depth=4,
                        learning_rate=0.04,
                        min_samples_leaf=25,
                        l2_regularization=5.0,
                        random_state=42,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model {model_name!r}. Choose from: {', '.join(SUPPORTED_MODELS)}.")
