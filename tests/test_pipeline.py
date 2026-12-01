import pandas as pd

from solarshield_ai.data import (
    combine_frames,
    default_feature_columns,
    default_target_column,
    generate_sample_space_weather_data,
    ordered_numeric_columns,
)
from solarshield_ai.modeling import SUPPORTED_MODELS, train_forecast_models
from solarshield_ai.pipeline import extract_variables, merge_datasets, rename_variables
from solarshield_ai.preprocessing import HORIZON_STEPS, build_features, clean_space_weather_data, horizon_steps_for_freq


def test_sample_pipeline_trains_all_forecast_horizons():
    raw = generate_sample_space_weather_data(periods=420)
    cleaned = clean_space_weather_data(raw)
    features = build_features(cleaned)

    results = train_forecast_models(features)

    assert [result.horizon for result in results] == list(HORIZON_STEPS)
    assert all(result.prediction > 0 for result in results)
    assert all(result.actual.shape == result.predicted.shape for result in results)


def test_cleaning_requires_selected_columns():
    raw = generate_sample_space_weather_data(periods=48).drop(columns=["imf_bz"])

    try:
        clean_space_weather_data(raw, selected_columns=["electron_flux", "imf_bz"])
    except ValueError as exc:
        assert "imf_bz" in str(exc)
    else:
        raise AssertionError("clean_space_weather_data should reject missing selected columns")


def test_wind_swe_style_fields_can_drive_forecast_target_selection():
    index = pd.date_range("2025-02-27", periods=420, freq="5min", name="timestamp")
    raw = pd.DataFrame(
        {
            "N_elec": range(420),
            "U_eGSE_0": range(1, 421),
            "U_eGSE_1": range(2, 422),
            "U_eGSE_2": range(3, 423),
            "T_elec": range(4, 424),
        },
        index=index,
    )

    cleaned = clean_space_weather_data(raw, selected_columns=list(raw.columns))
    features = build_features(cleaned, target_column="N_elec")
    results = train_forecast_models(features, target_column="N_elec")

    assert default_target_column(raw) == "N_elec"
    assert ordered_numeric_columns(raw)[:5] == ["N_elec", "U_eGSE_0", "U_eGSE_1", "U_eGSE_2", "T_elec"]
    assert default_feature_columns(raw, "N_elec") == ["U_eGSE_0", "U_eGSE_1", "U_eGSE_2", "T_elec"]
    assert "wind_speed_magnitude" in features.columns
    assert [result.horizon for result in results] == list(HORIZON_STEPS)


def test_combine_frames_collapses_duplicate_timestamps():
    index = pd.date_range("2025-02-27", periods=2, freq="5min", name="timestamp")
    first = pd.DataFrame({"N_elec": [1.0, 2.0]}, index=index)
    second = pd.DataFrame({"N_elec": [3.0]}, index=index[:1])

    combined = combine_frames([first, second])

    assert len(combined) == 2
    assert combined.loc[index[0], "N_elec"] == 2.0


def test_requested_pipeline_extracts_renames_and_merges_cdf_variables():
    index = pd.date_range("2025-02-27", periods=2, freq="5min", name="timestamp")
    raw = pd.DataFrame(
        {
            "N_elec": [1.0, 2.0],
            "U_eGSE_0": [3.0, 4.0],
            "U_eGSE_1": [5.0, 6.0],
            "U_eGSE_2": [7.0, 8.0],
            "label_U_eGSE": [9.0, 10.0],
        },
        index=index,
    )

    extracted = extract_variables(raw, ["N_elec", "U_eGSE_0", "U_eGSE_1", "U_eGSE_2"])
    renamed = rename_variables(extracted)
    merged = merge_datasets([renamed])

    assert list(merged.columns) == [
        "electron_density",
        "electron_velocity_gse_x",
        "electron_velocity_gse_y",
        "electron_velocity_gse_z",
    ]


def test_horizon_steps_scale_with_cadence():
    assert horizon_steps_for_freq("5min") == {"30-45 min": 9, "6 hours": 72, "12 hours": 144}
    assert horizon_steps_for_freq("10min") == {"30-45 min": 4, "6 hours": 36, "12 hours": 72}
    assert horizon_steps_for_freq("15min") == {"30-45 min": 3, "6 hours": 24, "12 hours": 48}


def test_all_supported_models_train_and_reject_unknown_model():
    raw = generate_sample_space_weather_data(periods=600)
    cleaned = clean_space_weather_data(raw, freq="15min")
    features = build_features(cleaned)

    for model_name in SUPPORTED_MODELS:
        results = train_forecast_models(features, model_name=model_name, freq="15min")
        assert [result.horizon for result in results] == list(HORIZON_STEPS)
        assert all(result.model_name == model_name for result in results)
        assert all(result.prediction > 0 for result in results)

    try:
        train_forecast_models(features, model_name="UnknownModel", freq="15min")
    except ValueError as exc:
        assert "Unsupported model" in str(exc)
    else:
        raise AssertionError("train_forecast_models should reject unsupported model names")
