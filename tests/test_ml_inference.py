"""Tests for structured ML weather inference & numeric parity with trained models."""

from plant_disease.ml_inference import (
    FEATURE_NAMES,
    WEATHER_PRESETS,
    build_feature_vector,
    load_weather_models,
    predict_weather_ml,
)


def test_models_json_loads_all_four_models():
    bundle = load_weather_models()
    assert set(bundle["models"].keys()) == {
        "logistic_regression",
        "logistic_regression_pca",
        "svm_rbf",
        "ann_mlp",
    }
    assert bundle["pca"]["n_components"] == 10
    assert bundle["pca"]["cumulative_variance"] > 0.90
    assert bundle["models"]["ann_mlp"]["metrics"]["accuracy"] > 0.93


def test_build_feature_vector_fills_all_18_features():
    vec = build_feature_vector({"t_avg": 18.0, "t_min": 12.0, "rh_avg": 90.0, "rainfall_48h": 15.0})
    assert set(vec.keys()) == set(FEATURE_NAMES)
    assert vec["temp"] == 18.0
    assert vec["humidity"] == 90.0


def test_presets_produce_expected_risk_separation():
    high = predict_weather_ml(WEATHER_PRESETS["severe_blight_outbreak"]["features"])
    low = predict_weather_ml(WEATHER_PRESETS["warm_dry_summer"]["features"])
    winter = predict_weather_ml(WEATHER_PRESETS["cool_winter_day"]["features"])

    assert high["consensus"]["risk_level"] == "HIGH"
    assert high["consensus"]["recommended_model_probability"] > 0.85
    for m in high["models"]:
        assert m["risk_probability"] > 0.75, f"{m['id']} too low on severe outbreak: {m['risk_probability']}"

    assert low["consensus"]["risk_level"] == "LOW"
    assert low["consensus"]["recommended_model_probability"] < 0.10

    assert winter["consensus"]["risk_level"] == "LOW"
    assert winter["consensus"]["recommended_model_probability"] < 0.15


def test_probabilities_always_bounded_between_0_and_1():
    res = predict_weather_ml({"temp": 20.0, "tempmin": 13.0, "humidity": 84.0, "precip": 5.0})
    assert len(res["models"]) == 4
    assert len(res["principal_components"]) == 10
    for m in res["models"]:
        assert 0.0 <= m["risk_probability"] <= 1.0
        assert m["prediction"] in (0, 1)
