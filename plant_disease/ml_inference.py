"""Pure-Python inference engine for structured meteorological ML models.

Loads trained parameters exported by scripts/train_models.py and executes exact
forward passes for:
  - Logistic Regression
  - PCA (10 components) + Logistic Regression
  - RBF-Kernel Support Vector Machine (with Platt probability calibration)
  - Feedforward Artificial Neural Network (18 -> 18 ReLU -> 6 ReLU -> 1 Sigmoid)

Requires zero heavy scientific libraries at runtime (pure Python stdlib math),
ensuring millisecond cold-starts and compact deployment on Vercel serverless.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "weather_models.json"

FEATURE_NAMES: List[str] = [
    "tempmax",
    "tempmin",
    "temp",
    "dew",
    "humidity",
    "precip",
    "precipprob",
    "precipcover",
    "snow",
    "snowdepth",
    "windspeed",
    "winddir",
    "sealevelpressure",
    "cloudcover",
    "visibility",
    "solarradiation",
    "solarenergy",
    "uvindex",
]

# Typical Algiers meteorological defaults when user supplies only core 4 features
WEATHER_DEFAULTS: Dict[str, float] = {
    "tempmax": 22.0,
    "tempmin": 13.0,
    "temp": 18.0,
    "dew": 15.0,
    "humidity": 85.0,
    "precip": 5.0,
    "precipprob": 70.0,
    "precipcover": 25.0,
    "snow": 0.0,
    "snowdepth": 0.0,
    "windspeed": 14.0,
    "winddir": 180.0,
    "sealevelpressure": 1013.0,
    "cloudcover": 65.0,
    "visibility": 10.0,
    "solarradiation": 120.0,
    "solarenergy": 10.4,
    "uvindex": 4.0,
}

WEATHER_PRESETS: Dict[str, Dict[str, Any]] = {
    "severe_blight_outbreak": {
        "label": "Severe Blight Outbreak (Algiers Heavy Rain)",
        "description": "Cool-mild 18.5 C, Tmin 13.5 C, 93% RH, 78 mm 48h rainfall — crosses daily IPI >= 15 threshold.",
        "features": {
            "tempmax": 22.0, "tempmin": 13.5, "temp": 18.5, "dew": 17.3,
            "humidity": 93.0, "precip": 78.0, "precipprob": 98.0, "precipcover": 78.0,
            "snow": 0.0, "snowdepth": 0.0, "windspeed": 11.0, "winddir": 210.0,
            "sealevelpressure": 1005.0, "cloudcover": 95.0, "visibility": 6.0,
            "solarradiation": 52.0, "solarenergy": 4.5, "uvindex": 2.0,
        },
    },
    "moderate_spring_rain": {
        "label": "Humid Spring Shower (Conducive Window)",
        "description": "Mild 16.5 C, Tmin 11.0 C, 86% RH, 8.5 mm rain — inside Tomato IPI infection gate.",
        "features": {
            "tempmax": 20.5, "tempmin": 11.0, "temp": 16.5, "dew": 14.1,
            "humidity": 86.0, "precip": 8.5, "precipprob": 82.0, "precipcover": 33.0,
            "snow": 0.0, "snowdepth": 0.0, "windspeed": 15.0, "winddir": 245.0,
            "sealevelpressure": 1011.0, "cloudcover": 76.0, "visibility": 9.5,
            "solarradiation": 105.0, "solarenergy": 9.1, "uvindex": 3.0,
        },
    },
    "warm_dry_summer": {
        "label": "Warm Dry Mediterranean Summer",
        "description": "Hot 29.5 C, Tmin 22.0 C, 46% RH, 0 mm rain — clear skies, low fungal risk.",
        "features": {
            "tempmax": 34.0, "tempmin": 22.0, "temp": 29.5, "dew": 16.5,
            "humidity": 46.0, "precip": 0.0, "precipprob": 5.0, "precipcover": 0.0,
            "snow": 0.0, "snowdepth": 0.0, "windspeed": 18.0, "winddir": 135.0,
            "sealevelpressure": 1016.0, "cloudcover": 12.0, "visibility": 18.0,
            "solarradiation": 285.0, "solarenergy": 24.6, "uvindex": 9.0,
        },
    },
    "cool_winter_day": {
        "label": "Cold Winter Day (Below Tmin Gate)",
        "description": "Cold 8.0 C, Tmin 4.5 C, 84% RH, 12 mm rain — Tmin <= 7 C inhibits late blight.",
        "features": {
            "tempmax": 11.5, "tempmin": 4.5, "temp": 8.0, "dew": 5.4,
            "humidity": 84.0, "precip": 12.0, "precipprob": 88.0, "precipcover": 42.0,
            "snow": 0.2, "snowdepth": 0.3, "windspeed": 22.0, "winddir": 310.0,
            "sealevelpressure": 1009.0, "cloudcover": 85.0, "visibility": 8.0,
            "solarradiation": 62.0, "solarenergy": 5.4, "uvindex": 2.0,
        },
    },
}


@lru_cache(maxsize=1)
def load_weather_models(path: Optional[Path] = None) -> Dict[str, Any]:
    target = path or MODEL_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 500.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -500.0))
    return ez / (1.0 + ez)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def build_feature_vector(inputs: Dict[str, Any]) -> Dict[str, float]:
    """Fill complete 18-feature meteorological dict, deriving sensible physics defaults."""
    temp = float(inputs.get("temp", inputs.get("t_avg", WEATHER_DEFAULTS["temp"])))
    tempmin = float(inputs.get("tempmin", inputs.get("t_min", min(temp - 4.0, WEATHER_DEFAULTS["tempmin"]))))
    tempmax = float(inputs.get("tempmax", max(temp + 4.5, tempmin + 6.0)))
    humidity = float(inputs.get("humidity", inputs.get("rh_avg", WEATHER_DEFAULTS["humidity"])))
    precip = float(inputs.get("precip", inputs.get("rainfall_48h", WEATHER_DEFAULTS["precip"])))

    # Derive dew point if omitted (Magnus linear approx)
    dew_default = round(temp - (100.0 - humidity) / 5.0, 2)
    dew = float(inputs.get("dew", dew_default))

    rain_active = precip > 0.2
    precipprob_default = min(98.0, 62.0 + 0.35 * humidity) if rain_active else max(5.0, 0.25 * humidity)
    precipcover_default = min(95.0, 10.0 + 6.5 * math.sqrt(max(0.0, precip))) if rain_active else 0.0
    cloud_default = min(98.0, max(5.0, 0.85 * humidity + (12.0 if rain_active else -18.0)))
    solar_default = max(35.0, min(310.0, 260.0 * (1.0 - 0.006 * cloud_default)))

    resolved: Dict[str, float] = {
        "tempmax": tempmax,
        "tempmin": tempmin,
        "temp": temp,
        "dew": dew,
        "humidity": humidity,
        "precip": precip,
        "precipprob": float(inputs.get("precipprob", round(precipprob_default, 1))),
        "precipcover": float(inputs.get("precipcover", round(precipcover_default, 1))),
        "snow": float(inputs.get("snow", 0.0)),
        "snowdepth": float(inputs.get("snowdepth", 0.0)),
        "windspeed": float(inputs.get("windspeed", WEATHER_DEFAULTS["windspeed"])),
        "winddir": float(inputs.get("winddir", WEATHER_DEFAULTS["winddir"])),
        "sealevelpressure": float(inputs.get("sealevelpressure", WEATHER_DEFAULTS["sealevelpressure"])),
        "cloudcover": float(inputs.get("cloudcover", round(cloud_default, 1))),
        "visibility": float(inputs.get("visibility", WEATHER_DEFAULTS["visibility"])),
        "solarradiation": float(inputs.get("solarradiation", round(solar_default, 1))),
        "solarenergy": float(inputs.get("solarenergy", round(solar_default * 0.0864, 2))),
        "uvindex": float(inputs.get("uvindex", max(1.0, min(11.0, round(solar_default / 34.0))))),
    }
    return resolved


def _standardize(vec: Sequence[float], mean: Sequence[float], scale: Sequence[float]) -> List[float]:
    return [(v - m) / s if s != 0 else 0.0 for v, m, s in zip(vec, mean, scale)]


def _pca_transform(x_sc: Sequence[float], pca_mean: Sequence[float], components: Sequence[Sequence[float]]) -> List[float]:
    centered = [v - m for v, m in zip(x_sc, pca_mean)]
    return [_dot(centered, comp) for comp in components]


def _predict_logreg(x: Sequence[float], coef: Sequence[float], intercept: float) -> float:
    return _sigmoid(_dot(x, coef) + intercept)


def _predict_svm_rbf(
    x_sc: Sequence[float],
    support_vectors: Sequence[Sequence[float]],
    dual_coef: Sequence[float],
    gamma: float,
    intercept: float,
    prob_a: float,
    prob_b: float,
) -> float:
    """Exact RBF-SVM decision function + libsvm Platt sigmoid probability."""
    decision = intercept
    for sv, alpha in zip(support_vectors, dual_coef):
        sq_dist = sum((a - b) * (a - b) for a, b in zip(x_sc, sv))
        decision += alpha * math.exp(-gamma * sq_dist)
    # libsvm Platt scaling: P(y=1|f) = 1 / (1 + exp(A * f + B))
    fApB = prob_a * decision + prob_b
    if fApB >= 0:
        return math.exp(-min(fApB, 500.0)) / (1.0 + math.exp(-min(fApB, 500.0)))
    return 1.0 / (1.0 + math.exp(max(fApB, -500.0)))


def _predict_ann(
    x_sc: Sequence[float],
    coefs: Sequence[Sequence[Sequence[float]]],
    intercepts: Sequence[Sequence[float]],
) -> float:
    """Exact forward pass for MLPClassifier (ReLU hidden layers + Sigmoid output)."""
    act: List[float] = list(x_sc)
    n_layers = len(coefs)
    for layer_idx in range(n_layers):
        W = coefs[layer_idx]  # shape: [in_dim, out_dim]
        b = intercepts[layer_idx]
        out_dim = len(b)
        next_act: List[float] = []
        for j in range(out_dim):
            z = b[j] + sum(act[i] * W[i][j] for i in range(len(act)))
            if layer_idx < n_layers - 1:
                next_act.append(z if z > 0.0 else 0.0)  # ReLU
            else:
                next_act.append(_sigmoid(z))  # Sigmoid output
        act = next_act
    return act[0]


def predict_weather_ml(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Run all 4 trained ML weather models and return structured consensus."""
    bundle = load_weather_models()
    resolved = build_feature_vector(inputs)
    raw_vec = [resolved[name] for name in FEATURE_NAMES]

    x_sc = _standardize(raw_vec, bundle["scaler"]["mean"], bundle["scaler"]["scale"])
    x_pca = _pca_transform(x_sc, bundle["pca"]["mean"], bundle["pca"]["components"])

    models_cfg = bundle["models"]

    p_lr = _predict_logreg(
        x_sc,
        models_cfg["logistic_regression"]["coef"],
        models_cfg["logistic_regression"]["intercept"],
    )
    p_lr_pca = _predict_logreg(
        x_pca,
        models_cfg["logistic_regression_pca"]["coef"],
        models_cfg["logistic_regression_pca"]["intercept"],
    )
    svm_cfg = models_cfg["svm_rbf"]
    p_svm = _predict_svm_rbf(
        x_sc,
        svm_cfg["support_vectors"],
        svm_cfg["dual_coef"],
        svm_cfg["gamma"],
        svm_cfg["intercept"],
        svm_cfg["probA"],
        svm_cfg["probB"],
    )
    ann_cfg = models_cfg["ann_mlp"]
    p_ann = _predict_ann(x_sc, ann_cfg["coefs"], ann_cfg["intercepts"])

    def _entry(key: str, prob: float) -> Dict[str, Any]:
        cfg = models_cfg[key]
        pred = 1 if prob >= 0.5 else 0
        level = "HIGH" if prob >= 0.65 else ("MODERATE" if prob >= 0.35 else "LOW")
        return {
            "id": key,
            "name": cfg["name"],
            "risk_probability": round(prob, 4),
            "prediction": pred,
            "prediction_label": "Disease Risk Detected" if pred == 1 else "No / Low Disease Risk",
            "risk_level": level,
            "test_accuracy": cfg["metrics"]["accuracy"],
            "test_f1_risk": cfg["metrics"]["f1_risk"],
        }

    results = [
        _entry("ann_mlp", p_ann),
        _entry("svm_rbf", p_svm),
        _entry("logistic_regression_pca", p_lr_pca),
        _entry("logistic_regression", p_lr),
    ]

    avg_prob = sum(r["risk_probability"] for r in results) / len(results)
    votes_risk = sum(r["prediction"] for r in results)
    consensus_level = "HIGH" if avg_prob >= 0.6 else ("MODERATE" if avg_prob >= 0.35 else "LOW")

    return {
        "resolved_features": {k: round(v, 2) for k, v in resolved.items()},
        "principal_components": [round(pc, 4) for pc in x_pca],
        "pca_cumulative_variance": bundle["pca"]["cumulative_variance"],
        "models": results,
        "consensus": {
            "average_risk_probability": round(avg_prob, 4),
            "models_flagging_risk": votes_risk,
            "total_models": len(results),
            "risk_level": consensus_level,
            "recommended_model": "ann_mlp",
            "recommended_model_probability": round(p_ann, 4),
        },
    }
