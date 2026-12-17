"""Flask web application & REST API for Plant Disease Prediction & Identification.

Built upon the cloned research repository:
  https://github.com/FERGUOUS-Wafa/PlantsDiseasesPredection-Identification.git

Entrypoint `app` is compatible with both local execution (`python app.py`) and
Vercel's native Flask serverless deployment.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

from plant_disease import __version__
from plant_disease.audit_data import REPO_AUDIT
from plant_disease.disease_catalog import (
    DISEASE_CATALOG,
    THESIS_BENCHMARKS,
    get_cnn_class_comparison,
)
from plant_disease.epidemiological import (
    assess_grapes_powdery_mildew,
    assess_potato_late_blight,
    assess_tomato_late_blight,
    assess_tomato_late_blight_series,
    calculate_leaf_wetness,
)
from plant_disease.leaf_analyzer import analyze_leaf_image
from plant_disease.ml_inference import (
    WEATHER_PRESETS,
    load_weather_models,
    predict_weather_ml,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "static" / "samples"

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
app.config["JSON_SORT_KEYS"] = False


# ---------------------------------------------------------------------------
# Curated Domain Presets for Interactive Exploration
# ---------------------------------------------------------------------------

SAMPLE_LEAVES: Dict[str, Dict[str, str]] = {
    "tomato_healthy": {
        "id": "tomato_healthy",
        "label": "Healthy Tomato Leaf",
        "crop": "Tomato",
        "expected": "Healthy",
        "url": "/static/samples/tomato_healthy.jpg",
        "filename": "tomato_healthy.jpg",
    },
    "tomato_late_blight": {
        "id": "tomato_late_blight",
        "label": "Tomato Late Blight",
        "crop": "Tomato",
        "expected": "Late Blight",
        "url": "/static/samples/tomato_late_blight.jpg",
        "filename": "tomato_late_blight.jpg",
    },
    "potato_early_blight": {
        "id": "potato_early_blight",
        "label": "Potato Early Blight",
        "crop": "Potato",
        "expected": "Early Blight",
        "url": "/static/samples/potato_early_blight.jpg",
        "filename": "potato_early_blight.jpg",
    },
    "tomato_yellow_curl": {
        "id": "tomato_yellow_curl",
        "label": "Tomato Yellow Leaf Curl",
        "crop": "Tomato",
        "expected": "TYLCV",
        "url": "/static/samples/tomato_yellow_curl.jpg",
        "filename": "tomato_yellow_curl.jpg",
    },
    "pepper_bacterial_spot": {
        "id": "pepper_bacterial_spot",
        "label": "Bell Pepper Bacterial Spot",
        "crop": "Bell Pepper",
        "expected": "Bacterial Spot",
        "url": "/static/samples/pepper_bacterial_spot.jpg",
        "filename": "pepper_bacterial_spot.jpg",
    },
}

GRAPES_PRESETS: Dict[str, Dict[str, Any]] = {
    "conducive_spring_week": {
        "label": "Conducive Spring Week (Triggers Conidial Stage)",
        "description": "7 days with prolonged 22-27 C daytime bands triggering the 3-day conidial outbreak threshold.",
        "days": [
            {"date": "Day 1", "temps": [16,15,15,16,17,18,20,22,23,24,25,26,27,27,26,25,24,22,20,19,18,17,16,16]},
            {"date": "Day 2", "temps": [17,16,16,16,17,19,21,22,24,25,26,27,28,28,27,26,24,22,21,19,18,17,17,16]},
            {"date": "Day 3", "temps": [17,17,16,17,18,19,21,23,24,25,26,27,28,29,28,27,25,23,21,20,19,18,17,17]},
            {"date": "Day 4", "temps": [18,17,17,17,18,20,22,23,25,26,27,28,29,29,28,27,25,24,22,20,19,18,18,17]},
            {"date": "Day 5", "temps": [17,16,16,16,17,18,20,22,23,25,26,27,28,28,27,26,24,22,20,19,18,17,16,16]},
            {"date": "Day 6", "temps": [14,13,13,13,14,15,16,17,18,19,20,20,20,19,19,18,17,16,15,15,14,14,13,13]},
            {"date": "Day 7", "temps": [16,15,15,16,17,19,21,22,24,25,26,27,28,28,27,26,24,22,20,19,18,17,16,16]},
        ],
    },
    "heatwave_suppression": {
        "label": "Summer Heatwave (>=35 C Suppression)",
        "description": "Triggers conidial stage early, then >=35 C afternoon spikes suppress daily risk escalation.",
        "days": [
            {"date": "Day 1", "temps": [17,17,16,17,18,20,22,23,25,26,27,28,28,28,27,26,24,22,20,19,18,17,17,16]},
            {"date": "Day 2", "temps": [18,17,17,17,18,20,22,24,25,26,27,28,29,28,27,26,24,23,21,20,19,18,18,17]},
            {"date": "Day 3", "temps": [18,18,17,18,19,21,22,24,26,27,28,29,29,29,28,26,25,23,21,20,19,18,18,17]},
            {"date": "Day 4", "temps": [20,19,19,20,21,22,23,25,27,28,29,31,33,35,36,35,33,30,28,26,24,22,21,20]},
            {"date": "Day 5", "temps": [21,20,20,21,22,24,26,28,31,33,35,36,37,38,37,36,34,31,29,27,25,23,22,21]},
            {"date": "Day 6", "temps": [21,20,20,20,22,24,27,30,32,34,36,37,38,38,37,35,33,31,28,26,24,22,21,20]},
            {"date": "Day 7", "temps": [19,18,18,18,19,21,22,24,25,26,28,29,32,35,35,33,30,27,25,23,21,20,19,18]},
        ],
    },
    "cool_spring_low_risk": {
        "label": "Cool Breezy Week (No Trigger)",
        "description": "Temperatures remain mostly below 21.1 C; conidial stage fails to trigger.",
        "days": [
            {"date": "Day 1", "temps": [11,10,10,10,11,12,13,15,16,17,18,19,20,20,19,18,17,16,15,14,13,12,11,11]},
            {"date": "Day 2", "temps": [12,11,11,11,12,13,14,16,18,19,20,21,22,22,21,20,19,17,16,15,14,13,12,12]},
            {"date": "Day 3", "temps": [11,10,10,11,12,13,14,15,17,18,19,20,20,19,18,17,16,15,14,13,12,11,11,10]},
            {"date": "Day 4", "temps": [10,10,9,10,11,12,13,14,16,17,18,19,19,19,18,17,16,15,14,13,12,11,10,10]},
            {"date": "Day 5", "temps": [12,11,11,12,13,14,16,18,20,21,22,23,23,22,21,20,18,17,16,15,14,13,12,12]},
        ],
    },
}

POTATO_LWD_PRESETS: Dict[str, Dict[str, Any]] = {
    "blight_epidemic_day": {
        "label": "High-Risk Potato Blight Day (15h RH>90%, Tav 16.4 C)",
        "description": "Cool-mild overcast day with heavy overnight fog & rain — exceeds 10h Potato Late Blight threshold & 12h LWD.",
        "date": "2026-04-14",
        "temperatures": [13.5,13.2,13.0,12.8,12.7,12.9,13.4,14.2,15.5,16.8,18.2,19.4,20.1,20.4,19.8,19.0,18.1,17.2,16.4,15.8,15.2,14.7,14.2,13.8],
        "humidities":   [96,97,97,98,98,97,96,94,92,89,86,84,82,83,85,88,91,93,95,96,96,97,97,96],
    },
    "moderate_dew_morning": {
        "label": "Moderate Morning Dew (8h Wetness, Tav 19.2 C)",
        "description": "Humid dawn transitioning to sunny afternoon — moderate LWD, below 10h Potato Late Blight threshold.",
        "date": "2026-05-03",
        "temperatures": [14.0,13.5,13.2,13.0,13.0,13.5,14.8,16.5,18.5,20.5,22.2,23.5,24.4,25.0,25.2,24.6,23.5,22.0,20.4,19.0,17.8,16.8,15.8,14.9],
        "humidities":   [91,92,93,94,94,92,90,86,80,72,65,60,56,55,56,59,64,70,76,81,84,87,89,91],
    },
    "dry_breezy_day": {
        "label": "Dry Breezy Day (0h Wetness, Tav 25.1 C)",
        "description": "Warm dry conditions inhibiting Phytophthora infestans and foliar spore germination.",
        "date": "2026-07-19",
        "temperatures": [19.5,19.0,18.5,18.2,18.4,19.2,20.8,22.6,24.5,26.4,28.0,29.5,30.6,31.2,31.0,30.2,29.0,27.5,25.8,24.4,23.1,22.0,21.1,20.3],
        "humidities":   [68,70,72,73,72,69,64,58,52,46,42,39,37,36,38,40,44,48,53,57,61,64,66,67],
    },
}


# ---------------------------------------------------------------------------
# Routes: Frontend & Health
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    models = load_weather_models()
    return jsonify({
        "status": "ok",
        "version": __version__,
        "models_loaded": len(models.get("models", {})),
        "plantvillage_classes": len(DISEASE_CATALOG),
        "epidemiological_models": 4,
    })


@app.route("/api/presets", methods=["GET"])
def api_presets():
    return jsonify({
        "weather_presets": WEATHER_PRESETS,
        "grapes_presets": GRAPES_PRESETS,
        "potato_lwd_presets": POTATO_LWD_PRESETS,
        "sample_leaves": list(SAMPLE_LEAVES.values()),
    })


# ---------------------------------------------------------------------------
# Routes: Epidemiological & ML Weather Prediction
# ---------------------------------------------------------------------------

@app.route("/api/predict/tomato-late-blight", methods=["POST"])
def api_tomato_late_blight():
    data = request.get_json(silent=True) or {}
    try:
        threshold = float(data.get("threshold", 15.0))
        if "days" in data and isinstance(data["days"], list) and len(data["days"]) > 0:
            result = assess_tomato_late_blight_series(data["days"], threshold=threshold)
            return jsonify({"mode": "series", **result})

        t_avg = float(data["t_avg"])
        t_min = float(data["t_min"])
        rh_avg = float(data["rh_avg"])
        rainfall_48h = float(data["rainfall_48h"])
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid Tomato Late Blight inputs: {exc}"}), 400

    ipi_result = assess_tomato_late_blight(
        t_avg=t_avg,
        t_min=t_min,
        rh_avg=rh_avg,
        rainfall_48h=rainfall_48h,
        threshold=threshold,
    )

    response: Dict[str, Any] = {"mode": "single", "epidemiological": ipi_result}
    if data.get("include_ml", True):
        ml_inputs = dict(data.get("extra_features") or {})
        ml_inputs.update({
            "temp": t_avg,
            "tempmin": t_min,
            "humidity": rh_avg,
            "precip": rainfall_48h,
        })
        response["ml_ensemble"] = predict_weather_ml(ml_inputs)

    return jsonify(response)


@app.route("/api/predict/ml-weather", methods=["POST"])
def api_ml_weather():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({"error": "JSON payload with meteorological features is required."}), 400
    try:
        result = predict_weather_ml(data)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid meteorological feature values: {exc}"}), 400
    return jsonify(result)


@app.route("/api/predict/grapes-powdery-mildew", methods=["POST"])
def api_grapes_powdery_mildew():
    data = request.get_json(silent=True) or {}
    days = data.get("days")
    if not isinstance(days, list) or not days:
        return jsonify({"error": "Provide a non-empty 'days' array with hourly 'temps' lists."}), 400
    try:
        initial_index = int(data.get("initial_index", 0))
        already_triggered = bool(data.get("already_triggered", False))
        result = assess_grapes_powdery_mildew(
            daily_records=days,
            initial_index=initial_index,
            already_triggered=already_triggered,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid Grapes Powdery Mildew input: {exc}"}), 400
    return jsonify(result)


@app.route("/api/predict/potato-late-blight", methods=["POST"])
def api_potato_late_blight():
    data = request.get_json(silent=True) or {}
    days = data.get("days")
    if not isinstance(days, list) or not days:
        return jsonify({"error": "Provide a non-empty 'days' array with hourly temperature & humidity."}), 400
    try:
        result = assess_potato_late_blight(days)
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid Potato Late Blight input: {exc}"}), 400
    return jsonify(result)


@app.route("/api/predict/leaf-wetness", methods=["POST"])
def api_leaf_wetness():
    data = request.get_json(silent=True) or {}
    days = data.get("days")
    if not isinstance(days, list) or not days:
        return jsonify({"error": "Provide a non-empty 'days' array with hourly 'humidity' lists."}), 400
    try:
        rh_threshold = float(data.get("rh_threshold", 85.0))
        result = calculate_leaf_wetness(days, rh_threshold=rh_threshold)
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid Leaf Wetness Duration input: {exc}"}), 400
    return jsonify(result)


# ---------------------------------------------------------------------------
# Routes: Leaf Disease Identification (15 PlantVillage Classes)
# ---------------------------------------------------------------------------

@app.route("/api/identify/leaf", methods=["POST"])
def api_identify_leaf():
    crop_filter = "all"

    # Case 1: Multipart file upload
    if "image" in request.files:
        file = request.files["image"]
        if not file or not file.filename:
            return jsonify({"error": "No image file selected."}), 400
        crop_filter = request.form.get("crop", "all")
        try:
            raw_bytes = file.read()
            if not raw_bytes:
                return jsonify({"error": "Uploaded file is empty."}), 400
            result = analyze_leaf_image(raw_bytes, crop_filter=crop_filter)
            result["source"] = {"type": "upload", "filename": file.filename}
            return jsonify(result)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return jsonify({"error": f"Could not decode image file: {exc}"}), 400

    # Case 2: Built-in sample leaf JSON request
    data = request.get_json(silent=True) or {}
    sample_id = data.get("sample")
    crop_filter = str(data.get("crop", "all"))
    if sample_id and sample_id in SAMPLE_LEAVES:
        sample_info = SAMPLE_LEAVES[sample_id]
        sample_path = SAMPLES_DIR / sample_info["filename"]
        if not sample_path.exists():
            return jsonify({"error": f"Sample image '{sample_id}' not found on disk."}), 404
        result = analyze_leaf_image(sample_path, crop_filter=crop_filter)
        result["source"] = {"type": "sample", **sample_info}
        return jsonify(result)

    return jsonify({
        "error": "Upload an image via multipart 'image' field or pass JSON {'sample': '<id>'}."
    }), 400


# ---------------------------------------------------------------------------
# Routes: Thesis Benchmarks, Catalog & Repository Audit
# ---------------------------------------------------------------------------

@app.route("/api/benchmarks", methods=["GET"])
def api_benchmarks():
    trained = load_weather_models()
    live_models: List[Dict[str, Any]] = []
    for key, cfg in trained["models"].items():
        live_models.append({
            "id": key,
            "name": cfg["name"],
            "metrics": cfg["metrics"],
        })

    return jsonify({
        "thesis": THESIS_BENCHMARKS,
        "cnn_class_comparison": get_cnn_class_comparison(),
        "live_trained_models": {
            "metadata": trained["metadata"],
            "pca": {
                "n_components": trained["pca"]["n_components"],
                "explained_variance_ratio": trained["pca"]["explained_variance_ratio"],
                "cumulative_variance": trained["pca"]["cumulative_variance"],
            },
            "models": live_models,
        },
        "disease_catalog": list(DISEASE_CATALOG.values()),
        "repo_audit": REPO_AUDIT,
    })


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"error": "Image file exceeds maximum 8 MB upload limit."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
