"""Tests for the Pillow-based 15-class PlantVillage leaf pathology analyzer."""

import io
from pathlib import Path

from PIL import Image, ImageDraw

from plant_disease.leaf_analyzer import analyze_leaf_image

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "static" / "samples"


def test_sample_leaves_classify_expected_pathology():
    expected = {
        "tomato_healthy.jpg": "Tomato_healthy",
        "tomato_late_blight.jpg": "Tomato_Late_blight",
        "potato_early_blight.jpg": "Potato___Early_blight",
        "tomato_yellow_curl.jpg": "Tomato__Tomato_YellowLeaf__Curl_Virus",
        "pepper_bacterial_spot.jpg": "Pepper__bell___Bacterial_spot",
    }
    for fname, expected_cls in expected.items():
        res = analyze_leaf_image(SAMPLES_DIR / fname, crop_filter="all")
        top = res["top_prediction"]
        assert top["id"] == expected_cls, f"{fname}: expected {expected_cls}, got {top['id']}"
        assert 0.0 < top["confidence"] <= 1.0
        assert len(res["top_predictions"]) == 5
        assert res["images"]["preprocessed_png"].startswith("data:image/png;base64,")
        assert res["images"]["lesion_overlay_png"].startswith("data:image/png;base64,")


def test_crop_filter_restricts_predictions_to_crop():
    res = analyze_leaf_image(SAMPLES_DIR / "pepper_bacterial_spot.jpg", crop_filter="Bell Pepper")
    assert all(p["crop"] == "Bell Pepper" for p in res["top_predictions"])
    assert res["top_prediction"]["id"] == "Pepper__bell___Bacterial_spot"


def test_synthetic_green_leaf_bytes_detected_as_healthy():
    img = Image.new("RGB", (300, 300), (225, 225, 225))
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 40, 240, 260), fill=(48, 138, 52))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    res = analyze_leaf_image(buf.getvalue(), crop_filter="Tomato")
    assert res["top_prediction"]["id"] == "Tomato_healthy"
    assert res["top_prediction"]["severity"] == "Healthy"
    assert res["biomarkers"]["healthy_green_pct"] > 90.0
