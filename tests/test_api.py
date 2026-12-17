"""Integration tests for every Flask HTTP route and JSON API endpoint."""

import io
import pytest
from PIL import Image, ImageDraw

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_home_page_renders_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"PhytoGuard Lab" in res.data
    assert b"Tomato Late Blight" in res.data


def test_health_and_presets_and_benchmarks(client):
    h = client.get("/api/health")
    assert h.status_code == 200
    hd = h.get_json()
    assert hd["status"] == "ok"
    assert hd["models_loaded"] == 4
    assert hd["plantvillage_classes"] == 15

    p = client.get("/api/presets")
    assert p.status_code == 200
    pd = p.get_json()
    assert len(pd["sample_leaves"]) == 5
    assert "severe_blight_outbreak" in pd["weather_presets"]

    b = client.get("/api/benchmarks")
    assert b.status_code == 200
    bd = b.get_json()
    assert len(bd["cnn_class_comparison"]) == 15
    assert len(bd["repo_audit"]) == 14


def test_tomato_late_blight_single_and_series(client):
    res = client.post(
        "/api/predict/tomato-late-blight",
        json={"t_avg": 19.0, "t_min": 14.0, "rh_avg": 93.0, "rainfall_48h": 80.0, "include_ml": True},
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["mode"] == "single"
    assert body["epidemiological"]["risk_level"] == "HIGH"
    assert len(body["ml_ensemble"]["models"]) == 4

    res_series = client.post(
        "/api/predict/tomato-late-blight",
        json={
            "days": [
                {"date": "D1", "t_avg": 18.0, "t_min": 12.0, "rh_avg": 90.0, "rainfall_48h": 15.0},
                {"date": "D2", "t_avg": 18.5, "t_min": 12.5, "rh_avg": 92.0, "rainfall_48h": 20.0},
            ]
        },
    )
    assert res_series.status_code == 200
    assert res_series.get_json()["mode"] == "series"


def test_ml_weather_endpoint(client):
    res = client.post("/api/predict/ml-weather", json={"temp": 29.0, "tempmin": 21.0, "humidity": 42.0, "precip": 0.0})
    assert res.status_code == 200
    assert res.get_json()["consensus"]["risk_level"] == "LOW"

    bad = client.post("/api/predict/ml-weather", json={})
    assert bad.status_code == 400


def test_grapes_potato_lwd_endpoints(client):
    conducive = [16] * 8 + [25] * 8 + [18] * 8
    g = client.post(
        "/api/predict/grapes-powdery-mildew",
        json={"days": [{"date": f"D{i}", "temps": conducive} for i in range(1, 4)]},
    )
    assert g.status_code == 200
    assert g.get_json()["final_risk_index"] == 60

    hours = [{"temperature": 16.0, "humidity": 95.0} for _ in range(12)] + [
        {"temperature": 18.0, "humidity": 75.0} for _ in range(12)
    ]
    pot = client.post("/api/predict/potato-late-blight", json={"days": [{"date": "D1", "hours": hours}]})
    assert pot.status_code == 200
    assert pot.get_json()["high_risk_days"] == 1

    lwd = client.post("/api/predict/leaf-wetness", json={"days": [{"date": "D1", "humidity": [90] * 12 + [60] * 12}]})
    assert lwd.status_code == 200
    assert lwd.get_json()["peak_lwd_hours"] == 12


def test_identify_leaf_sample_and_multipart_upload_and_error(client):
    # Sample leaf
    res_s = client.post("/api/identify/leaf", json={"sample": "tomato_late_blight", "crop": "all"})
    assert res_s.status_code == 200
    assert res_s.get_json()["top_prediction"]["id"] == "Tomato_Late_blight"

    # Multipart PNG upload
    img = Image.new("RGB", (240, 240), (220, 220, 220))
    ImageDraw.Draw(img).ellipse((50, 40, 190, 200), fill=(46, 140, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    res_u = client.post(
        "/api/identify/leaf",
        data={"image": (buf, "leaf.png"), "crop": "Tomato"},
        content_type="multipart/form-data",
    )
    assert res_u.status_code == 200
    assert res_u.get_json()["top_prediction"]["id"] == "Tomato_healthy"

    # Invalid file bytes
    res_bad = client.post(
        "/api/identify/leaf",
        data={"image": (io.BytesIO(b"not an image"), "bad.png")},
        content_type="multipart/form-data",
    )
    assert res_bad.status_code == 400
