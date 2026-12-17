# PhytoGuard Lab — Plant Disease Prediction & Identification

Full-stack interactive web application and REST API built from the cloned research repository:
[`FERGUOUS-Wafa/PlantsDiseasesPredection-Identification`](https://github.com/FERGUOUS-Wafa/PlantsDiseasesPredection-Identification.git) (Wafa Ferguous's Master's thesis on plant disease prediction using structured meteorological data and leaf disease identification using CNNs).

All 14 original files from the cloned repository—including `memoire_final__.pdf`, `vgg16.ipynb`, and every original script—are preserved verbatim inside [`original_repo/`](original_repo/).

---

## Features & Models Implemented

### 1. Bug-Fixed Epidemiological Weather Models (`plant_disease/epidemiological.py`)
- **Tomato Late Blight (IPI Model)** (`TomatoLateBlightModel.py` / `.md`):
  - Exact polynomial & quadratic equations (`Fc`, `TIndex`, `RHIndex`, `RIndex`, `IPI = TIndex * max(RHIndex, RIndex)`).
  - Weather eligibility gates (`Tmin > 7°C`, `9°C <= Tav <= 25°C`, `RHav > 80%`, `R48h > 0.2 mm`) and single-day + multi-day cumulative IPI trajectory tracking against the `15.0` high-risk alert threshold.
- **Grapes Powdery Mildew (Gubler-Thomas Conidial Stage)** (`GrapesPowdryMildew.py`):
  - 3 consecutive conducive days (`>=6` continuous hours in `21.1–29.4°C`) conidial trigger, `+20 / +10 / -10` daily adjustments, `>=35°C` heat-suppression penalty, `[0, 100]` risk clamping, and UC IPM spray schedule guidance.
- **Potato Late Blight Risk Model** (`PotatoLateBlight.py`):
  - Daily average temperature (`10–23°C`) and conducive hours (`T > 10°C` and `RH > 90%`, threshold `> 10` hours/day).
- **Leaf Wetness Duration (LWD)** (`LeafWetnessDuration.py`):
  - Daily aggregation of hourly relative humidity `>= 85%`, continuous wet-hour streaks, and foliar fungal germination risk tiers.

### 2. Structured Meteorological ML Models (`scripts/train_models.py`, `plant_disease/ml_inference.py`)
Reproduces all four structured-data pipelines from `LogisticReg.py`, `LogisticReg+PCA.py`, and `ANN-SVM` on the 18-feature Algiers meteorological schema (Table 4.1, 5,018 daily observations, SMOTE minority balancing):
- **Artificial Neural Network (18 → 18 ReLU → 6 ReLU → 1 Sigmoid + SMOTE)** — 97.61% test accuracy (thesis benchmark: 97%)
- **Support Vector Machine (RBF Kernel + SMOTE)** — 96.81% test accuracy
- **Logistic Regression + PCA (10 PCs)** — 97.99% variance captured
- **Logistic Regression (Standardized 18 features)**

Trained weights are exported to `models/weather_models.json` (~98 KB) and executed in **pure Python** at runtime so Vercel serverless cold-starts stay fast and lightweight.

### 3. Leaf Disease Identification (`plant_disease/leaf_analyzer.py`)
- Supports all **15 PlantVillage classes** from `vgg16.ipynb` and Thesis Tables 4.6–4.7 (Tomato, Potato, and Bell Pepper).
- Preprocesses uploaded leaf photos (JPG/PNG/WebP) to `250×250` RGB, segments foreground leaf tissue from background, extracts botanical HSV biomarkers (chlorophyll green, yellow chlorosis, dark necrosis, interior pale/mold, yellow-halo ratio, and connected-component lesion morphology), renders an annotated diagnostic overlay, and provides agronomic management recommendations.
- Includes 5 built-in PlantVillage-style laboratory sample leaf photographs in `static/samples/` for one-click testing.
- *Note:* Because the original thesis repository includes Keras training code (`VGG16.py`, `MobileNetV1`, `vgg16.ipynb`) without pretrained `.h5`/`.pkl` weights, the live diagnostic endpoint executes real Pillow-based computer-vision pathology analysis calibrated to the 15-class taxonomy while benchmarking the thesis's MobileNetV1 (91.71% val acc) vs VGG16 (84.77% val acc) results.

---

## Original Repository Audit Summary

During testing of the cloned files, several syntax and runtime bugs were uncovered and resolved:
- `TomatoLateBlightModel.py`: Fixed `IndentationError` on lines 11 & 32 and inverted threshold return values that contradicted `TomatoLateBlightModel.md`.
- `GrapesPowdryMildew.py`: Fixed unquoted markdown header (`SyntaxError`), undefined `temp_readings` (`NameError`), unreachable `elif` branches (`>=35°C`), and day-vs-hour streak aggregation.
- `PotatoLateBlight.py`: Fixed missing `pandas` import, `KeyError` on `hours_condition_met`, datetime merge mismatch, and inverted binary risk flag.
- `ANN-SVM` & `MobileNetV1`: Fixed indentation errors and SMOTE target-vector mismatch (`svc.fit(X_train, y_train)`).

---

## Project Structure

```
.
├── app.py                     # Flask app & REST API entrypoint (local + Vercel)
├── requirements.txt           # Production runtime dependencies (Flask, Pillow)
├── requirements-dev.txt       # Training & testing dependencies (scikit-learn, pytest)
├── pytest.ini                 # Pytest configuration
├── models/weather_models.json # Exported trained ML model weights (~98 KB)
├── original_repo/             # Verbatim clone of FERGUOUS-Wafa repository (14 files)
├── plant_disease/             # Core Python package (models, ML inference, CV, catalog)
├── scripts/train_models.py    # Reproducible ML training & weight export script
├── static/                    # CSS, vanilla JS + SVG charts, sample leaf images
├── templates/index.html       # Single-page responsive frontend
└── tests/                     # 24 unit & integration tests (pytest)
```

---

## Local Development & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# (Optional) Retrain & export ML weather models
python scripts/train_models.py

# Run full test suite (24 tests)
pytest -v

# Start local Flask server on http://0.0.0.0:5000
python app.py
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service health and loaded model counts |
| `GET` | `/api/presets` | Weather, vineyard, potato/LWD presets & sample leaf list |
| `POST` | `/api/predict/tomato-late-blight` | Single-day or multi-day Tomato IPI + 4-model ML ensemble |
| `POST` | `/api/predict/ml-weather` | Direct 18-feature structured ML prediction (ANN, SVM, PCA-LR, LR) |
| `POST` | `/api/predict/grapes-powdery-mildew` | Multi-day hourly Gubler-Thomas Conidial Risk Index (0–100) |
| `POST` | `/api/predict/potato-late-blight` | Hourly temperature & humidity Potato Late Blight assessment |
| `POST` | `/api/predict/leaf-wetness` | Daily Leaf Wetness Duration (`RH >= 85%`) calculator |
| `POST` | `/api/identify/leaf` | Multipart image upload or sample leaf ID diagnosis (15 classes) |
| `GET` | `/api/benchmarks` | Thesis Tables 4.2–4.7, live model metrics, and 14-file audit |
