"""Audit log of all 14 files cloned from FERGUOUS-Wafa/PlantsDiseasesPredection-Identification."""

from __future__ import annotations

from typing import Any, Dict, List

REPO_AUDIT: List[Dict[str, Any]] = [
    {
        "file": "TomatoLateBlightModel.py",
        "category": "Epidemiological Model",
        "original_status": "Syntax / Logic Errors",
        "issues_found": [
            "IndentationError on lines 11 and 32 (`def calculate_RHIndex` and `def Tomato_DRI`) prevented Python import.",
            "Inverted threshold logic in `Tomato_DRI(IPI)` contradicted `TomatoLateBlightModel.md` (IPI >= 15 is High Risk).",
        ],
        "resolution": "Reimplemented cleanly in `plant_disease/epidemiological.py` with full gate breakdown, daily & cumulative IPI tracking, and pytest coverage.",
    },
    {
        "file": "GrapesPowdryMildew.py",
        "category": "Epidemiological Model",
        "original_status": "Syntax / Logic Errors",
        "issues_found": [
            "15 lines of unquoted markdown bullet points at top of file caused immediate SyntaxError.",
            "Function signature `def disease_risk_index(temp)` iterated undefined `temp_readings` (NameError).",
            "Unreachable `elif i >= 35` and `elif i > 29.4` branches shadowed by earlier `elif i < 21.1 or i > 29.4`.",
            "Conflated individual hourly readings with consecutive conducive days (3-day / 6-hour Gubler-Thomas rule).",
        ],
        "resolution": "Implemented faithful multi-day Gubler-Thomas conidial stage tracker with 3-day trigger, +20/+10/-10 daily adjustments, >=35 C heat penalty, and [0, 100] clamping.",
    },
    {
        "file": "PotatoLateBlight.py",
        "category": "Epidemiological Model",
        "original_status": "Runtime Errors",
        "issues_found": [
            "Missing `import pandas as pd` and undefined `data` DataFrame.",
            "KeyError referencing `row['hours_condition_met']` instead of defined column `'hours'`.",
            "Type mismatch merging `datetime64[ns]` against Python `datetime.date`.",
            "Inverted binary risk label (returned 0 when epidemic conditions met, 1 otherwise).",
        ],
        "resolution": "Implemented clean daily/hourly Potato Late Blight evaluator with explicit `conducive_hours` (T>10 C & RH>90%) and `10 <= Tav <= 23 C` verification.",
    },
    {
        "file": "LeafWetnessDuration.py",
        "category": "Epidemiological Model",
        "original_status": "Incomplete Snippet",
        "issues_found": [
            "Notebook snippet without imports, DataFrame initialization, or risk stratification.",
        ],
        "resolution": "Wrapped into reusable `calculate_leaf_wetness()` computing daily LWD hours (RH >= 85%), max continuous wetness streak, and fungal risk tiers.",
    },
    {
        "file": "ANN-SVM",
        "category": "Structured ML Training",
        "original_status": "Syntax / Logic Errors",
        "issues_found": [
            "Missing `.py` extension and missing imports (pandas, seaborn, keras, SMOTE, SVC).",
            "IndentationError on lines 27-42 (accuracy/loss plotting blocks).",
            "Dimension mismatch: `svc.fit(X_train, y_train)` fitted SMOTE-oversampled `X_train` against un-resampled `y_train`.",
        ],
        "resolution": "Reproduced clean SMOTE + StandardScaler + RBF-SVM & 18-18-6-1 ANN pipeline in `scripts/train_models.py` with exported pure-Python inference.",
    },
    {
        "file": "LogisticReg.py",
        "category": "Structured ML Training",
        "original_status": "Incomplete Snippet",
        "issues_found": [
            "Missing dataset loading and `pandas` / `train_test_split` imports at top of file.",
        ],
        "resolution": "Integrated into reproducible `scripts/train_models.py` pipeline and live multi-model weather predictor API.",
    },
    {
        "file": "LogisticReg+PCA.py",
        "category": "Structured ML Training",
        "original_status": "Incomplete Snippet",
        "issues_found": [
            "Fitted StandardScaler and PCA before `train_test_split` (minor data leakage) and omitted plotting imports.",
        ],
        "resolution": "Fixed pipeline order (fit scaler & 10-component PCA strictly on training split) and exposed live PCA projection in `/api/predict/ml-weather`.",
    },
    {
        "file": "MobileNetV1",
        "category": "CNN Training Script",
        "original_status": "Syntax Error / No Weights",
        "issues_found": [
            "Missing `.py` extension, missing imports, and IndentationError on lines 54-69.",
            "No trained `.h5` or `.pkl` weights included in repository.",
        ],
        "resolution": "Preserved verbatim in `original_repo/`, benchmarked in UI from Table 4.5 & 4.6 (91.71% val acc), and backed live leaf upload with Pillow 250x250 HSV/texture lesion analyzer.",
    },
    {
        "file": "VGG16.py",
        "category": "CNN Training Script",
        "original_status": "Incomplete Snippet / No Weights",
        "issues_found": [
            "Duplicate validation printing block (lines 48-63), undefined dataset variables (`height`, `width`, `x_train`, `aug`), and no saved weights.",
        ],
        "resolution": "Preserved verbatim in `original_repo/` and benchmarked side-by-side against MobileNetV1 across all 15 PlantVillage classes (Table 4.7).",
    },
    {
        "file": "vgg16.ipynb",
        "category": "Jupyter Notebook",
        "original_status": "Reference Training Notebook",
        "issues_found": [
            "References Kaggle path `../input/plantvillage/` and legacy Keras 2 API (`fit_generator`, `keras.layers.normalization`).",
        ],
        "resolution": "Extracted exact 15 PlantVillage class labels and preprocessing spec (250x250 RGB normalization) into the live application.",
    },
    {
        "file": "TomatoLateBlightModel.md",
        "category": "Documentation",
        "original_status": "Valid Markdown",
        "issues_found": [
            "Minor typo in RIndex formula prose (`0.0002239 * R` missing `^2`, whereas Python & PDF show `R^2`).",
        ],
        "resolution": "Preserved verbatim in `original_repo/` and documented exact quadratic formula `R^2` in UI.",
    },
    {
        "file": "GrapesDisease.md",
        "category": "Documentation",
        "original_status": "Empty File (1 byte)",
        "issues_found": [
            "File contained only a single newline character.",
        ],
        "resolution": "Preserved verbatim in `original_repo/`; comprehensive Grapes Powdery Mildew guide integrated into interactive UI.",
    },
    {
        "file": "README.md",
        "category": "Documentation",
        "original_status": "Valid Markdown",
        "issues_found": [],
        "resolution": "Preserved in `original_repo/README.md` and expanded root `README.md` with web app architecture, test results, API docs, and Vercel deployment details.",
    },
    {
        "file": "memoire_final__.pdf",
        "category": "Master Thesis (76 pages)",
        "original_status": "Valid PDF (2.56 MB)",
        "issues_found": [],
        "resolution": "Preserved in `original_repo/memoire_final__.pdf`; Tables 4.2-4.7 & Appendix A equations extracted directly into the interactive Research Benchmarks dashboard.",
    },
]
