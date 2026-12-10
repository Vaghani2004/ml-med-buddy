import io
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit

from backend.database import (
    clear_history,
    get_history,
    init_db,
    save_batch_predictions,
    save_prediction,
)
from backend.predictor import (
    FEATURE_COLUMNS,
    get_feature_importances,
    model,
    predict,
    predict_batch,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = (
    PROJECT_ROOT
    / os.getenv("DATASET_DIR", "dataset")
    / os.getenv("DATASET_NAME", "heart.csv")
)
METRICS_PATH = PROJECT_ROOT / os.getenv("MODEL_DIR", "model_dir") / "model_metrics.json"
TARGET_COL = os.getenv("TARGET_COL", "target")
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.15))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))

NUMERICAL_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]

CATEGORICAL_LABELS = {
    "sex": {0: "0 - Female", 1: "1 - Male"},
    "cp": {
        0: "0 - Typical Angina",
        1: "1 - Atypical Angina",
        2: "2 - Non-Anginal Pain",
        3: "3 - Asymptomatic",
    },
    "fbs": {0: "0 - ≤ 120 mg/dl", 1: "1 - > 120 mg/dl"},
    "restecg": {
        0: "0 - Normal",
        1: "1 - ST-T Wave Abnormality",
        2: "2 - LV Hypertrophy",
    },
    "exang": {0: "0 - No", 1: "1 - Yes"},
    "slope": {0: "0 - Upsloping", 1: "1 - Flat", 2: "2 - Downsloping"},
    "thal": {
        0: "0 - Normal",
        1: "1 - Fixed Defect",
        2: "2 - Reversible Defect",
        3: "3 - Unknown",
    },
}

app = FastAPI(title="Heart Disease Prediction API", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize SQLite database on startup
init_db()


class HeartDiseaseInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


@app.get("/")
def root():
    return {
        "service": "MedBuddy.ML - Heart Disease Prediction API",
        "version": "2.1.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict-heart-disease")
def predict_heart_disease(input_data: HeartDiseaseInput):
    payload = input_data.model_dump()
    result = predict(input_data=payload)
    diagnosis = (
        "Heart Disease Detected"
        if result["prediction"] == 1
        else "No Heart Disease Detected"
    )

    save_prediction(
        input_data=payload,
        prediction=result["prediction"],
        probability=result["probability"],
        diagnosis=diagnosis,
        source="single",
    )

    return {
        "prediction": result["prediction"],
        "probability": result["probability"],
        "diagnosis": diagnosis,
    }


@app.post("/predict-batch")
async def predict_heart_disease_batch(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {e}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        results = predict_batch(df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {e}")

    save_batch_predictions(results)

    high_risk_count = sum(1 for r in results if r["prediction"] == 1)
    low_risk_count = len(results) - high_risk_count

    return {
        "total_rows": len(results),
        "high_risk_count": high_risk_count,
        "low_risk_count": low_risk_count,
        "results": results,
    }


@app.get("/history")
def fetch_prediction_history(limit: int = Query(default=100, ge=1, le=500)):
    return get_history(limit=limit)


@app.delete("/history")
def delete_prediction_history():
    clear_history()
    return {"status": "cleared"}


@app.get("/insights")
def get_data_and_model_insights(deduplicate: bool = Query(default=False)):
    if not DATASET_PATH.exists():
        raise HTTPException(
            status_code=404, detail="Dataset heart.csv not found on server."
        )

    df = pd.read_csv(DATASET_PATH)
    total_rows = int(len(df))
    unique_rows = int(len(df.drop_duplicates()))

    df_active = (
        df.drop_duplicates().reset_index(drop=True) if deduplicate else df.copy()
    )

    # Leakage-free holdout split for ROC-AUC & test probability distribution
    X_full = df[FEATURE_COLUMNS]
    y_full = df[TARGET_COL]
    row_signature = pd.util.hash_pandas_object(X_full, index=False)
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X_full, y_full, groups=row_signature))
    X_test, y_test = X_full.iloc[test_idx], y_full.iloc[test_idx]
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = round(float(roc_auc_score(y_test, y_test_proba)), 4)
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            model_metrics = json.load(f)
    else:
        model_metrics = {
            "model_name": "RandomForestClassifier",
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "test_accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_test_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_test_pred)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
            "feature_importances": get_feature_importances(),
        }

    model_metrics["roc_auc"] = roc_auc
    model_metrics["roc_curve"] = {
        "fpr": [round(float(x), 4) for x in fpr],
        "tpr": [round(float(y), 4) for y in tpr],
    }
    model_metrics["test_probability_distribution"] = {
        "no_disease": [
            round(float(p), 4) for p, yt in zip(y_test_proba, y_test) if int(yt) == 0
        ],
        "heart_disease": [
            round(float(p), 4) for p, yt in zip(y_test_proba, y_test) if int(yt) == 1
        ],
    }

    target_counts = df_active[TARGET_COL].value_counts().to_dict()

    # Numerical correlation matrix
    corr_df = df_active[NUMERICAL_FEATURES].corr().round(3)
    correlation_matrix = {
        "columns": NUMERICAL_FEATURES,
        "values": corr_df.values.tolist(),
    }

    # Numerical distributions split by target
    numerical_distributions = {}
    for col in NUMERICAL_FEATURES:
        s0 = df_active[df_active[TARGET_COL] == 0][col]
        s1 = df_active[df_active[TARGET_COL] == 1][col]
        numerical_distributions[col] = {
            "no_disease": s0.tolist(),
            "heart_disease": s1.tolist(),
            "stats": {
                "no_disease_median": round(float(s0.median()), 2) if len(s0) else 0.0,
                "heart_disease_median": (
                    round(float(s1.median()), 2) if len(s1) else 0.0
                ),
                "no_disease_mean": round(float(s0.mean()), 2) if len(s0) else 0.0,
                "heart_disease_mean": round(float(s1.mean()), 2) if len(s1) else 0.0,
            },
        }

    # Categorical distributions split by target with clinical labels
    categorical_distributions = {}
    for col, mapping in CATEGORICAL_LABELS.items():
        rows = []
        for code, label in mapping.items():
            subset = df_active[df_active[col] == code]
            c0 = int((subset[TARGET_COL] == 0).sum())
            c1 = int((subset[TARGET_COL] == 1).sum())
            total_cat = c0 + c1
            risk_rate = round((c1 / total_cat) * 100, 1) if total_cat > 0 else 0.0
            rows.append(
                {
                    "code": code,
                    "category": label,
                    "no_disease": c0,
                    "heart_disease": c1,
                    "total": total_cat,
                    "heart_disease_rate": risk_rate,
                }
            )
        categorical_distributions[col] = rows

    # Multivariate scatter records
    scatter_cols = NUMERICAL_FEATURES + [TARGET_COL]
    scatter_df = df_active[scatter_cols].copy()
    scatter_df["status"] = scatter_df[TARGET_COL].map(
        {0: "No Heart Disease (0)", 1: "Heart Disease (1)"}
    )
    scatter_records = scatter_df.drop(columns=[TARGET_COL]).to_dict(orient="records")

    return {
        "dataset_summary": {
            "total_rows": total_rows,
            "unique_rows": unique_rows,
            "active_rows": int(len(df_active)),
            "deduplicated": deduplicate,
            "features_count": len(FEATURE_COLUMNS),
            "no_disease_count": int(target_counts.get(0, 0)),
            "heart_disease_count": int(target_counts.get(1, 0)),
        },
        "model_metrics": model_metrics,
        "correlation_matrix": correlation_matrix,
        "numerical_distributions": numerical_distributions,
        "categorical_distributions": categorical_distributions,
        "scatter_records": scatter_records,
    }


# Run Api :- uvicorn backend.main:app --reload

# Run File :- python backend/main.py
