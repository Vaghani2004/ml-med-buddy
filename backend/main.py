import io
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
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

app = FastAPI(title="Heart Disease Prediction API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize SQLite database on startup
init_db()


# Input schema matching training features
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
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


# Single heart disease prediction endpoint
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


# Batch CSV prediction endpoint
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


# Prediction history endpoints
@app.get("/history")
def fetch_prediction_history(limit: int = Query(default=100, ge=1, le=500)):
    return get_history(limit=limit)


@app.delete("/history")
def delete_prediction_history():
    clear_history()
    return {"status": "cleared"}


# Dataset & model insights endpoint
@app.get("/insights")
def get_data_and_model_insights():
    if not DATASET_PATH.exists():
        raise HTTPException(
            status_code=404, detail="Dataset heart.csv not found on server."
        )

    df = pd.read_csv(DATASET_PATH)

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            model_metrics = json.load(f)
    else:
        X = df[FEATURE_COLUMNS]
        y = df[TARGET_COL]
        row_signature = pd.util.hash_pandas_object(X, index=False)
        gss = GroupShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        train_idx, test_idx = next(gss.split(X, y, groups=row_signature))
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        y_test_pred = model.predict(X_test)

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

    target_counts = df[TARGET_COL].value_counts().to_dict()

    bins = [0, 39, 49, 59, 69, 120]
    labels = ["<40", "40-49", "50-59", "60-69", "70+"]
    age_df = df[["age", TARGET_COL]].copy()
    age_df["age_group"] = pd.cut(age_df["age"], bins=bins, labels=labels)
    grouped = (
        age_df.groupby(["age_group", TARGET_COL], observed=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    age_risk_distribution = [
        {
            "age_group": str(row["age_group"]),
            "no_disease": int(row.get(0, 0)),
            "heart_disease": int(row.get(1, 0)),
        }
        for _, row in grouped.iterrows()
    ]

    return {
        "dataset_summary": {
            "total_rows": int(len(df)),
            "unique_rows": int(len(df.drop_duplicates())),
            "features_count": len(FEATURE_COLUMNS),
            "no_disease_count": int(target_counts.get(0, 0)),
            "heart_disease_count": int(target_counts.get(1, 0)),
        },
        "model_metrics": model_metrics,
        "age_risk_distribution": age_risk_distribution,
    }


# Run Api :- uvicorn backend.main:app --reload

# Run File :- python backend/main.py
