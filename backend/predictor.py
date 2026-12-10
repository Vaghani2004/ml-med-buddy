import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from joblib import load

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / os.getenv("MODEL_DIR", "model_dir")
    / os.getenv("MODEL_NAME", "heart_disease_prediction_model.joblib")
)
LOG_PATH = (
    PROJECT_ROOT / os.getenv("LOG_DIR", "logs") / os.getenv("LOG_NAME", "app.log")
)

LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_PATH)],
)

FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Run `python backend/training.py` first."
    )

# Load the trained model only once (module-level cache)
model = load(MODEL_PATH)
logging.info("Model loaded successfully.")


def predict(input_data: dict) -> dict:
    df = pd.DataFrame([input_data])[FEATURE_COLUMNS]

    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])

    logging.info(
        f"Model provided a prediction: {prediction}, probability: {probability:.4f}"
    )

    return {"prediction": prediction, "probability": probability}


def predict_batch(df: pd.DataFrame) -> list[dict]:
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    features_df = df[FEATURE_COLUMNS].reset_index(drop=True).copy()

    # Ensure all required columns are valid numeric values
    for col in FEATURE_COLUMNS:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce")

    if features_df.isna().any().any():
        raise ValueError(
            "Uploaded CSV contains missing or non-numeric values in required columns."
        )

    predictions = model.predict(features_df)
    probabilities = model.predict_proba(features_df)[:, 1]

    results = []
    for row_dict, pred, prob in zip(
        features_df.to_dict(orient="records"), predictions, probabilities
    ):
        pred_int = int(pred)
        prob_float = round(float(prob), 4)
        diagnosis = (
            "Heart Disease Detected" if pred_int == 1 else "No Heart Disease Detected"
        )
        row_dict["prediction"] = pred_int
        row_dict["probability"] = prob_float
        row_dict["diagnosis"] = diagnosis
        results.append(row_dict)

    logging.info(f"Batch prediction completed for {len(results)} records.")
    return results


def get_feature_importances() -> list[dict]:
    estimator = model.named_steps["model"]
    importances = estimator.feature_importances_
    return sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(FEATURE_COLUMNS, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )


# example usage
# sample_input = {
#     "age": 52,
#     "sex": 1,
#     "cp": 0,
#     "trestbps": 125,
#     "chol": 212,
#     "fbs": 0,
#     "restecg": 1,
#     "thalach": 168,
#     "exang": 0,
#     "oldpeak": 1.0,
#     "slope": 2,
#     "ca": 0,
#     "thal": 2
# }
# result = predict(input_data=sample_input)
# print(result)

# Run File :- python backend/predictor.py
