import json
import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_model():
    try:
        load_dotenv()

        PROJECT_ROOT = Path(__file__).resolve().parent.parent

        DATASET_PATH = (
            PROJECT_ROOT
            / os.getenv("DATASET_DIR", "dataset")
            / os.getenv("DATASET_NAME", "heart.csv")
        )
        MODEL_PATH = (
            PROJECT_ROOT
            / os.getenv("MODEL_DIR", "model_dir")
            / os.getenv("MODEL_NAME", "heart_disease_prediction_model.joblib")
        )
        METRICS_PATH = MODEL_PATH.parent / "model_metrics.json"
        LOG_PATH = (
            PROJECT_ROOT
            / os.getenv("LOG_DIR", "logs")
            / os.getenv("LOG_NAME", "app.log")
        )

        TARGET_COL = os.getenv("TARGET_COL", "target")
        TEST_SIZE = float(os.getenv("TEST_SIZE", 0.15))
        RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(LOG_PATH)],
        )

        # Load data
        df = pd.read_csv(DATASET_PATH)
        logging.info(f"Dataset loaded with shape: {df.shape}")

        # Separate X and y
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]

        # Create a signature for each feature row to prevent duplicate leakage to test set
        row_signature = pd.util.hash_pandas_object(X, index=False)

        # Group-based split (same logic as notebook)
        gss = GroupShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        train_idx, test_idx = next(gss.split(X, y, groups=row_signature))

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        logging.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

        # Best params from notebook tuning
        best_rf = RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            bootstrap=True,
            ccp_alpha=0.0017,
            max_depth=5,
            max_features="sqrt",
            max_samples=0.6,
            min_samples_leaf=11,
            min_samples_split=30,
            n_estimators=1119,
        )

        # Keep scaler in pipeline to match notebook structure
        pipeline = Pipeline(steps=[("scaler", StandardScaler()), ("model", best_rf)])

        pipeline.fit(X_train, y_train)
        logging.info("Model training completed")

        # Evaluation
        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        train_recall = recall_score(y_train, y_train_pred)
        test_recall = recall_score(y_test, y_test_pred)

        train_f1 = f1_score(y_train, y_train_pred)
        test_f1 = f1_score(y_test, y_test_pred)

        cm = confusion_matrix(y_test, y_test_pred).tolist()

        importances = pipeline.named_steps["model"].feature_importances_
        feature_importances = sorted(
            [
                {"feature": col, "importance": round(float(imp), 4)}
                for col, imp in zip(X.columns.tolist(), importances)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

        logging.info(
            f"Train Accuracy: {train_acc:.4f} | Recall: {train_recall:.4f} | F1: {train_f1:.4f}"
        )
        logging.info(
            f"Test  Accuracy: {test_acc:.4f} | Recall: {test_recall:.4f} | F1: {test_f1:.4f}"
        )
        logging.info(
            "Train Classification Report:\n"
            + classification_report(y_train, y_train_pred)
        )
        logging.info(
            "Test Classification Report:\n" + classification_report(y_test, y_test_pred)
        )

        # Save trained model
        dump(pipeline, MODEL_PATH)
        logging.info(f"Model saved to: {MODEL_PATH}")

        # Save metrics for /insights endpoint
        metrics_payload = {
            "model_name": "RandomForestClassifier",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_accuracy": round(float(train_acc), 4),
            "test_accuracy": round(float(test_acc), 4),
            "train_recall": round(float(train_recall), 4),
            "test_recall": round(float(test_recall), 4),
            "train_f1": round(float(train_f1), 4),
            "test_f1": round(float(test_f1), 4),
            "confusion_matrix": cm,
            "feature_importances": feature_importances,
        }
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)
        logging.info(f"Metrics saved to: {METRICS_PATH}")

        logging.info("Training Script Completed")

    except Exception as e:
        print(f"Training failed: {e}")
        logging.exception(f"Training Script Failed: {e}")
        raise


if __name__ == "__main__":
    train_model()

# Run File :- python backend/training.py

# Run & Test

# FastAPI backend restart karein: uvicorn backend.main:app --reload

# Streamlit chalayein: streamlit run frontend/app.py
