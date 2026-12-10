import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = (
    PROJECT_ROOT / os.getenv("LOG_DIR", "logs") / os.getenv("DB_NAME", "predictions.db")
)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

IST = timezone(timedelta(hours=5, minutes=30))


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _get_connection()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                age INTEGER,
                sex INTEGER,
                cp INTEGER,
                trestbps REAL,
                chol REAL,
                fbs INTEGER,
                restecg INTEGER,
                thalach REAL,
                exang INTEGER,
                oldpeak REAL,
                slope INTEGER,
                ca INTEGER,
                thal INTEGER,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                diagnosis TEXT NOT NULL
            )
            """)
        conn.commit()
    finally:
        conn.close()


def save_prediction(
    input_data: dict,
    prediction: int,
    probability: float,
    diagnosis: str,
    source: str = "single",
) -> None:
    timestamp = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    conn = _get_connection()
    try:
        conn.execute(
            """
            INSERT INTO predictions (
                timestamp, source, age, sex, cp, trestbps, chol, fbs,
                restecg, thalach, exang, oldpeak, slope, ca, thal,
                prediction, probability, diagnosis
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                source,
                int(input_data["age"]),
                int(input_data["sex"]),
                int(input_data["cp"]),
                float(input_data["trestbps"]),
                float(input_data["chol"]),
                int(input_data["fbs"]),
                int(input_data["restecg"]),
                float(input_data["thalach"]),
                int(input_data["exang"]),
                float(input_data["oldpeak"]),
                int(input_data["slope"]),
                int(input_data["ca"]),
                int(input_data["thal"]),
                int(prediction),
                round(float(probability), 4),
                diagnosis,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def save_batch_predictions(records: list[dict]) -> None:
    timestamp = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        (
            timestamp,
            "batch",
            int(r["age"]),
            int(r["sex"]),
            int(r["cp"]),
            float(r["trestbps"]),
            float(r["chol"]),
            int(r["fbs"]),
            int(r["restecg"]),
            float(r["thalach"]),
            int(r["exang"]),
            float(r["oldpeak"]),
            int(r["slope"]),
            int(r["ca"]),
            int(r["thal"]),
            int(r["prediction"]),
            round(float(r["probability"]), 4),
            r["diagnosis"],
        )
        for r in records
    ]
    conn = _get_connection()
    try:
        conn.executemany(
            """
            INSERT INTO predictions (
                timestamp, source, age, sex, cp, trestbps, chol, fbs,
                restecg, thalach, exang, oldpeak, slope, ca, thal,
                prediction, probability, diagnosis
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def get_history(limit: int = 100) -> dict:
    conn = _get_connection()
    try:
        summary_row = conn.execute("""
            SELECT
                COUNT(*) AS total_screenings,
                COALESCE(SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END), 0) AS high_risk_count,
                COALESCE(SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END), 0) AS low_risk_count,
                COALESCE(AVG(probability), 0.0) AS avg_probability
            FROM predictions
            """).fetchone()

        rows = conn.execute(
            """
            SELECT * FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    total = summary_row["total_screenings"]
    high_risk = summary_row["high_risk_count"]
    low_risk = summary_row["low_risk_count"]

    return {
        "summary": {
            "total_screenings": total,
            "high_risk_count": high_risk,
            "low_risk_count": low_risk,
            "high_risk_percentage": (
                round((high_risk / total) * 100, 2) if total > 0 else 0.0
            ),
            "avg_probability": round(float(summary_row["avg_probability"]), 4),
        },
        "records": [dict(row) for row in rows],
    }


def clear_history() -> None:
    conn = _get_connection()
    try:
        conn.execute("DELETE FROM predictions")
        conn.commit()
    finally:
        conn.close()
