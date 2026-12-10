```markdown
# ❤️‍🩹 MedBuddy.ML – Heart Disease Prediction

MedBuddy.ML is a full-stack Machine Learning web application designed to estimate heart disease risk from clinical patient parameters. It pairs a tuned **Random Forest** classification pipeline with a **FastAPI** backend and a 4-tab **Streamlit** dashboard, deployed on **Render** and **Streamlit Community Cloud**.

> **Disclaimer:** MedBuddy.ML is intended for educational, research, and preliminary screening support only. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 🎯 Problem Statement

Cardiovascular disease requires timely risk assessment across multiple clinical indicators—such as age, resting blood pressure, serum cholesterol, chest pain type, maximum heart rate achieved, exercise-induced angina, ST depression (`oldpeak`), major vessels (`ca`), and thalassemia (`thal`). Evaluating these variables manually can be time-consuming during preliminary screening.

**MedBuddy.ML** addresses this by:
1. Training a leakage-aware **Random Forest** classifier on `heart.csv` using group-based train/test splitting (`GroupShuffleSplit`) and `StandardScaler` inside a `scikit-learn` pipeline[cite: 3, 5].
2. Exposing single-patient predictions, batch CSV scoring, screening history, and dataset/model insights through a **FastAPI** REST service[cite: 1].
3. Providing an interactive **Streamlit** interface with a custom medical header, live API status indicator, batch CSV export, SQLite screening logs, and visual analytics[cite: 4].

---

## 📊 Dataset Description

The model is trained on `heart.csv` (**1,025 rows, 14 columns**: 13 clinical input features and 1 binary target column)[cite: 5]. The dataset contains no missing values and is nearly balanced across target classes (~51.3% positive, ~48.7% negative), with duplicate clinical records handled via group-based splitting so identical feature rows do not leak across train and test sets[cite: 3, 5].

### 🔍 Dataset Features

| Feature | Description | Type |
| :--- | :--- | :--- |
| `age` | Age of the patient (in years) | Numerical[cite: 5] |
| `sex` | Sex of the patient (`1` = Male, `0` = Female) | Categorical[cite: 5] |
| `cp` | Chest pain type (`0`–`3`) | Categorical[cite: 5] |
| `trestbps` | Resting blood pressure (in mm Hg) | Numerical[cite: 5] |
| `chol` | Serum cholesterol level (in mg/dl) | Numerical[cite: 5] |
| `fbs` | Fasting blood sugar > 120 mg/dl (`1` = True, `0` = False) | Categorical[cite: 5] |
| `restecg` | Resting electrocardiographic results (`0`–`2`) | Categorical[cite: 5] |
| `thalach` | Maximum heart rate achieved | Numerical[cite: 5] |
| `exang` | Exercise-induced angina (`1` = Yes, `0` = No) | Categorical[cite: 5] |
| `oldpeak` | ST depression induced by exercise relative to rest | Numerical[cite: 5] |
| `slope` | Slope of the peak exercise ST segment (`0`–`2`) | Categorical[cite: 5] |
| `ca` | Number of major vessels colored by fluoroscopy (`0`–`4`) | Numerical[cite: 5] |
| `thal` | Thalassemia status (`0` = Normal, `1` = Fixed defect, `2` = Reversible defect, `3` = Unknown) | Categorical[cite: 5] |
| `target` | Heart disease presence (`1` = Disease, `0` = No disease) | Target[cite: 5] |

Categorical columns are already numerically encoded in `heart.csv`[cite: 5].

---

## 🚀 Features

* **Single Patient Risk Prediction:** Enter all 13 clinical features to receive a binary classification (`0` / `1`), positive-class probability score, and diagnosis status[cite: 1, 4].
* **Batch CSV Prediction:** Upload a CSV containing the 13 required clinical features, view summary counts, and download a CSV enriched with `prediction`, `probability`, and `diagnosis` columns.
* **Prediction History & Analytics (SQLite):** Automatically logs single and batch predictions with timestamps, computes screening totals and high-risk percentages, displays a breakdown chart, supports filtering by source (`single` / `batch`), and allows clearing history.
* **Data & Model Insights Dashboard:** Displays Random Forest test metrics (Accuracy, Recall, F1-Score), feature importances, age-group vs. heart disease distribution, and a test-set confusion matrix.
* **Live API Health & REST Endpoints:** Includes `/health`, `/predict-heart-disease`, `/predict-batch`, `/history`, `/insights`, and interactive Swagger UI at `/docs`[cite: 1].

---

## 🛠️ Technologies Used

* **Language & Data Science:** Python, Pandas, NumPy, SciPy
* **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `Pipeline`, `StandardScaler`, `GroupShuffleSplit`, `StratifiedGroupKFold`, `RandomizedSearchCV`), Joblib, XGBoost (notebook experimentation)[cite: 5]
* **Backend & Persistence:** FastAPI, Uvicorn, Pydantic, `python-multipart`, `python-dotenv`, SQLite
* **Frontend & Visualization:** Streamlit, Plotly, Requests
* **Cloud Hosting:** Render (Backend API), Streamlit Community Cloud (Frontend UI)

---

## 📁 Project Structure

```text
ml-med-buddy/
├── backend/
│   ├── __init__.py
│   ├── database.py          # SQLite persistence & screening summary queries
│   ├── main.py              # FastAPI routes & CORS configuration
│   ├── predictor.py         # Cached model loader, single & batch inference
│   └── training.py          # Training pipeline & model_metrics.json export
├── Frontend/
│   └── app.py               # 4-tab Streamlit web application
├── dataset/
│   └── heart.csv            # Heart disease dataset (1,025 rows)[cite: 5]
├── model_dir/
│   ├── heart_disease_prediction_model.joblib
│   └── model_metrics.json
├── logs/
│   ├── app.log
│   └── predictions.db       # SQLite database (auto-created at runtime)
├── notebook_files/
│   └── 17_1_med_buddy_ml_notebook.ipynb
├── .env
├── .gitignore
├── env_template.txt
├── requirements.txt
└── README.md

```

---

## 💻 Running Locally

### 1. Clone the Repository

```bash
git clone [https://github.com/Vaghnai123/ml-med-buddy.git](https://github.com/Vaghnai123/ml-med-buddy.git)
cd ml-med-buddy

```

### 2. Configure Environment Variables

Copy `env_template.txt` to `.env` and adjust `API_URL` for local testing if needed:

```env
LOG_DIR=logs
DATASET_DIR=dataset
MODEL_DIR=model_dir

DATASET_NAME=heart.csv
LOG_NAME=app.log
MODEL_NAME=heart_disease_prediction_model.joblib
DB_NAME=predictions.db

TARGET_COL=target
TEST_SIZE=0.15
RANDOM_STATE=42

API_URL=[http://127.0.0.1:8000/predict-heart-disease](http://127.0.0.1:8000/predict-heart-disease)

```

> **Note:** Keep `.env` and `*.db` out of version control. Avoid setting a Windows-specific `PROJECT_ROOT` path if deploying to Linux containers.

### 3. Create Virtual Environment & Install Dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

```

### 4. Train the Model & Generate Metrics

```bash
python backend/training.py

```

### 5. Start the FastAPI Backend

```bash
uvicorn backend.main:app --reload

```

* API Base URL: `http://127.0.0.1:8000`
* Health Check: `http://127.0.0.1:8000/health`
* Swagger Docs: `http://127.0.0.1:8000/docs`

### 6. Start the Streamlit Frontend

Open a second terminal with the virtual environment activated and run:

```bash
streamlit run Frontend/app.py

```

---

## 🌐 Live Deployment

* **Backend API (Render):** `https://ml-med-buddy-api.onrender.com`
* **Swagger Docs:** `https://ml-med-buddy-api.onrender.com/docs`
* **Build Command:** `pip install -r requirements.txt && python backend/training.py`
* **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`


* **Frontend App (Streamlit Community Cloud):** `https://ml-med-buddy-gktr2pbeeebjpfybkrgrz7.streamlit.app/`


* **Main file path:** `Frontend/app.py`


* **Streamlit Secret (`API_URL`):** `https://ml-med-buddy-api.onrender.com/predict-heart-disease`



> On Render's free tier, the backend may spin down during inactivity and take 30–50 seconds on the first request, and local SQLite data may reset across redeploys or container restarts.

```

```
