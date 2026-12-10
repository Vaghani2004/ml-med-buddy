# ❤️‍🩹 MedBuddy.ML – Heart Disease Prediction

MedBuddy.ML is a full-stack Machine Learning web application designed to estimate heart disease risk using clinical patient parameters. It combines a Random Forest classification model with a FastAPI backend and an interactive Streamlit dashboard.

The application is deployed using **Render** (Backend API) and **Streamlit Community Cloud** (Frontend).

> **Disclaimer :** MedBuddy.ML is developed for educational, research, and preliminary screening support only. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 🎯 Problem Statement

Cardiovascular diseases are among the major health concerns worldwide. Early risk assessment is important for identifying individuals who may require further medical evaluation.

Heart disease risk assessment involves several clinical parameters, including age, blood pressure, cholesterol, chest pain type, maximum heart rate, and other medical indicators.

**MedBuddy.ML** aims to simplify preliminary heart disease risk estimation using Machine Learning.

The application provides:

1. A Random Forest classification model trained on the `heart.csv` dataset.
2. Individual patient heart disease risk predictions.
3. Batch predictions using CSV file uploads.
4. Prediction history and analytics using SQLite.
5. Dataset and Machine Learning model insights through an interactive dashboard.

---

## 📊 Dataset Description

The model is trained using the `heart.csv` dataset.

<<<<<<< HEAD
| Dataset Information | Details |
|---|---|
| Dataset Name | Heart Disease Dataset |
| Total Records | 1,025 |
| Total Columns | 14 |
| Input Features | 13 |
| Target Column | 1 |
| Missing Values | None |
| Target Type | Binary Classification |
=======
| Dataset Information | Details               |
| ------------------- | --------------------- |
| Dataset Name        | Heart Disease Dataset |
| Total Records       | 1,025                 |
| Total Columns       | 14                    |
| Input Features      | 13                    |
| Target Column       | 1                     |
| Missing Values      | None                  |
| Target Type         | Binary Classification |
>>>>>>> 5ee583f ( changes)

The dataset contains 13 clinical input features and one target column representing the presence or absence of heart disease.

### 🔍 Dataset Features

<<<<<<< HEAD
| Feature | Description | Type |
|---|---|---|
| `age` | Age of the patient in years | Numerical |
| `sex` | 1 = Male, 0 = Female | Categorical |
| `cp` | Chest pain type (0–3) | Categorical |
| `trestbps` | Resting blood pressure (mm Hg) | Numerical |
| `chol` | Serum cholesterol level (mg/dl) | Numerical |
| `fbs` | Fasting blood sugar above 120 mg/dl | Categorical |
| `restecg` | Resting electrocardiographic results | Categorical |
| `thalach` | Maximum heart rate achieved | Numerical |
| `exang` | Exercise-induced angina | Categorical |
| `oldpeak` | ST depression induced by exercise | Numerical |
| `slope` | Slope of the peak exercise ST segment | Categorical |
| `ca` | Number of major vessels colored by fluoroscopy | Numerical |
| `thal` | Thalassemia status | Categorical |
| `target` | 1 = Heart Disease, 0 = No Heart Disease | Target |
=======
| Feature    | Description                                    | Type        |
| ---------- | ---------------------------------------------- | ----------- |
| `age`      | Age of the patient in years                    | Numerical   |
| `sex`      | 1 = Male, 0 = Female                           | Categorical |
| `cp`       | Chest pain type (0–3)                          | Categorical |
| `trestbps` | Resting blood pressure (mm Hg)                 | Numerical   |
| `chol`     | Serum cholesterol level (mg/dl)                | Numerical   |
| `fbs`      | Fasting blood sugar above 120 mg/dl            | Categorical |
| `restecg`  | Resting electrocardiographic results           | Categorical |
| `thalach`  | Maximum heart rate achieved                    | Numerical   |
| `exang`    | Exercise-induced angina                        | Categorical |
| `oldpeak`  | ST depression induced by exercise              | Numerical   |
| `slope`    | Slope of the peak exercise ST segment          | Categorical |
| `ca`       | Number of major vessels colored by fluoroscopy | Numerical   |
| `thal`     | Thalassemia status                             | Categorical |
| `target`   | 1 = Heart Disease, 0 = No Heart Disease        | Target      |
>>>>>>> 5ee583f ( changes)

---

## 🚀 Features

### 1. ❤️ Single Patient Prediction
<<<<<<< HEAD
=======

>>>>>>> 5ee583f ( changes)
- Enter 13 clinical parameters of a patient.
- Predict the possibility of heart disease.
- Display the prediction result.
- Show the positive-class probability score.
- Display the diagnosis status.

### 2. 📁 Batch CSV Prediction
<<<<<<< HEAD
=======

>>>>>>> 5ee583f ( changes)
- Upload a CSV file containing patient records.
- Process multiple patient predictions.
- Display prediction summaries.
- Download the prediction results as a CSV file.
- Include prediction, probability, and diagnosis columns.

### 3. 📜 Prediction History & Analytics
<<<<<<< HEAD
=======

>>>>>>> 5ee583f ( changes)
- Store prediction records using SQLite.
- Maintain timestamps for predictions.
- Display total screening records.
- Calculate high-risk percentages.
- Filter records by single or batch prediction source.
- Display prediction analytics through charts.
- Clear previous prediction history.

### 4. 📊 Data & Model Insights
<<<<<<< HEAD
=======

>>>>>>> 5ee583f ( changes)
- Display model performance metrics.
- Show Accuracy, Recall, and F1-Score.
- Visualize feature importance.
- Display age-group-wise heart disease distribution.
- Show the confusion matrix.

### 5. ⚡ Live API Status & REST API
<<<<<<< HEAD
=======

>>>>>>> 5ee583f ( changes)
- Display live backend API status.
- Connect the Streamlit frontend with FastAPI.
- Support individual and batch predictions.
- Provide interactive API documentation through Swagger UI.

---

## 🤖 Machine Learning Model

MedBuddy.ML uses the **Random Forest Classifier** to predict heart disease risk.

### Model Training Process

1. Load the heart disease dataset using Pandas.
2. Separate input features and target variables.
3. Handle duplicate clinical records using group-based splitting.
4. Split the dataset into training and testing sets.
5. Apply StandardScaler using a Scikit-learn Pipeline.
6. Train the Random Forest classification model.
7. Evaluate model performance using appropriate classification metrics.
8. Save the trained model using Joblib.

### Machine Learning Techniques

- Random Forest Classifier
- StandardScaler
- Scikit-learn Pipeline
- GroupShuffleSplit
- StratifiedGroupKFold
- RandomizedSearchCV
- Model Evaluation

---

## 🛠️ Technologies Used

<<<<<<< HEAD
| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn, Random Forest |
| Model Experimentation | XGBoost |
| Model Storage | Joblib |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Data Visualization | Plotly |
| Database | SQLite |
| API Communication | REST API, Requests |
| Configuration | Python-dotenv |
| Deployment | Render, Streamlit Community Cloud |
=======
| Category              | Technologies                      |
| --------------------- | --------------------------------- |
| Programming Language  | Python                            |
| Data Processing       | Pandas, NumPy, SciPy              |
| Machine Learning      | Scikit-learn, Random Forest       |
| Model Experimentation | XGBoost                           |
| Model Storage         | Joblib                            |
| Backend               | FastAPI, Uvicorn                  |
| Frontend              | Streamlit                         |
| Data Visualization    | Plotly                            |
| Database              | SQLite                            |
| API Communication     | REST API, Requests                |
| Configuration         | Python-dotenv                     |
| Deployment            | Render, Streamlit Community Cloud |
>>>>>>> 5ee583f ( changes)

---

## 🏗️ System Architecture

The application follows a full-stack Machine Learning architecture.

1. **Frontend :** Streamlit collects patient information and displays prediction results.
2. **Backend :** FastAPI receives requests and processes prediction operations.
3. **Machine Learning Model :** The trained Random Forest model generates predictions.
4. **Database :** SQLite stores screening history and prediction records.
5. **Deployment :** Render hosts the backend API, while Streamlit Community Cloud hosts the frontend.

---

## 📂 Project Structure

```text
ml-med-buddy/
│
├── backend/
│   ├── __init__.py
│   ├── database.py
│   ├── main.py
│   ├── predictor.py
│   └── training.py
│
├── Frontend/
│   └── app.py
│
├── dataset/
│   └── heart.csv
│
├── model_dir/
│   ├── heart_disease_prediction_model.joblib
│   └── model_metrics.json
│
├── logs/
│   ├── app.log
│   └── predictions.db
│
├── notebook_files/
│   └── 17_1_med_buddy_ml_notebook.ipynb
│
├── .env
├── .gitignore
├── env_template.txt
├── requirements.txt
└── README.md
```

---

## 🔗 API Endpoints

The FastAPI backend provides the following REST API endpoints:

<<<<<<< HEAD
| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Check backend API status |
| `/predict-heart-disease` | POST | Predict individual patient risk |
| `/predict-batch` | POST | Perform batch CSV predictions |
| `/history` | GET | Retrieve prediction history |
| `/insights` | GET | Retrieve dataset and model insights |
| `/docs` | GET | Open interactive Swagger API documentation |
=======
| Endpoint                 | Method | Description                                |
| ------------------------ | ------ | ------------------------------------------ |
| `/health`                | GET    | Check backend API status                   |
| `/predict-heart-disease` | POST   | Predict individual patient risk            |
| `/predict-batch`         | POST   | Perform batch CSV predictions              |
| `/history`               | GET    | Retrieve prediction history                |
| `/insights`              | GET    | Retrieve dataset and model insights        |
| `/docs`                  | GET    | Open interactive Swagger API documentation |
>>>>>>> 5ee583f ( changes)

---

## 🌐 Live Project Links

- **GitHub Repository :** https://github.com/Vaghani2004/ml-med-buddy
- **Backend API :** https://ml-med-buddy.onrender.com
- **Backend Health Check :** https://ml-med-buddy.onrender.com/health

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Vaghani2004/ml-med-buddy.git
```

### 2. Navigate to the Project Directory

```bash
cd ml-med-buddy
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell :**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Backend

```bash
uvicorn backend.main:app --reload
```

Backend API:

```text
http://127.0.0.1:8000
```

Swagger Documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Run the Frontend

Open another terminal and run:

```bash
streamlit run Frontend/app.py
```

The Streamlit application will open in your browser.

---

## 📈 Model Evaluation

The Random Forest model is evaluated using the following performance metrics :-

<<<<<<< HEAD
| Metric | Description |
|---|---|
| Accuracy | Measures the overall correctness of predictions. |
| Recall | Measures how many actual positive cases are correctly identified. |
| F1-Score | Represents the balance between precision and recall. |
| Confusion Matrix | Shows correct and incorrect classification results. |
=======
| Metric           | Description                                                       |
| ---------------- | ----------------------------------------------------------------- |
| Accuracy         | Measures the overall correctness of predictions.                  |
| Recall           | Measures how many actual positive cases are correctly identified. |
| F1-Score         | Represents the balance between precision and recall.              |
| Confusion Matrix | Shows correct and incorrect classification results.               |
>>>>>>> 5ee583f ( changes)

Actual performance values are available in the generated `model_metrics.json` file.

---

## 👨‍💻 Author

**Jil Vaghani**

GitHub : [@Vaghani2004](https://github.com/Vaghani2004)

---

## 📜 License

This project is developed for educational and research purposes.
