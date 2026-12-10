import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

# Page config MUST be the first Streamlit command
st.set_page_config(page_title="MedBuddy.ML", page_icon="⚕️", layout="wide")

# Load .env for local development
load_dotenv()


def get_api_base_url() -> str:
    api_url = None
    try:
        api_url = st.secrets.get("API_URL")
    except Exception:
        pass

    if not api_url:
        api_url = os.getenv(
            "API_URL", "https://ml-med-buddy-api.onrender.com/predict-heart-disease"
        )

    api_url = api_url.strip().rstrip("/")
    if api_url.endswith("/predict-heart-disease"):
        return api_url[: -len("/predict-heart-disease")]
    return api_url


API_BASE_URL = get_api_base_url()
PREDICT_URL = f"{API_BASE_URL}/predict-heart-disease"
BATCH_URL = f"{API_BASE_URL}/predict-batch"
HISTORY_URL = f"{API_BASE_URL}/history"
INSIGHTS_URL = f"{API_BASE_URL}/insights"

REQUIRED_COLUMNS = [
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


@st.cache_data(ttl=60)
def check_api_health(base_url: str) -> bool:
    try:
        resp = requests.get(f"{base_url}/health", timeout=10)
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False


is_api_online = check_api_health(API_BASE_URL)
status_dot = "#22c55e" if is_api_online else "#f59e0b"
status_text = "API Online" if is_api_online else "API Waking Up"

# ==========================================================
# CUSTOM HEADER & CLEAN WIDE LAYOUT STYLING
# ==========================================================
st.markdown(
    f"""
    <style>
        /* Remove Streamlit's fixed top header bar completely so banner is never clipped */
        header[data-testid="stHeader"] {{
            display: none !important;
        }}
        [data-testid="stToolbar"] {{
            display: none !important;
        }}
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
        }}

        /* Modern Medical Hero Header */
        .med-header {{
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: #ffffff;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            margin-top: 0;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
        }}
        .med-brand {{
            display: flex;
            align-items: center;
            gap: 1rem;
        }}
        .med-icon {{
            font-size: 2rem;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            width: 56px;
            height: 56px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .med-title {{
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0;
            color: #ffffff;
        }}
        .med-subtitle {{
            font-size: 0.95rem;
            color: #cbd5e1;
            margin-top: 0.2rem;
        }}
        .med-badges {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
        }}
        .med-pill {{
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.22);
            padding: 0.42rem 0.9rem;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 500;
            color: #f8fafc;
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
        }}
        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: {status_dot};
            box-shadow: 0 0 8px {status_dot};
            display: inline-block;
        }}

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.25rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-size: 0.96rem;
            font-weight: 600;
            padding-top: 0.5rem;
            padding-bottom: 0.65rem;
        }}
    </style>

    <div class="med-header">
        <div class="med-brand">
            <div class="med-icon">⚕️</div>
            <div>
                <div class="med-title">MedBuddy.ML</div>
                <div class="med-subtitle">AI-Powered Heart Disease Risk Predictor &amp; Clinical Screening Dashboard</div>
            </div>
        </div>
        <div class="med-badges">
            <span class="med-pill">🧠 Random Forest</span>
            <span class="med-pill">🩺 13 Clinical Features</span>
            <span class="med-pill"><span class="status-dot"></span>{status_text}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔍 Single Prediction",
        "📂 Batch CSV Prediction",
        "🕒 Prediction History",
        "📊 Data & Model Insights",
    ]
)

# ==========================================================
# TAB 1 : SINGLE PREDICTION (EXACT ORIGINAL FORM & LAYOUT)
# ==========================================================
with tab1:
    st.subheader("Enter patient details and click **Predict**")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 1, 120, 52)
        sex = st.selectbox("Sex (1 = Male, 0 = Female)", [0, 1])
        cp = st.number_input("Chest Pain Type (cp)", 0, 3, 0)
        trestbps = st.number_input("Resting Blood Pressure", 0, 250, 125)
        chol = st.number_input("Cholesterol", 0, 600, 212)

    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
        restecg = st.number_input("Resting ECG (restecg)", 0, 2, 1)
        thalach = st.number_input("Max Heart Rate (thalach)", 0, 250, 168)
        exang = st.selectbox("Exercise Induced Angina", [0, 1])

    with col3:
        oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 10.0, 1.0)
        slope = st.number_input("Slope", 0, 2, 2)
        ca = st.number_input("Number of Major Vessels (ca)", 0, 4, 0)
        thal = st.number_input("Thal", 0, 3, 2)

    if st.button("🔍 Predict"):
        input_data = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }

        try:
            with st.spinner("Connecting to prediction API..."):
                response = requests.post(PREDICT_URL, json=input_data, timeout=60)

            if response.status_code != 200:
                st.error("Something went wrong. Try again later...")
            else:
                result = response.json()
                prediction = result["prediction"]
                probability = result["probability"]
                diagnosis = result["diagnosis"]

                st.divider()
                st.metric(label="Heart Disease Probability", value=f"{probability:.2f}")

                if prediction == 1:
                    st.error(f"⚠️ Model Prediction : {diagnosis}")
                else:
                    st.success(f"✅ Model Prediction : {diagnosis}")

        except requests.exceptions.RequestException:
            st.error(
                "Failed to connect to the backend server. If Render's free tier is in sleep mode, try again after 30 seconds."
            )

# ==========================================================
# TAB 2: BATCH CSV PREDICTION
# ==========================================================
with tab2:
    st.subheader("Batch Heart Disease Risk Prediction")
    st.caption(
        "Multiple patients ki CSV file upload karein. Required columns : "
        + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
    )

    sample_df = pd.DataFrame(
        [
            {
                "age": 52,
                "sex": 1,
                "cp": 0,
                "trestbps": 125,
                "chol": 212,
                "fbs": 0,
                "restecg": 1,
                "thalach": 168,
                "exang": 0,
                "oldpeak": 1.0,
                "slope": 2,
                "ca": 2,
                "thal": 3,
            },
            {
                "age": 42,
                "sex": 0,
                "cp": 2,
                "trestbps": 120,
                "chol": 209,
                "fbs": 0,
                "restecg": 1,
                "thalach": 173,
                "exang": 0,
                "oldpeak": 0.0,
                "slope": 1,
                "ca": 0,
                "thal": 2,
            },
        ]
    )

    st.download_button(
        label="📄 Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_patients.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            preview_df = pd.read_csv(uploaded_file)
            st.write(f"**Uploaded rows:** {len(preview_df)}")
            st.dataframe(preview_df.head(5), use_container_width=True)

            if st.button("🚀 Run Batch Prediction"):
                files = {
                    "file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")
                }
                with st.spinner("Running batch predictions on server..."):
                    resp = requests.post(BATCH_URL, files=files, timeout=90)

                if resp.status_code != 200:
                    try:
                        err_detail = resp.json().get(
                            "detail", "Batch prediction failed."
                        )
                    except ValueError:
                        err_detail = f"Server returned status code {resp.status_code}."
                    st.error(f"Error: {err_detail}")
                else:
                    batch_data = resp.json()
                    results_df = pd.DataFrame(batch_data["results"])

                    st.divider()
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total Patients", batch_data["total_rows"])
                    m2.metric("High Risk Detected", batch_data["high_risk_count"])
                    m3.metric("No Heart Disease", batch_data["low_risk_count"])

                    st.dataframe(results_df, use_container_width=True)

                    st.download_button(
                        label="⬇️ Download Updated CSV with Predictions",
                        data=results_df.to_csv(index=False).encode("utf-8"),
                        file_name="heart_disease_batch_predictions.csv",
                        mime="text/csv",
                    )
        except requests.exceptions.RequestException:
            st.error("Failed to connect to the backend API. Please try again later.")
        except Exception as e:
            st.error(f"Invalid CSV file: {e}")

# ==========================================================
# TAB 3: PREDICTION HISTORY (SQLITE BACKEND)
# ==========================================================
with tab3:
    st.subheader("Prediction History & Screening Summary")

    btn_col1, btn_col2, _ = st.columns([1, 1, 4])
    with btn_col1:
        st.button("🔄 Refresh History")
    with btn_col2:
        if st.button("🗑️ Clear History"):
            try:
                del_resp = requests.delete(HISTORY_URL, timeout=60)
                if del_resp.status_code == 200:
                    st.success("Prediction history cleared.")
                else:
                    st.error("Failed to clear history.")
            except requests.exceptions.RequestException:
                st.error("Failed to connect to the backend server.")

    try:
        with st.spinner("Loading prediction history..."):
            hist_resp = requests.get(HISTORY_URL, params={"limit": 200}, timeout=60)

        if hist_resp.status_code != 200:
            st.error("History fetch karne mein error aaya.")
        else:
            hist_data = hist_resp.json()
            summary = hist_data["summary"]
            records = hist_data["records"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Screenings", summary["total_screenings"])
            k2.metric("High Risk", summary["high_risk_count"])
            k3.metric("Low Risk", summary["low_risk_count"])
            k4.metric("High-Risk %", f"{summary['high_risk_percentage']:.1f}%")

            if summary["total_screenings"] == 0:
                st.info(
                    "No prediction records have been saved yet. Please make a prediction using Tab 1 or Tab 2."
                )
            else:
                pie_fig = px.pie(
                    names=["Heart Disease Detected", "No Heart Disease Detected"],
                    values=[summary["high_risk_count"], summary["low_risk_count"]],
                    title="High-Risk vs. Low-Risk Summary",
                    hole=0.45,
                    color_discrete_sequence=["#EF553B", "#00CC96"],
                )
                pie_fig.update_layout(height=340, margin=dict(t=45, b=10, l=10, r=10))
                st.plotly_chart(pie_fig, use_container_width=True)

                hist_df = pd.DataFrame(records)
                source_filter = st.selectbox(
                    "Filter by Source", ["All", "single", "batch"]
                )
                if source_filter != "All":
                    hist_df = hist_df[hist_df["source"] == source_filter]

                st.dataframe(hist_df, use_container_width=True)

    except requests.exceptions.RequestException:
        st.error(
            "Failed to fetch history from the backend server. Please refresh and try again later."
        )


# ==========================================================
# TAB 4: DATA & MODEL INSIGHTS
# ==========================================================
@st.cache_data(ttl=300)
def fetch_insights():
    resp = requests.get(INSIGHTS_URL, timeout=60)
    resp.raise_for_status()
    return resp.json()


with tab4:
    st.subheader("Dataset & Random Forest Model Insights")

    try:
        with st.spinner("Loading dataset & model insights..."):
            insights = fetch_insights()

        ds = insights["dataset_summary"]
        mm = insights["model_metrics"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{mm['test_accuracy'] * 100:.2f}%")
        m2.metric("Test Recall", f"{mm['test_recall'] * 100:.2f}%")
        m3.metric("Test F1-Score", f"{mm['test_f1'] * 100:.2f}%")
        m4.metric("Dataset Rows", ds["total_rows"])

        st.divider()

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            fi_df = pd.DataFrame(mm["feature_importances"]).sort_values(
                "importance", ascending=True
            )
            fi_fig = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                title="Feature Importance (Tuned Random Forest)",
                labels={
                    "importance": "Importance Score",
                    "feature": "Clinical Feature",
                },
                color="importance",
                color_continuous_scale="Blues",
            )
            fi_fig.update_layout(height=420, coloraxis_showscale=False)
            st.plotly_chart(fi_fig, use_container_width=True)

        with chart_col2:
            age_df = pd.DataFrame(insights["age_risk_distribution"])
            age_melted = age_df.melt(
                id_vars="age_group",
                value_vars=["no_disease", "heart_disease"],
                var_name="Status",
                value_name="Patient Count",
            )
            age_melted["Status"] = age_melted["Status"].map(
                {
                    "no_disease": "No Heart Disease (0)",
                    "heart_disease": "Heart Disease (1)",
                }
            )
            age_fig = px.bar(
                age_melted,
                x="age_group",
                y="Patient Count",
                color="Status",
                barmode="group",
                title="Age Group vs. Heart Disease Risk Distribution",
                labels={"age_group": "Age Group (Years)"},
                color_discrete_map={
                    "No Heart Disease (0)": "#00CC96",
                    "Heart Disease (1)": "#EF553B",
                },
            )
            age_fig.update_layout(height=420)
            st.plotly_chart(age_fig, use_container_width=True)

        # Confusion Matrix centered below
        cm = mm["confusion_matrix"]
        cm_fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted : No Disease (0)", "Predicted : Heart Disease (1)"],
                y=["Actual : No Disease (0)", "Actual : Heart Disease (1)"],
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 18},
                colorscale="Teal",
            )
        )
        cm_fig.update_layout(
            title="Confusion Matrix (GroupShuffleSplit Test Set)",
            height=380,
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(cm_fig, use_container_width=True)

    except requests.exceptions.RequestException:
        st.error(
            "Failed to load Insights API. Please check whether the Render backend is live."
        )
