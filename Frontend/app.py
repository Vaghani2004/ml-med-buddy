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

FEATURE_DISPLAY_NAMES = {
    "cp": "Chest Pain Type (cp)",
    "thalach": "Max Heart Rate Achieved (thalach)",
    "oldpeak": "ST Depression Induced by Exercise (oldpeak)",
    "ca": "Number of Major Vessels (ca)",
    "thal": "Thalassemia Status (thal)",
    "age": "Patient Age in Years (age)",
    "chol": "Serum Cholesterol in mg/dl (chol)",
    "trestbps": "Resting Blood Pressure in mm Hg (trestbps)",
    "sex": "Biological Sex (sex)",
    "exang": "Exercise-Induced Angina (exang)",
    "slope": "Peak Exercise ST Slope (slope)",
    "restecg": "Resting ECG Results (restecg)",
    "fbs": "Fasting Blood Sugar > 120 mg/dl (fbs)",
}

NUMERICAL_DISPLAY_NAMES = {
    "age": "Age (Years)",
    "trestbps": "Resting BP (mm Hg)",
    "chol": "Cholesterol (mg/dl)",
    "thalach": "Max Heart Rate (bpm)",
    "oldpeak": "ST Depression (oldpeak)",
    "ca": "Major Vessels (ca)",
}

COLOR_HIGH_RISK = "#ef4444"
COLOR_LOW_RISK = "#10b981"


def style_chart(fig: go.Figure, height: int = 350) -> go.Figure:
    """Apply clean, theme-friendly layout styling to Plotly charts."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12),
        title=dict(font=dict(size=15), x=0.0, xanchor="left"),
        margin=dict(t=48, b=24, l=16, r=16),
        hoverlabel=dict(font_size=12),
    )
    return fig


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

        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.25rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-size: 0.96rem;
            font-weight: 600;
            padding-top: 0.5rem;
            padding-bottom: 0.65rem;
        }}

        /* Subtle KPI Metric Cards */
        [data-testid="stMetric"] {{
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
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
# TAB 1: SINGLE PREDICTION (EXACT ORIGINAL FORM & LAYOUT)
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
                "Unable to connect to the backend server. If the Render free tier is in sleep mode, please try again after 30 seconds."
            )

# ==========================================================
# TAB 2: BATCH CSV PREDICTION (UPGRADED UI)
# ==========================================================
with tab2:
    st.subheader("Batch Heart Disease Risk Prediction")
    st.caption(
        "Upload a CSV file containing multiple patient records for bulk screening."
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

    up_col1, up_col2 = st.columns([2.2, 1], gap="large")
    with up_col1:
        uploaded_file = st.file_uploader(
            "Upload patient CSV file",
            type=["csv"],
            help="Must contain all 13 clinical feature columns.",
        )
    with up_col2:
        with st.container(border=True):
            st.markdown("**Need a template?**")
            st.caption("Download a ready-to-use CSV with the exact 13 required columns.")
            st.download_button(
                label="📄 Download Sample CSV",
                data=sample_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_patients.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with st.expander("View required CSV columns (13 features)"):
        st.markdown(", ".join(f"`{c}`" for c in REQUIRED_COLUMNS))

    if uploaded_file is not None:
        try:
            preview_df = pd.read_csv(uploaded_file)
            missing_cols = [c for c in REQUIRED_COLUMNS if c not in preview_df.columns]

            if missing_cols:
                st.error(
                    f"Missing required column(s): {', '.join(f'`{c}`' for c in missing_cols)}"
                )
            else:
                st.info(
                    f"Loaded **{len(preview_df):,}** patient rows. Showing first 5 rows:"
                )
                st.dataframe(preview_df.head(5), width="stretch")

                if st.button(
                    "🚀 Run Batch Prediction",
                    type="primary",
                    use_container_width=True,
                ):
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "text/csv",
                        )
                    }
                    with st.spinner("Running batch predictions on server..."):
                        resp = requests.post(BATCH_URL, files=files, timeout=90)

                    if resp.status_code != 200:
                        try:
                            err_detail = resp.json().get(
                                "detail", "Batch prediction failed."
                            )
                        except ValueError:
                            err_detail = (
                                f"Server returned status code {resp.status_code}."
                            )
                        st.error(f"Error: {err_detail}")
                    else:
                        batch_data = resp.json()
                        results_df = pd.DataFrame(batch_data["results"])
                        total_rows = batch_data["total_rows"]
                        high_cnt = batch_data["high_risk_count"]
                        low_cnt = batch_data["low_risk_count"]
                        high_pct = (high_cnt / total_rows * 100) if total_rows else 0.0

                        st.divider()
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total Patients", f"{total_rows:,}")
                        m2.metric("High Risk Detected", f"{high_cnt:,}")
                        m3.metric("No Heart Disease", f"{low_cnt:,}")
                        m4.metric("High-Risk Share", f"{high_pct:.1f}%")

                        st.dataframe(results_df, width="stretch")

                        st.download_button(
                            label="⬇️ Download Updated CSV with Predictions",
                            data=results_df.to_csv(index=False).encode("utf-8"),
                            file_name="heart_disease_batch_predictions.csv",
                            mime="text/csv",
                            type="primary",
                        )
        except requests.exceptions.RequestException:
            st.error(
                "The backend API is currently unreachable. Please try again in a moment."
            )
        except Exception as e:
            st.error(f"Could not parse CSV file: {e}")

# ==========================================================
# TAB 3: PREDICTION HISTORY (UPGRADED UI)
# ==========================================================
with tab3:
    h_head_l, h_head_r = st.columns([3, 1.5])
    with h_head_l:
        st.subheader("Prediction History & Screening Analytics")
        st.caption("Recent single and batch predictions stored on the backend.")
    with h_head_r:
        act1, act2 = st.columns(2)
        with act1:
            st.button("🔄 Refresh", use_container_width=True)
        with act2:
            with st.popover("🗑️ Clear", use_container_width=True):
                st.warning("This permanently deletes all saved prediction records.")
                if st.button(
                    "Confirm Delete",
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        del_resp = requests.delete(HISTORY_URL, timeout=60)
                        if del_resp.status_code == 200:
                            st.success("Prediction history cleared.")
                            st.rerun()
                        else:
                            st.error("Failed to clear history.")
                    except requests.exceptions.RequestException:
                        st.error("Could not connect to the backend server.")

    try:
        with st.spinner("Loading prediction history..."):
            hist_resp = requests.get(HISTORY_URL, params={"limit": 200}, timeout=60)

        if hist_resp.status_code != 200:
            st.error("Could not fetch prediction history from the server.")
        else:
            hist_data = hist_resp.json()
            summary = hist_data["summary"]
            records = hist_data["records"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Screenings", f"{summary['total_screenings']:,}")
            k2.metric("High Risk", f"{summary['high_risk_count']:,}")
            k3.metric("Low Risk", f"{summary['low_risk_count']:,}")
            k4.metric("High-Risk %", f"{summary['high_risk_percentage']:.1f}%")

            if summary["total_screenings"] == 0:
                st.info(
                    "No prediction records found yet. Run a prediction in Tab 1 or Tab 2 to populate this dashboard."
                )
            else:
                hist_df = pd.DataFrame(records)
                st.write("")

                h_col1, h_col2 = st.columns(2, gap="medium")
                with h_col1:
                    with st.container(border=True):
                        pie_fig = px.pie(
                            names=[
                                "Heart Disease Detected",
                                "No Heart Disease Detected",
                            ],
                            values=[
                                summary["high_risk_count"],
                                summary["low_risk_count"],
                            ],
                            title="High-Risk vs. Low-Risk Split",
                            hole=0.52,
                            color_discrete_sequence=[COLOR_HIGH_RISK, COLOR_LOW_RISK],
                        )
                        pie_fig.update_layout(
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=-0.15,
                                xanchor="center",
                                x=0.5,
                            )
                        )
                        st.plotly_chart(style_chart(pie_fig, 340), width="stretch")

                with h_col2:
                    with st.container(border=True):
                        trend_df = hist_df.sort_values("id", ascending=True)
                        trend_fig = px.scatter(
                            trend_df,
                            x="id",
                            y="probability",
                            color="diagnosis",
                            symbol="source",
                            hover_data=[
                                "age",
                                "sex",
                                "cp",
                                "chol",
                                "trestbps",
                                "timestamp",
                            ],
                            title="Risk Probability Timeline",
                            labels={
                                "id": "Screening ID",
                                "probability": "Probability",
                                "diagnosis": "Diagnosis",
                            },
                            color_discrete_map={
                                "Heart Disease Detected": COLOR_HIGH_RISK,
                                "No Heart Disease Detected": COLOR_LOW_RISK,
                            },
                        )
                        trend_fig.add_hline(
                            y=0.5,
                            line_dash="dash",
                            line_color="#64748b",
                            annotation_text="Threshold (0.50)",
                        )
                        trend_fig.update_layout(yaxis=dict(range=[-0.05, 1.05]))
                        st.plotly_chart(style_chart(trend_fig, 340), width="stretch")

                st.write("")
                flt_col, _ = st.columns([1.2, 3.8])
                with flt_col:
                    source_filter = st.selectbox(
                        "Filter records by source", ["All", "single", "batch"]
                    )
                filtered_df = (
                    hist_df
                    if source_filter == "All"
                    else hist_df[hist_df["source"] == source_filter]
                )
                st.dataframe(filtered_df, width="stretch")

    except requests.exceptions.RequestException:
        st.error(
            "Unable to load prediction history from the backend. Please refresh in a moment."
        )


# ==========================================================
# TAB 4: ADVANCED DATA & MODEL INSIGHTS (EXACT ORIGINAL)
# ==========================================================
@st.cache_data(ttl=300)
def fetch_insights(deduplicate: bool):
    resp = requests.get(INSIGHTS_URL, params={"deduplicate": deduplicate}, timeout=60)
    resp.raise_for_status()
    return resp.json()


with tab4:
    st.subheader("Advanced Data & Random Forest Model Insights")

    ctrl_col1, ctrl_col2 = st.columns([4, 1])
    with ctrl_col1:
        deduplicate_rows = st.toggle(
            "Exclude duplicate patient records in dataset charts (302 unique vs. 1,025 total rows)",
            value=False,
        )
    with ctrl_col2:
        if st.button("🔄 Refresh Insights"):
            fetch_insights.clear()

    try:
        with st.spinner("Loading dataset & model insights..."):
            insights = fetch_insights(deduplicate=deduplicate_rows)

        ds = insights.get("dataset_summary", {})
        mm = insights.get("model_metrics", {})

        active_rows = ds.get("active_rows", ds.get("total_rows", 0))

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Test Accuracy", f"{mm.get('test_accuracy', 0.0) * 100:.2f}%")
        m2.metric("Test Recall", f"{mm.get('test_recall', 0.0) * 100:.2f}%")
        m3.metric("Test F1-Score", f"{mm.get('test_f1', 0.0) * 100:.2f}%")
        m4.metric("ROC-AUC Score", f"{mm.get('roc_auc', 0.0):.3f}")
        m5.metric("Active Dataset Rows", active_rows)

        # If Render is still returning the old v2.0.0 response, display a clear warning.
        if "numerical_distributions" not in insights:
            st.warning(
                "The Render backend is currently being updated Please wait 1–2 minutes, then click Refresh Insights again."
            )
            st.stop()

        st.divider()

        # ------------------------------------------------------
        # SECTION 1: MODEL EVALUATION & EXPLAINABILITY
        # ------------------------------------------------------
        st.markdown("### 1. Model Performance & Probability Separation")
        eval_col1, eval_col2 = st.columns(2)

        with eval_col1:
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
            fi_fig.update_layout(height=400, coloraxis_showscale=False)
            st.plotly_chart(fi_fig, width="stretch")

        with eval_col2:
            roc_data = mm.get("roc_curve", {"fpr": [0, 1], "tpr": [0, 1]})
            roc_fig = go.Figure()
            roc_fig.add_trace(
                go.Scatter(
                    x=roc_data["fpr"],
                    y=roc_data["tpr"],
                    mode="lines",
                    name=f"Random Forest (AUC = {mm.get('roc_auc', 0.0):.3f})",
                    line=dict(color="#0284c7", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(2, 132, 199, 0.12)",
                )
            )
            roc_fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Classifier (AUC = 0.500)",
                    line=dict(color="#94a3b8", width=2, dash="dash"),
                )
            )
            roc_fig.update_layout(
                title="ROC Curve (Holdout Test Set)",
                xaxis_title="False Positive Rate (1 - Specificity)",
                yaxis_title="True Positive Rate (Recall)",
                height=400,
                legend=dict(yanchor="bottom", y=0.04, xanchor="right", x=0.98),
            )
            st.plotly_chart(roc_fig, width="stretch")

        eval_col3, eval_col4 = st.columns(2)

        with eval_col3:
            cm = mm["confusion_matrix"]
            cm_fig = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted: No Disease (0)", "Predicted: Heart Disease (1)"],
                    y=["Actual: No Disease (0)", "Actual: Heart Disease (1)"],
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
            st.plotly_chart(cm_fig, width="stretch")

        st.divider()

        # ------------------------------------------------------
        # SECTION 2: INTERACTIVE CLINICAL FEATURE EXPLORER
        # ------------------------------------------------------
        st.markdown("### 2. Interactive Clinical Feature Explorer")
        selected_feature = st.selectbox(
            "Select a clinical feature to compare Heart Disease (1) vs. No Heart Disease (0):",
            options=list(FEATURE_DISPLAY_NAMES.keys()),
            format_func=lambda k: FEATURE_DISPLAY_NAMES[k],
        )

        num_dists = insights.get("numerical_distributions", {})
        cat_dists = insights.get("categorical_distributions", {})

        if selected_feature in num_dists:
            feat_data = num_dists[selected_feature]
            stats = feat_data["stats"]

            s_col1, s_col2, s_col3, s_col4 = st.columns(4)
            s_col1.metric("No Disease Median", f"{stats['no_disease_median']}")
            s_col2.metric("Heart Disease Median", f"{stats['heart_disease_median']}")
            s_col3.metric("No Disease Mean", f"{stats['no_disease_mean']}")
            s_col4.metric("Heart Disease Mean", f"{stats['heart_disease_mean']}")

            dist_df = pd.DataFrame(
                [
                    {"Value": v, "Status": "No Heart Disease (0)"}
                    for v in feat_data["no_disease"]
                ]
                + [
                    {"Value": v, "Status": "Heart Disease (1)"}
                    for v in feat_data["heart_disease"]
                ]
            )

            f_col1, f_col2 = st.columns(2)
            with f_col1:
                violin_fig = px.violin(
                    dist_df,
                    x="Status",
                    y="Value",
                    color="Status",
                    box=True,
                    points="outliers",
                    title=f"{FEATURE_DISPLAY_NAMES[selected_feature]} – Box & Density Comparison",
                    labels={"Value": NUMERICAL_DISPLAY_NAMES[selected_feature]},
                    color_discrete_map={
                        "No Heart Disease (0)": "#00CC96",
                        "Heart Disease (1)": "#EF553B",
                    },
                )
                violin_fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(violin_fig, width="stretch")

            with f_col2:
                hist_fig = px.histogram(
                    dist_df,
                    x="Value",
                    color="Status",
                    barmode="overlay",
                    opacity=0.68,
                    nbins=25,
                    title=f"{FEATURE_DISPLAY_NAMES[selected_feature]} – Overlapping Distribution",
                    labels={"Value": NUMERICAL_DISPLAY_NAMES[selected_feature]},
                    color_discrete_map={
                        "No Heart Disease (0)": "#00CC96",
                        "Heart Disease (1)": "#EF553B",
                    },
                )
                hist_fig.update_layout(height=400)
                st.plotly_chart(hist_fig, width="stretch")

        elif selected_feature in cat_dists:
            cat_df = pd.DataFrame(cat_dists[selected_feature])
            melted_cat = cat_df.melt(
                id_vars=["category", "heart_disease_rate"],
                value_vars=["no_disease", "heart_disease"],
                var_name="Status",
                value_name="Patient Count",
            )
            melted_cat["Status"] = melted_cat["Status"].map(
                {
                    "no_disease": "No Heart Disease (0)",
                    "heart_disease": "Heart Disease (1)",
                }
            )

            c_col1, c_col2 = st.columns(2)
            with c_col1:
                bar_fig = px.bar(
                    melted_cat,
                    x="category",
                    y="Patient Count",
                    color="Status",
                    barmode="group",
                    title=f"{FEATURE_DISPLAY_NAMES[selected_feature]} – Patient Counts",
                    labels={"category": "Category"},
                    color_discrete_map={
                        "No Heart Disease (0)": "#00CC96",
                        "Heart Disease (1)": "#EF553B",
                    },
                )
                bar_fig.update_layout(height=400)
                st.plotly_chart(bar_fig, width="stretch")

            with c_col2:
                rate_fig = px.bar(
                    cat_df,
                    x="category",
                    y="heart_disease_rate",
                    text="heart_disease_rate",
                    title=f"{FEATURE_DISPLAY_NAMES[selected_feature]} – Heart Disease Prevalence (%)",
                    labels={
                        "category": "Category",
                        "heart_disease_rate": "Heart Disease Rate (%)",
                    },
                    color="heart_disease_rate",
                    color_continuous_scale="Reds",
                )
                rate_fig.update_traces(texttemplate="%{text}%", textposition="outside")
                rate_fig.update_layout(
                    height=400,
                    yaxis=dict(range=[0, 110]),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(rate_fig, width="stretch")

        st.divider()

        # ------------------------------------------------------
        # SECTION 3: CORRELATION HEATMAP & 2D SCATTER EXPLORER
        # ------------------------------------------------------
        st.markdown("### 3. Feature Correlations & Multivariate Relationships")
        mv_col1, mv_col2 = st.columns(2)

        with mv_col1:
            corr_info = insights.get("correlation_matrix", {})
            corr_cols = corr_info.get("columns", [])
            corr_vals = corr_info.get("values", [])
            if corr_cols and corr_vals:
                corr_fig = go.Figure(
                    data=go.Heatmap(
                        z=corr_vals,
                        x=corr_cols,
                        y=corr_cols,
                        zmin=-1,
                        zmax=1,
                        text=corr_vals,
                        texttemplate="%{text:.2f}",
                        colorscale="RdBu_r",
                    )
                )
                corr_fig.update_layout(
                    title="Numerical Features Correlation Matrix",
                    height=450,
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(corr_fig, width="stretch")

        with mv_col2:
            scatter_records = insights.get("scatter_records", [])
            if scatter_records:
                scatter_df = pd.DataFrame(scatter_records)
                ax_col1, ax_col2 = st.columns(2)
                num_keys = list(NUMERICAL_DISPLAY_NAMES.keys())
                with ax_col1:
                    x_axis = st.selectbox(
                        "X-Axis Feature",
                        options=num_keys,
                        index=0,
                        format_func=lambda k: NUMERICAL_DISPLAY_NAMES[k],
                    )
                with ax_col2:
                    y_axis = st.selectbox(
                        "Y-Axis Feature",
                        options=num_keys,
                        index=3,
                        format_func=lambda k: NUMERICAL_DISPLAY_NAMES[k],
                    )

                scatter_fig = px.scatter(
                    scatter_df,
                    x=x_axis,
                    y=y_axis,
                    color="status",
                    opacity=0.72,
                    hover_data=num_keys,
                    title=f"{NUMERICAL_DISPLAY_NAMES[x_axis]} vs. {NUMERICAL_DISPLAY_NAMES[y_axis]}",
                    labels={
                        x_axis: NUMERICAL_DISPLAY_NAMES[x_axis],
                        y_axis: NUMERICAL_DISPLAY_NAMES[y_axis],
                        "status": "Diagnosis",
                    },
                    color_discrete_map={
                        "No Heart Disease (0)": "#00CC96",
                        "Heart Disease (1)": "#EF553B",
                    },
                )
                scatter_fig.update_layout(height=370)
                st.plotly_chart(scatter_fig, width="stretch")

    except requests.exceptions.RequestException:
        st.error(
            "The Insights API could not be loaded. Please check whether the Render backend is running."
        )