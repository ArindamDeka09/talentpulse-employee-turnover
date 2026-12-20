from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="TalentPulse — HR Turnover Risk Scorer",
    page_icon="🧭",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "talentcore_model.pkl"
DATA_PATH = Path(__file__).parent / "employee_turnover.csv"

FEATURE_COLS = [
    "Job_Satisfaction",
    "Performance_Rating",
    "Years_At_Company",
    "Work_Life_Balance",
    "Distance_From_Home",
    "Monthly_Income",
    "Education_Level",
    "Age",
    "Num_Companies_Worked",
    "Employee_Role",
    "Annual_Bonus",
    "Training_Hours",
    "Department",
    "Annual_Bonus_Squared",
    "Annual_Bonus_Training_Hours_Interaction",
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_defaults():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
        return df[FEATURE_COLS].median().to_dict()
    return {col: 0.5 for col in FEATURE_COLS}

def risk_band(prob: float, threshold: float) -> str:
    high_cut = max(threshold, 0.70)
    mod_cut = min(threshold, 0.45)
    if prob >= high_cut:
        return "High Risk"
    if prob >= mod_cut:
        return "Moderate Risk"
    return "Low Risk"

st.title("TalentPulse — HR Turnover Risk Scorer")
st.caption(
    "Leak-free attrition triage UI for TalentCore Pvt. Ltd. powered by the exported scikit-learn Pipeline."
)

if not MODEL_PATH.exists():
    st.error(f"Missing model file at {MODEL_PATH}. Run TalentPulse.ipynb first to export 	alentcore_model.pkl.")
    st.stop()

model = load_model()
defaults = load_defaults()

with st.sidebar:
    st.header("Triage Settings")
    threshold = st.slider("Decision Cutoff", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    auto_engineer = st.checkbox(
        "Auto-compute engineered bonus features",
        value=True,
        help="Sets Annual_Bonus_Squared = Annual_Bonus^2 and interaction = Annual_Bonus * Training_Hours.",
    )

tab_single, tab_batch = st.tabs(["Single Employee Scoring", "Batch CSV Scoring"])

with tab_single:
    st.subheader("Employee Profile Inputs (Normalized [0, 1] Dataset Scale)")
    col1, col2, col3 = st.columns(3)

    with col1:
        job_sat = st.slider("Job_Satisfaction", 0.0, 1.0, float(defaults["Job_Satisfaction"]), 0.01)
        perf = st.slider("Performance_Rating", 0.0, 1.0, float(defaults["Performance_Rating"]), 0.01)
        tenure = st.slider("Years_At_Company", 0.0, 1.0, float(defaults["Years_At_Company"]), 0.01)
        wlb = st.slider("Work_Life_Balance", 0.0, 1.0, float(defaults["Work_Life_Balance"]), 0.01)
        dist = st.slider("Distance_From_Home", 0.0, 1.0, float(defaults["Distance_From_Home"]), 0.01)

    with col2:
        income = st.slider("Monthly_Income", 0.0, 1.0, float(defaults["Monthly_Income"]), 0.01)
        edu = st.slider("Education_Level", 0.0, 1.0, float(defaults["Education_Level"]), 0.01)
        age = st.slider("Age", 0.0, 1.0, float(defaults["Age"]), 0.01)
        prev_cos = st.slider("Num_Companies_Worked", 0.0, 1.0, float(defaults["Num_Companies_Worked"]), 0.01)
        role = st.slider("Employee_Role", 0.0, 1.0, float(defaults["Employee_Role"]), 0.01)

    with col3:
        bonus = st.slider("Annual_Bonus", 0.0, 1.0, float(defaults["Annual_Bonus"]), 0.01)
        training = st.slider("Training_Hours", 0.0, 1.0, float(defaults["Training_Hours"]), 0.01)
        dept = st.slider("Department", 0.0, 1.0, float(defaults["Department"]), 0.01)
        bonus_sq = (
            round(bonus ** 2, 4)
            if auto_engineer
            else st.slider("Annual_Bonus_Squared", 0.0, 1.0, float(defaults["Annual_Bonus_Squared"]), 0.01)
        )
        bonus_train = (
            round(bonus * training, 4)
            if auto_engineer
            else st.slider(
                "Annual_Bonus_Training_Hours_Interaction",
                0.0,
                1.0,
                float(defaults["Annual_Bonus_Training_Hours_Interaction"]),
                0.01,
            )
        )

    row_df = pd.DataFrame([{
        "Job_Satisfaction": job_sat,
        "Performance_Rating": perf,
        "Years_At_Company": tenure,
        "Work_Life_Balance": wlb,
        "Distance_From_Home": dist,
        "Monthly_Income": income,
        "Education_Level": edu,
        "Age": age,
        "Num_Companies_Worked": prev_cos,
        "Employee_Role": role,
        "Annual_Bonus": bonus,
        "Training_Hours": training,
        "Department": dept,
        "Annual_Bonus_Squared": bonus_sq,
        "Annual_Bonus_Training_Hours_Interaction": bonus_train,
    }])[FEATURE_COLS]

    prob = float(model.predict_proba(row_df)[0, 1])
    pred = int(prob >= threshold)

    m1, m2, m3 = st.columns(3)
    m1.metric("Turnover Probability", f"{prob:.2%}")
    m2.metric("Risk Band", risk_band(prob, threshold))
    m3.metric("Predicted Action", "Retention Check-In (1)" if pred == 1 else "Standard Cadence (0)")

    st.progress(min(max(prob, 0.0), 1.0))

with tab_batch:
    st.subheader("Upload Employee CSV for Batch Scoring")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_COLS if c not in batch_df.columns]
        if missing:
            st.error(f"Uploaded CSV is missing required columns: {missing}")
        else:
            probs = model.predict_proba(batch_df[FEATURE_COLS])[:, 1]
            out = batch_df.copy()
            out["Turnover_Prob"] = np.round(probs, 4)
            out["Risk_Band"] = [risk_band(p, threshold) for p in probs]
            out["Predicted_Turnover"] = (probs >= threshold).astype(int)

            st.dataframe(out.head(25), use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="talentpulse_scored_employees.csv",
                mime="text/csv",
            )
