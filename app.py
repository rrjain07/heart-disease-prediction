
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CardioCare | Heart Health",
    page_icon="❤️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

    .stApp {
        background-color: #f4f7fb;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #17324d;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .section-title {
        color: #17324d;
        font-size: 22px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 20px;
    }

    /* INPUT LABELS */

    [data-testid="stWidgetLabel"] p {
        color: #17324d !important;
        font-size: 16px !important;
        font-weight: 700 !important;
    }

    [data-testid="stWidgetLabel"] {
        color: #17324d !important;
    }

    .stNumberInput label,
    .stSelectbox label {
        color: #17324d !important;
        font-weight: 700 !important;
    }

    /* INPUT BOXES */

    div[data-baseweb="select"] {
        border-radius: 8px;
    }

    div.stButton > button {
        background-color: #e63956;
        color: white;
        border-radius: 10px;
        height: 50px;
        width: 100%;
        font-size: 18px;
        font-weight: bold;
        border: none;
    }

    div.stButton > button:hover {
        background-color: #c92e48;
        color: white;
    }

    /* RESULT CARD */

    .result-card {
        background-color: white;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        border: 1px solid #e2e8f0;
        margin-top: 20px;
    }

    .result-number {
        font-size: 38px;
        font-weight: bold;
        color: #17324d;
    }

    footer {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("models/heart_model.joblib")

model = load_model()


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">❤️ CardioCare</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Heart Health Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.write(
    "Enter the required health parameters below to generate "
    "a prediction using our machine learning model."
)


# ---------------- PERSONAL INFORMATION ----------------

st.markdown(
    '<div class="section-title">👤 Personal Information</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age (years)",
        min_value=20,
        max_value=100,
        value=50
    )

    sex = st.selectbox(
        "Sex",
        ["Female", "Male"]
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [
            "asymptomatic",
            "atypical angina",
            "non-anginal",
            "typical angina"
        ]
    )

with col2:

    trestbps = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        min_value=80,
        max_value=220,
        value=120
    )

    chol = st.number_input(
        "Cholesterol (mg/dl)",
        min_value=100,
        max_value=600,
        value=200
    )

    fbs_input = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        ["No", "Yes"]
    )

    fbs = fbs_input == "Yes"


# ---------------- HEART EXAMINATION DETAILS ----------------

st.markdown("---")

st.markdown(
    '<div class="section-title">🫀 Heart Examination Details</div>',
    unsafe_allow_html=True
)

col3, col4 = st.columns(2)

with col3:

    restecg = st.selectbox(
        "Resting ECG",
        [
            "lv hypertrophy",
            "normal",
            "st-t abnormality"
        ]
    )

    thalch = st.number_input(
        "Maximum Heart Rate Achieved",
        min_value=60,
        max_value=220,
        value=150
    )

    exang_input = st.selectbox(
        "Exercise-Induced Angina",
        ["No", "Yes"]
    )

    exang = exang_input == "Yes"

    oldpeak = st.number_input(
        "ST Depression (Oldpeak)",
        min_value=-3.0,
        max_value=7.0,
        value=1.0,
        step=0.1
    )

with col4:

    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        [
            "downsloping",
            "flat",
            "upsloping"
        ]
    )

    ca = st.selectbox(
        "Number of Major Vessels (0-3)",
        [0, 1, 2, 3]
    )

    thal = st.selectbox(
        "Thal",
        [
            "fixed defect",
            "normal",
            "reversable defect"
        ]
    )


# ---------------- PREDICTION ----------------

st.markdown("---")

st.markdown(
    '<div class="section-title">📊 Generate Prediction</div>',
    unsafe_allow_html=True
)

if st.button("❤️ Predict Heart Disease Risk"):

    row = pd.DataFrame([{
        "age": age,
        "trestbps": trestbps,
        "chol": chol,
        "thalch": thalch,
        "oldpeak": oldpeak,
        "ca": ca,
        "sex": sex,
        "cp": cp,
        "fbs": fbs,
        "restecg": restecg,
        "exang": exang,
        "slope": slope,
        "thal": thal
    }])

    prob = model.predict_proba(row)[0, 1]
    prediction = model.predict(row)[0]

    st.markdown(
        '<div class="result-card">',
        unsafe_allow_html=True
    )

    st.markdown("### Prediction Result")

    st.markdown(
        f'<div class="result-number">{prob:.1%}</div>',
        unsafe_allow_html=True
    )

    st.write("Estimated probability of heart disease")

    st.progress(float(prob))

    if prediction == 1:
        st.error("Model Prediction: Heart Disease Detected")
    else:
        st.success("Model Prediction: No Heart Disease Detected")

    st.markdown("</div>", unsafe_allow_html=True)

    st.caption(
        "This prediction is generated by a machine learning model "
        "and should not be used as a medical diagnosis."
    )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center style='color: #64748b;'>"
    "CardioCare | Heart Health Prediction System"
    "</center>",
    unsafe_allow_html=True
)

