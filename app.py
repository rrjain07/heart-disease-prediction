

import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CardioCare | Heart Health",
    page_icon="❤️",
    layout="wide"
)

# ---------------- ADVANCED CSS ----------------

st.markdown("""
<style>

/* Main Background */

.stApp {
    background: #f3f7fc;
    color: #17324d;
}

/* Main Content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Header */

.main-title {
    font-size: 44px;
    font-weight: 800;
    color: #153451;
    text-align: center;
    letter-spacing: -1px;
    margin-bottom: 4px;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
    margin-bottom: 25px;
}

.top-tag {
    text-align: center;
    color: #2563eb;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

/* Section Headings */

.section-title {
    color: #17324d !important;
    font-size: 23px !important;
    font-weight: 800 !important;
    margin-bottom: 5px;
}

.section-description {
    color: #64748b;
    font-size: 14px;
    margin-bottom: 22px;
}

/* Make ALL input labels visible */

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stNumberInput label,
.stSelectbox label {
    color: #17324d !important;
    font-size: 15px !important;
    font-weight: 750 !important;
    opacity: 1 !important;
}

/* Input Fields */

div[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #17324d !important;
    border: 1px solid #cbd8e8 !important;
    border-radius: 9px !important;
    min-height: 43px;
    font-weight: 600 !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #17324d !important;
    border: 1px solid #cbd8e8 !important;
    border-radius: 9px !important;
    min-height: 43px;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] span {
    color: #17324d !important;
}

/* Focus Effect */

div[data-testid="stNumberInput"] input:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12) !important;
}

/* Section Cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff;
    border: 1px solid #e1eaf5;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(23, 50, 77, 0.04);
}

/* Button */

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #1749a5);
    color: white !important;
    border: none;
    border-radius: 11px;
    height: 54px;
    width: 100%;
    font-size: 17px;
    font-weight: 750;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1749a5, #123a80);
    color: white !important;
    border: none;
}

/* Result Card */

.result-card {
    background: #ffffff;
    border: 1px solid #dce7f5;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    margin-top: 15px;
    box-shadow: 0 5px 18px rgba(23, 50, 77, 0.06);
}

.result-number {
    font-size: 46px;
    font-weight: 850;
    color: #17324d;
    margin: 10px 0;
}

.result-label {
    color: #64748b;
    font-size: 14px;
}

/* Footer */

.footer {
    text-align: center;
    color: #8493a6;
    font-size: 13px;
    padding: 15px;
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
    '<div class="top-tag">SMART HEALTHCARE • MACHINE LEARNING</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">❤️ CardioCare</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Heart Health Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center; color:#64748b; font-size:15px;">
    Enter your health parameters to get a machine learning based prediction.
    </p>
    """,
    unsafe_allow_html=True
)


# ---------------- PERSONAL INFORMATION ----------------

with st.container(border=True):

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">Basic details and general health measurements</div>',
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


# ---------------- HEART EXAMINATION ----------------

with st.container(border=True):

    st.markdown(
        '<div class="section-title">🫀 Heart Examination Details</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">Clinical measurements and examination parameters</div>',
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

st.markdown("")

with st.container(border=True):

    st.markdown(
        '<div class="section-title">📊 Generate Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">Submit the entered parameters to generate a prediction.</div>',
        unsafe_allow_html=True
    )

    if st.button("❤️  Predict Heart Disease Risk"):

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

        st.markdown(
            '<div class="result-label">Estimated probability of heart disease</div>',
            unsafe_allow_html=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

        st.progress(float(prob))

        if prediction == 1:
            st.error("Model Prediction: Heart Disease Detected")
        else:
            st.success("Model Prediction: No Heart Disease Detected")

        st.caption(
            "This is an educational machine learning prototype, "
            "not a clinically validated diagnostic tool. "
            "Please consult a qualified healthcare professional."
        )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    '<div class="footer">❤️ CardioCare | Heart Health Prediction System</div>',
    unsafe_allow_html=True
)
