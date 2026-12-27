import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #160b12, #2b101d, #160b12);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    text-align: center;
    padding: 35px;
    background: linear-gradient(135deg, #50172e, #821f43);
    border-radius: 20px;
    margin-bottom: 30px;
    border: 1px solid #a34a6b;
}

.hero h1 {
    font-size: 42px;
    color: white;
}

.hero p {
    color: #f5dce5;
    font-size: 17px;
}

.section-title {
    color: #f3b6cb;
    font-size: 25px;
    font-weight: bold;
    margin-top: 25px;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(135deg, #50172e, #8b2349);
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #c46b8c;
    margin-top: 25px;
}

.result-card h2 {
    color: white;
    font-size: 28px;
}

.result-card h1 {
    color: #ffd5e3;
    font-size: 65px;
}

div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #9d2854, #d14c79);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stFormSubmitButton > button:hover {
    background: #e36b94;
    color: white;
}

[data-testid="stForm"] {
    background: rgba(255,255,255,0.04);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #633044;
}

.footer {
    text-align: center;
    color: #b99aa7;
    margin-top: 30px;
    padding: 20px;
    border-top: 1px solid #633044;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD TRAINED MODEL ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "wine_quality_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🍷 Wine Quality Predictor</h1>
    <p>Machine Learning Based Wine Quality Prediction</p>
    <p>Discover wine quality using chemical properties</p>
</div>
""", unsafe_allow_html=True)


# ---------------- PROJECT INFORMATION ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Machine Learning Model", "Random Forest")

with col2:
    st.metric("Input Features", "11")

with col3:
    st.metric("Project Type", "Regression")


# ---------------- INPUT SECTION ----------------

st.markdown(
    '<div class="section-title">🧪 Enter Wine Properties</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the chemical properties of wine to predict its quality."
)


# ---------------- INPUT FORM ----------------

with st.form("wine_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        fixed_acidity = st.number_input(
            "Fixed Acidity",
            min_value=0.0,
            value=7.4
        )

        volatile_acidity = st.number_input(
            "Volatile Acidity",
            min_value=0.0,
            value=0.70
        )

        citric_acid = st.number_input(
            "Citric Acid",
            min_value=0.0,
            value=0.0
        )

        residual_sugar = st.number_input(
            "Residual Sugar",
            min_value=0.0,
            value=1.9
        )

    with col2:

        chlorides = st.number_input(
            "Chlorides",
            min_value=0.0,
            value=0.076
        )

        free_sulfur_dioxide = st.number_input(
            "Free Sulfur Dioxide",
            min_value=0.0,
            value=11.0
        )

        total_sulfur_dioxide = st.number_input(
            "Total Sulfur Dioxide",
            min_value=0.0,
            value=34.0
        )

        density = st.number_input(
            "Density",
            min_value=0.0,
            value=0.9978
        )

    with col3:

        pH = st.number_input(
            "pH",
            min_value=0.0,
            value=3.51
        )

        sulphates = st.number_input(
            "Sulphates",
            min_value=0.0,
            value=0.56
        )

        alcohol = st.number_input(
            "Alcohol",
            min_value=0.0,
            value=9.4
        )

    submit = st.form_submit_button(
        "🍷 Predict Wine Quality"
    )


# ---------------- PREDICTION ----------------

if submit:

    input_data = pd.DataFrame([{
        "fixed acidity": fixed_acidity,
        "volatile acidity": volatile_acidity,
        "citric acid": citric_acid,
        "residual sugar": residual_sugar,
        "chlorides": chlorides,
        "free sulfur dioxide": free_sulfur_dioxide,
        "total sulfur dioxide": total_sulfur_dioxide,
        "density": density,
        "pH": pH,
        "sulphates": sulphates,
        "alcohol": alcohol
    }])

    prediction = model.predict(input_data)[0]

    rounded_prediction = round(prediction)

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📊 Prediction Result</div>',
        unsafe_allow_html=True
    )

    st.markdown(
    f'<div class="result-card">'
    f'<h2>Predicted Wine Quality</h2>'
    f'<h1>{rounded_prediction}</h1>'
    f'<p style="color:#f5dce5; font-size:18px;">'
    f'Your wine quality prediction is ready!'
    f'</p>'
    f'</div>',
    unsafe_allow_html=True
)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model Prediction Score",
            f"{prediction:.2f}"
        )

    with col2:
        st.metric(
            "Rounded Quality Score",
            rounded_prediction
        )

    st.info(
        "This prediction is generated using a trained "
        "Random Forest Regression model. It is an estimate, "
        "not a laboratory measurement."
    )


# ---------------- ABOUT PROJECT ----------------

st.markdown("---")

st.markdown(
    '<div class="section-title">📌 About This Project</div>',
    unsafe_allow_html=True
)

st.write("""
This project uses Machine Learning to predict wine quality
based on its physicochemical properties.
""")

st.markdown("**Technologies Used:**")

st.write("""
- Python
- Pandas
- Scikit-learn
- Random Forest Regression
- Streamlit
- Joblib
""")


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div class="footer">
    <p>Wine Quality Prediction | Machine Learning Project</p>
    <p>Developed using Python, Scikit-learn and Streamlit</p>
</div>
""", unsafe_allow_html=True) 