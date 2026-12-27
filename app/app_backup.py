import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

# Load Saved Model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "wine_quality_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Application Title
st.title("🍷 Wine Quality Prediction")
st.write("Predict wine quality using Machine Learning.")

st.markdown("---")

st.subheader("Enter Wine Properties")

# Input Form
with st.form("wine_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        fixed_acidity = st.number_input(
            "Fixed Acidity", value=7.4, min_value=0.0
        )

        volatile_acidity = st.number_input(
            "Volatile Acidity", value=0.70, min_value=0.0
        )

        citric_acid = st.number_input(
            "Citric Acid", value=0.0, min_value=0.0
        )

        residual_sugar = st.number_input(
            "Residual Sugar", value=1.9, min_value=0.0
        )

        chlorides = st.number_input(
            "Chlorides", value=0.076, min_value=0.0
        )

        free_sulfur_dioxide = st.number_input(
            "Free Sulfur Dioxide", value=11.0, min_value=0.0
        )

    with col2:
        total_sulfur_dioxide = st.number_input(
            "Total Sulfur Dioxide", value=34.0, min_value=0.0
        )

        density = st.number_input(
            "Density", value=0.9978, min_value=0.0
        )

        pH = st.number_input(
            "pH", value=3.51, min_value=0.0
        )

        sulphates = st.number_input(
            "Sulphates", value=0.56, min_value=0.0
        )

        alcohol = st.number_input(
            "Alcohol", value=9.4, min_value=0.0
        )

    submit = st.form_submit_button("Predict Wine Quality")

# Prediction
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

    st.markdown("---")
    st.subheader("Prediction Result")

    st.success(
        f"Predicted Wine Quality: {round(prediction)}"
    )

    st.info(
        f"Model Prediction Score: {prediction:.2f}"
    )

    st.caption(
        "Note: This is a machine learning prediction, "
        "not a laboratory measurement."
    )