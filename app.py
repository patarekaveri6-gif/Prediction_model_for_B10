import streamlit as st
import pickle
import numpy as np
import pandas as pd
from streamlit_lottie import st_lottie
import requests

# Page Configuration
st.set_page_config(page_title="Diabetes Predictor", page_icon="🏥", layout="wide")

# Custom CSS for Animation and Styling
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3em;
        background-color: #007bff;
        color: white;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #0056b3;
        transform: scale(1.05);
    }
    </style>
    """, unsafe_allow_html=True)

# Function to load Lottie animations
def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

lottie_health = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_5njp9v6v.json")

# Load the model
@st.cache_resource
def load_model():
    with open('model (1).pkl', 'rb') as file:
        model = pickle.load(file)
    return model

model = load_model()

# UI Layout
with st.container():
    left_col, right_col = st.columns([1, 2])
    with left_col:
        st_lottie(lottie_health, height=300, key="coding")
    with right_col:
        st.title("Diabetes Health Check")
        st.write("Enter the medical metrics below to predict the likelihood of diabetes.")

st.write("---")

# Input Form
with st.container():
    col1, col2, col3 = st.columns(3)
    
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
        glucose = st.number_input("Glucose Level", min_value=0, max_value=250, value=100)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=150, value=70)
        
    with col2:
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
        insulin = st.number_input("Insulin Level (mu U/ml)", min_value=0, max_value=900, value=80)
        bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=25.0)
        
    with col3:
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
        age = st.number_input("Age (years)", min_value=0, max_value=120, value=30)

# Prediction Logic
if st.button("Analyze Results"):
    # Arrange features in the exact order the model expects
    features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, 
                          insulin, bmi, dpf, age]])
    
    prediction = model.predict(features)
    probability = model.predict_proba(features)

    st.write("---")
    if prediction[0] == 1:
        st.error(f"Prediction: Likely Diabetic (Probability: {probability[0][1]:.2%})")
    else:
        st.success(f"Prediction: Unlikely Diabetic (Probability: {probability[0][0]:.2%})")
