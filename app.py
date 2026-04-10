import streamlit as st
import pickle
import numpy as np
import requests
from streamlit_lottie import st_lottie

# 1. Page Configuration
st.set_page_config(page_title="HealthPredict AI", page_icon="🏥", layout="centered")

# 2. Custom CSS for "Attractive" UI
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        background-image: linear-gradient(to right, #4facfe 0%, #00f2fe 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Secure Lottie Animation Loader
def load_lottieurl(url):
    try:
        r = requests.get(url, timeout=5)
        return r.json() if r.status_code == 200 else None
    except:
        return None

lottie_url = "https://assets5.lottiefiles.com/packages/lf20_5njp9v6v.json"
lottie_json = load_lottieurl(lottie_url)

# 4. Load your Model
@st.cache_resource
def load_model():
    with open('model (1).pkl', 'rb') as file:
        return pickle.load(file)

model = load_model()

# 5. Header Section
if lottie_json:
    st_lottie(lottie_json, height=200)
st.title("Diabetes Risk Assessment")
st.info("Please fill in the patient data below for a real-time prediction.")

# 6. User Input Grid
col1, col2 = st.columns(2)
with col1:
    preg = st.number_input("Pregnancies", 0, 20, 1)
    gluc = st.number_input("Glucose", 0, 200, 110)
    bp = st.number_input("Blood Pressure", 0, 150, 70)
    skin = st.number_input("Skin Thickness", 0, 100, 20)
with col2:
    ins = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 30)

# 7. Prediction Logic
if st.button("Run Diagnostic"):
    # The model expects 8 features in a specific order
    input_data = np.array([[preg, gluc, bp, skin, ins, bmi, dpf, age]])
    prediction = model.predict(input_data)
    
    st.markdown("### Result:")
    if prediction[0] == 1:
        st.error("⚠️ High Risk: The model indicates a likely positive diagnosis.")
    else:
        st.success("✅ Low Risk: The model indicates a likely negative diagnosis.")
