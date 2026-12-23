
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from PIL import Image
from tensorflow import keras

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load saved models
@st.cache_resource
def load_models():
    crop_model = joblib.load(MODEL_DIR / "crop_recommendation_model.pkl")
    disease_model = keras.models.load_model(
        MODEL_DIR / "plant_disease_model.keras"
    )

    with open(MODEL_DIR / "class_names.json", "r") as file:
        class_names = json.load(file)

    return crop_model, disease_model, class_names


crop_model, disease_model, class_names = load_models()

# Page settings
st.set_page_config(
    page_title="Smart Agriculture System",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Intelligent Smart Agriculture System")
st.write("ML-Based Crop Recommendation and Plant Disease Detection")

st.divider()

# Navigation
option = st.sidebar.selectbox(
    "Select a Feature",
    ["Crop Recommendation", "Plant Disease Detection"]
)

# Crop Recommendation
if option == "Crop Recommendation":

    st.header("🌾 Crop Recommendation")

    st.write("Enter the soil and weather details.")

    col1, col2 = st.columns(2)

    with col1:
        N = st.number_input("Nitrogen (N)", min_value=0.0, value=90.0)
        P = st.number_input("Phosphorus (P)", min_value=0.0, value=42.0)
        K = st.number_input("Potassium (K)", min_value=0.0, value=43.0)
        temperature = st.number_input("Temperature", value=20.8)

    with col2:
        humidity = st.number_input("Humidity", min_value=0.0, max_value=100.0, value=82.0)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
        rainfall = st.number_input("Rainfall", min_value=0.0, value=202.9)

    if st.button("Recommend Crop"):
        input_data = pd.DataFrame(
            [[N, P, K, temperature, humidity, ph, rainfall]],
            columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        )

        prediction = crop_model.predict(input_data)

        st.success("Recommended Crop: " + str(prediction[0]))

# Plant Disease Detection
elif option == "Plant Disease Detection":

    st.header("🍃 Plant Disease Detection")

    uploaded_file = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Uploaded Leaf Image", width=300)

        if st.button("Detect Disease"):

            image = image.resize((128, 128))

            image_array = np.array(image) / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            prediction = disease_model.predict(image_array)

            predicted_index = np.argmax(prediction[0])
            disease = class_names[predicted_index]
            confidence = prediction[0][predicted_index] * 100

            st.success("Predicted Disease: " + disease)
            st.info(f"Confidence: {confidence:.2f}%")

st.divider()
st.caption("Intelligent Smart Agriculture System | ML + Deep Learning")
