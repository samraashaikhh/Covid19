import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="COVID-19 Detection from X-Ray", layout="centered")

# ------------------ CUSTOM STYLES ------------------
st.markdown("""
    <style>
        .stApp {
            background-color: #f9fafc;
            font-family: 'Segoe UI', sans-serif;
        }
        h1 {
            color: #2E86C1;
            text-align: center;
            margin-bottom: 0.5rem;
        }
        .subtitle {
            text-align: center;
            font-size: 17px;
            color: #566573;
            margin-bottom: 0.5rem;
        }
        .developer {
            text-align: center;
            font-size: 15px;
            color: #85929E;
            margin-bottom: 25px;
        }
        .result-box {
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            color: white;
            margin-top: 20px;
        }
        .footer {
            text-align: center;
            color: gray;
            font-size: 14px;
            margin-top: 50px;
        }
        hr {
            border: none;
            border-top: 1px solid #dcdcdc;
            margin-top: 40px;
        }
    </style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown("""
    <h1>COVID-19 Detection using Chest X-ray Images</h1>
    <p class="subtitle">Upload a chest X-ray image to detect COVID-19 using a trained deep learning model.</p>
""", unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------
import os
import gdown
import streamlit as st
import tensorflow as tf

# Google Drive model link info
MODEL_PATH = "covid_cnn_model.h5"
FILE_ID = "17_v8xXWSEskU0AwSKUscACHGZSSu819Q"
URL = f"https://drive.google.com/uc?id={FILE_ID}"

# Download model from Google Drive if not present
if not os.path.exists(MODEL_PATH):
    with st.spinner("📥 Downloading model (127 MB) from Google Drive..."):
        gdown.download(URL, MODEL_PATH, quiet=False)
    st.success("✅ Model downloaded successfully!")

# Load and cache the model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

with st.spinner("🧠 Loading model..."):
    model = load_model()
st.success("✅ Model loaded successfully. Ready to analyze images.")

# ------------------ FILE UPLOADER ------------------
uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=["jpg", "jpeg", "png"])

# ------------------ PREDICT FUNCTION ------------------
def predict_covid(img):
    # Convert grayscale to RGB if needed
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize and preprocess
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Prediction
    prediction = model.predict(img_array)
    result = "COVID-19 Detected" if prediction[0][0] < 0.5 else "Normal"
    confidence = prediction[0][0]
    return result, confidence

# ------------------ WHEN IMAGE IS UPLOADED ------------------
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Chest X-ray", use_column_width=True)

    if st.button("Run Detection"):
        with st.spinner("Analyzing image... please wait"):
            result, confidence = predict_covid(img)

        # Choose color based on result
        color = "#C0392B" if "COVID" in result else "#27AE60"

        # Styled result box
        st.markdown(f"""
            <div class="result-box" style="background-color:{color};">
                <h2>{result}</h2>
                <p style="font-size:17px;">Model Confidence: {confidence:.2f}</p>
            </div>
        """, unsafe_allow_html=True)

        # Visual confidence indicator
        st.progress(int(confidence * 100))

# ------------------ FOOTER ------------------
st.markdown("""
    <hr>
    <div class="footer">
        <p><b>Department of Computer Science & Engineering</b></p>
        <p>Academic Project | B.Tech (Session 2025-2026)</p>
    </div>
""", unsafe_allow_html=True)
