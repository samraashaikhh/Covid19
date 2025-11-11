import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# --- Load the trained model ---
model = tf.keras.models.load_model('covid_cnn_model.h5')
print("✅ Model loaded successfully!")

# --- Function to predict a single image ---
def predict_xray(img_path):
    # Match training image size (224x224)
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    prediction = model.predict(img_array)

    # Binary classification → output near 0 = COVID, near 1 = Normal
    if prediction[0][0] > 0.5:
        print(f"🩺 Prediction: Normal ({prediction[0][0]:.2f})")
    else:
        print(f"🦠 Prediction: COVID-19 Detected ({prediction[0][0]:.2f})")

# --- Update with your real image path ---
img_path = "C:/Users/HP PC/OneDrive/Desktop/covid 19 project/data/val/COVID/covid.jpeg"
if os.path.exists(img_path):
    predict_xray(img_path)
else:
    print("⚠️ Please check the image path again! File not found.")
    
