import streamlit as st
import numpy as np
from PIL import Image
import pickle

# ---------------- LOAD MODEL ---------------- #
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

w = model["w"]
b = model["b"]

# ---------------- FUNCTIONS ---------------- #

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def preprocess_image(image):
    image = image.convert('RGB')
    image = image.resize((64, 64))   # MUST match training size
    image = np.array(image) / 255.0
    image = image.reshape(1, -1)     # flatten
    return image

def predict(processed):
    A = sigmoid(np.dot(processed, w) + b)
    probability = float(A)
    prediction = 1 if probability > 0.5 else 0
    return prediction, probability


# ---------------- UI ---------------- #

st.set_page_config(page_title="Cat vs Non-Cat Classifier")

st.title("🐱 Cat vs Non-Cat Classifier")
st.write("Upload an image and the model will predict whether it is a cat.")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, width=300)

    processed = preprocess_image(image)

    with st.spinner("Predicting..."):
        prediction, probability = predict(processed)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success(f"✅ It's a CAT! (Confidence: {probability:.2f})")
    else:
        st.error(f"❌ It's NOT a Cat. (Confidence: {1-probability:.2f})")
