import streamlit as st
import requests
from PIL import Image
import io

API_URL = "http://localhost:8000"

st.title("🐶🐱 Dog vs Cat Classifier")

st.markdown("Upload an image of a dog or cat and get the prediction.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Convert image to bytes for API request
    img_bytes = io.BytesIO()
    image.save(img_bytes, format="JPEG")
    img_bytes.seek(0)

    if st.button("Predict"):
        with st.spinner("Sending to backend..."):
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": ("image.jpg", img_bytes, "image/jpeg")}
            )
            if response.status_code == 200:
                result = response.json()
                st.success(f"**Prediction**: {result['class']}")
            else:
                st.error("Prediction failed. Check the backend logs.")

if st.button("Train Model"):
    with st.spinner("Training model..."):
        response = requests.post(f"{API_URL}/train")
        if response.status_code == 200:
            st.success("Model trained successfully!")
        else:
            st.error("Training failed.")
