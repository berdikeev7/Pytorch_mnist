import streamlit as st
import requests

st.title('MNIST')
uploaded_file = st.file_uploader("Upload image",type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image")
    files = {"file": uploaded_file.getvalue()}
    response = requests.post("http://127.0.0.1:8041/predict",files=files)
    if response.status_code == 200:
        result = response.json()

        st.success(f"Prediction: {result['Answer']}")

    else:
        st.error("Error")