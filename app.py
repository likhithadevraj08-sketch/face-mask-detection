import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Face Mask Detection",
    page_icon="😷"
)

st.title("😷 Face Mask Detection System")
st.write("Upload a face image to detect whether a person is wearing a mask.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "mask_cnn.keras", compile=False
    )

model = load_model()

file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if file is not None:
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)

    x = tf.image.resize(np.array(img), (128, 128))
    x = tf.expand_dims(x, axis=0)

    p = float(model.predict(x, verbose=0)[0, 0])

    if p >= 0.5:
        st.error("❌ No Mask Detected")
        st.write(f"Model confidence: {p * 100:.2f}%")
    else:
        st.success("✅ Mask Detected")
        st.write(f"Model confidence: {(1-p) * 100:.2f}%")

st.divider()
st.subheader("Model Performance")
st.metric("Test Accuracy", "96.05%")