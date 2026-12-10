

import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Configuration
st.set_page_config(
    page_title="ASL Recognition",
    page_icon="🤟",
    layout="centered"
)

# Chargement du modèle
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "asl_mobilenetv2_finetuned.keras"
    )

model = load_model()

# Chargement des classes
with open("class_names.json", "r") as f:
    CLASSES = json.load(f)

# Vérification
st.write("Model input shape:", model.input_shape)
st.write("Number of classes:", len(CLASSES))

# Interface
st.title("🤟 American Sign Language Recognition")

st.write(
    "Upload an image of a hand sign "
    "to recognize its corresponding ASL letter."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Predict ASL Letter"):

        # Redimensionnement : 160 x 160
        img = image.resize((160, 160))

        # Conversion NumPy
        img_array = np.array(
            img,
            dtype=np.float32
        )

        # Prétraitement MobileNetV2
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_array
        )

        # Dimension Batch
        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        # Diagnostic
        st.write("Image sent to model:", img_array.shape)
        st.write("Expected input:", model.input_shape)

        # Vérification
        if tuple(img_array.shape[1:]) != tuple(model.input_shape[1:]):
            st.error("Input dimensions do not match!")
            st.stop()

        # Prédiction
        predictions = model.predict(
            img_array,
            verbose=0
        )

        predicted_index = int(np.argmax(predictions[0]))
        predicted_class = CLASSES[predicted_index]
        confidence = float(predictions[0][predicted_index])

        # Résultat
        st.success("Prediction completed!")

        st.subheader(
            f"Predicted Letter: {predicted_class}"
        )

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )

