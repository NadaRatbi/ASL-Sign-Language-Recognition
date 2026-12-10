
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image, ImageOps
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ASL Vision | Sign Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CHEMINS DES FICHIERS
# ==========================================

CURRENT_DIR = Path(__file__).resolve().parent

def find_file(filename):
    candidates = [
        CURRENT_DIR / filename,
        CURRENT_DIR.parent / filename
    ]

    for path in candidates:
        if path.exists() and path.is_file():
            return path

    raise FileNotFoundError(
        f"File not found: {filename}"
    )

MODEL_PATH = find_file(
    "asl_mobilenetv2_finetuned.keras"
)

CLASSES_PATH = find_file(
    "class_names.json"
)

# ==========================================
# 3. DESIGN CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0b1020,
        #111a33,
        #17132d
    );
    color: #ffffff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

section[data-testid="stSidebar"] {
    background: #10172b;
    border-right: 1px solid #293354;
}

section[data-testid="stSidebar"] * {
    color: #e7eaff;
}

h1, h2, h3 {
    color: #ffffff !important;
}

p {
    color: #b9c3df;
}

.hero {
    background: linear-gradient(
        120deg,
        #202d53,
        #38245d
    );
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #5365a3;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
}

.hero-subtitle {
    font-size: 16px;
    color: #d2d8f2;
}

.info-card {
    background: #18223c;
    border: 1px solid #34456d;
    border-radius: 17px;
    padding: 23px;
    margin-bottom: 15px;
    min-height: 130px;
}

.info-title {
    color: #a9b7df;
    font-size: 14px;
}

.info-value {
    color: white;
    font-size: 27px;
    font-weight: bold;
    margin-top: 10px;
}

.result-card {
    background: linear-gradient(
        145deg,
        #282a55,
        #422c69
    );
    border: 1px solid #8062cb;
    border-radius: 22px;
    padding: 30px;
    text-align: center;
}

.prediction-letter {
    font-size: 100px;
    font-weight: 900;
    color: #c4a5ff;
}

.prediction-label {
    color: #ddd4ff;
    font-size: 16px;
}

div.stButton > button {
    background: linear-gradient(
        90deg,
        #7453d6,
        #9a5de7
    );
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
    transition: 0.3s;
}

div.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #916bf0,
        #b477ff
    );
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: #18223c;
    border: 1px dashed #8264d7;
    border-radius: 15px;
    padding: 15px;
}

div[data-testid="stMetric"] {
    background: #18223c;
    border: 1px solid #34456d;
    padding: 18px;
    border-radius: 15px;
}

div[data-testid="stMetricValue"] {
    color: #c4a5ff;
}

hr {
    border-color: #34456d;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. CHARGEMENT DU MODELE
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        str(MODEL_PATH)
    )

@st.cache_data
def load_classes():
    with open(CLASSES_PATH, "r") as file:
        return json.load(file)

try:
    model = load_model()
    CLASSES = load_classes()

except Exception as e:
    st.error(f"Error loading model or classes: {e}")
    st.stop()

if not isinstance(CLASSES, list):
    st.error(
        "class_names.json must contain a list of class names."
    )
    st.stop()

if model.output_shape[-1] != len(CLASSES):
    st.error(
        "The number of model outputs does not match "
        "the number of classes."
    )
    st.stop()

# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🤟 ASL VISION")
    st.caption("Deep Learning Recognition System")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Home",
            "🤟 Recognition",
            "🧠 Model Information"
        ]
    )

    st.markdown("---")

    st.markdown("### Model status")
    st.success("MobileNetV2 loaded")

    st.markdown(
        f"**Number of classes:** {len(CLASSES)}"
    )

    st.caption("ASL Recognition Project | 2026")

# ==========================================
# 6. HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">
            🤟 American Sign Language Recognition
        </div>
        <div class="hero-subtitle">
            An intelligent image classification system
            powered by Deep Learning and MobileNetV2.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Welcome to ASL Vision")

    st.write(
        "This application recognizes American Sign Language "
        "hand gestures and predicts their corresponding letters."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="info-title">DEEP LEARNING</div>
            <div class="info-value">CNN</div>
            <p>Image classification</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="info-title">ARCHITECTURE</div>
            <div class="info-value">MobileNetV2</div>
            <p>Transfer Learning</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-title">ASL CLASSES</div>
            <div class="info-value">{len(CLASSES)}</div>
            <p>Recognizable letters</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### How to use the application")

    st.write("1. Open the Recognition page.")
    st.write("2. Upload an image of an ASL hand gesture.")
    st.write("3. Click on Predict ASL Letter.")
    st.write("4. View the predicted letter and the top 3 results.")

    st.info(
        "For better results, use clear images with "
        "a visible hand and good lighting."
    )

# ==========================================
# 7. RECOGNITION PAGE
# ==========================================

elif page == "🤟 Recognition":

    st.markdown("## 🤟 Sign Language Recognition")

    st.write(
        "Upload an image to identify its corresponding ASL letter."
    )

    col1, col2 = st.columns(
        [1, 1],
        gap="large"
    )

    with col1:

        st.markdown("### Upload your image")

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file)
            image = ImageOps.exif_transpose(image).convert("RGB")

            st.image(
                image,
                caption="Uploaded hand gesture",
                use_container_width=True
            )

    with col2:

        st.markdown("### Prediction")

        if uploaded_file is None:

            st.markdown("""
            <div class="info-card">
                <h3>Waiting for image...</h3>
                <p>
                Upload an ASL image to start recognition.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            if st.button(
                "🤟 Predict ASL Letter",
                use_container_width=True
            ):

                with st.spinner("Analyzing hand gesture..."):

                    # Image resizing
                    img = image.resize((160, 160))

                    # NumPy conversion
                    img_array = np.array(
                        img,
                        dtype=np.float32
                    )

                    # MobileNetV2 preprocessing
                    img_array = (
                        tf.keras.applications.mobilenet_v2
                        .preprocess_input(img_array)
                    )

                    # Batch dimension
                    img_array = np.expand_dims(
                        img_array,
                        axis=0
                    )

                    # Shape verification
                    if tuple(img_array.shape[1:]) != tuple(
                        model.input_shape[1:]
                    ):
                        st.error(
                            "Input dimensions do not match the model."
                        )
                        st.stop()

                    # Prediction
                    predictions = model.predict(
                        img_array,
                        verbose=0
                    )[0]

                    # Top 3 classes
                    top_indices = np.argsort(
                        predictions
                    )[-3:][::-1]

                    predicted_index = int(top_indices[0])

                    predicted_class = CLASSES[
                        predicted_index
                    ]

                    confidence = float(
                        predictions[predicted_index]
                    )

                st.session_state["prediction"] = predicted_class
                st.session_state["confidence"] = confidence
                st.session_state["top_indices"] = top_indices.tolist()
                st.session_state["predictions"] = predictions.tolist()

            if "prediction" in st.session_state:

                predicted_class = st.session_state["prediction"]
                confidence = st.session_state["confidence"]

                st.markdown(f"""
                <div class="result-card">
                    <div class="prediction-label">
                        PREDICTED ASL LETTER
                    </div>
                    <div class="prediction-letter">
                        {predicted_class}
                    </div>
                    <div class="prediction-label">
                        {confidence * 100:.2f}% confidence
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("### Confidence level")

                st.progress(
                    max(0.0, min(1.0, confidence))
                )

                st.caption(
                    "Model confidence is not a guarantee "
                    "that the prediction is correct."
                )

                st.markdown("### Top 3 predictions")

                top_indices = st.session_state["top_indices"]
                predictions = st.session_state["predictions"]

                for rank, index in enumerate(top_indices, 1):

                    score = float(predictions[index])

                    st.write(
                        f"**{rank}. {CLASSES[index]}**"
                    )

                    st.progress(
                        max(0.0, min(1.0, score))
                    )

                    st.caption(
                        f"{score * 100:.2f}%"
                    )

# ==========================================
# 8. MODEL INFORMATION PAGE
# ==========================================

elif page == "🧠 Model Information":

    st.markdown("## 🧠 About the Deep Learning Model")

    st.write(
        "This project uses MobileNetV2, a convolutional "
        "neural network architecture, with Transfer Learning "
        "and Fine-Tuning."
    )

    st.markdown("### Model architecture")

    st.markdown("""
    <div class="info-card">
        <h3>MobileNetV2</h3>
        <p>
        A lightweight convolutional neural network
        designed for efficient image recognition.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Techniques used")

    st.write("- Convolutional Neural Networks (CNN)")
    st.write("- Transfer Learning")
    st.write("- Fine-Tuning")
    st.write("- Image preprocessing")
    st.write("- Multi-class classification")

    st.markdown("### Model details")

    st.write(
        f"**Input shape:** {model.input_shape}"
    )

    st.write(
        f"**Output classes:** {len(CLASSES)}"
    )

    st.write(
        f"**Model architecture:** MobileNetV2 Fine-Tuned"
    )

    st.markdown("---")

    st.caption(
        "ASL Vision | Deep Learning Academic Project"
    )
