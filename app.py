import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
from ultralytics import YOLO

from common import CLASSIFICATION_MODEL_PATH, find_detection_weights, to_rgb

DETECTION_MODEL_PATH = find_detection_weights()


@st.cache_resource
def load_classification_model():
    """Loads the .h5 classification model. Returns (model, error_message)."""
    try:
        return tf.keras.models.load_model(CLASSIFICATION_MODEL_PATH), None
    except Exception as e:
        return None, str(e)


@st.cache_resource
def load_detection_model(path):
    """Loads the .pt YOLOv8 detection model. Returns (model, error_message)."""
    if path is None:
        return None, (
            "No trained detection weights found under runs/detect/. "
            "Run `python train_detection.py` first."
        )
    try:
        return YOLO(path), None
    except Exception as e:
        return None, str(e)


classification_model, classification_error = load_classification_model()
detection_model, detection_error = load_detection_model(DETECTION_MODEL_PATH)


def preprocess_image_classification(image_pil):
    """Preprocesses a PIL image for the classification model.

    Must mirror train_classification.py: MobileNetV2's preprocess_input scales
    to [-1, 1]. Using a different range here than in training would quietly
    degrade every prediction.
    """
    img = to_rgb(image_pil).resize((224, 224))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)


st.set_page_config(layout="wide")

st.sidebar.title("Select Mode")
app_mode = st.sidebar.radio(
    "Choose the model to run:",
    ("Image Classification", "Object Detection (YOLOv8)")
)

if app_mode == "Object Detection (YOLOv8)":
    confidence_threshold = st.sidebar.slider(
        "Detection confidence threshold", 0.05, 0.95, 0.25, 0.05,
        help="Lower catches more objects (higher recall), at the cost of more false positives."
    )

if app_mode == "Image Classification":
    st.title('🐦 or 🤖? Bird vs. Drone Classifier')
else:
    st.title('🐦 or 🤖? Bird vs. Drone Identifier')

st.write("Upload an aerial image to classify it or detect objects within it.")

# Surface a missing/broken model up front rather than rendering an empty column.
active_error = (
    classification_error if app_mode == "Image Classification" else detection_error
)
if active_error:
    st.error(f"This mode is unavailable — {active_error}")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Normalise to RGB immediately: transparent PNGs (RGBA) and grayscale
    # uploads otherwise reach the classifier as 4- or 1-channel arrays.
    image_pil = to_rgb(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image_pil, caption='Your Image', width='stretch')

    with col2:
        if app_mode == "Image Classification" and classification_model is not None:
            st.subheader("Classification Result")
            with st.spinner('Classifying...'):
                processed_image = preprocess_image_classification(image_pil)
                prediction = classification_model.predict(processed_image)

                confidence = float(prediction[0][0])
                if confidence < 0.5:
                    label = 'Bird'
                    score = 1 - confidence
                else:
                    label = 'Drone'
                    score = confidence

                st.success(f"**Prediction:** {label}")
                st.info(f"**Confidence:** {score:.2%}")

        elif app_mode == "Object Detection (YOLOv8)" and detection_model is not None:
            st.subheader("Object Detection Result")
            with st.spinner('Detecting objects...'):
                results = detection_model(image_pil, conf=confidence_threshold)

                result_image_pil = Image.fromarray(results[0].plot()[..., ::-1])  # BGR to RGB

                st.image(result_image_pil, caption='Detection Results', width='stretch')

                boxes = results[0].boxes
                if len(boxes) == 0:
                    st.warning(
                        f"No objects found at confidence ≥ {confidence_threshold:.2f}. "
                        "Try lowering the threshold in the sidebar."
                    )
                else:
                    st.write("Detections Found:")
                    for box in boxes:
                        class_name = detection_model.names[int(box.cls)]
                        conf = float(box.conf)
                        st.write(f"- **{class_name}** (Confidence: {conf:.2%})")
