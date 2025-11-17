import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import io
import os

CLASSIFICATION_MODEL_PATH = 'best_classification_model.h5'
DETECTION_MODEL_PATH = os.path.join('runs', 'detect', 'yolo_bird_drone_run7', 'weights', 'best.pt')

@st.cache_resource
def load_classification_model():
    """Loads the .h5 classification model."""
    try:
        model = tf.keras.models.load_model(CLASSIFICATION_MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading classification model: {e}")
        return None

@st.cache_resource
def load_detection_model():
    """Loads the .pt YOLOv8 detection model."""
    try:
        model = YOLO(DETECTION_MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading detection model: {e}")
        return None

classification_model = load_classification_model()
detection_model = load_detection_model()

def preprocess_image_classification(image_pil):
    """Preprocesses a PIL image for the classification model."""
    img = image_pil.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  
    return img_array

st.set_page_config(layout="wide")

st.sidebar.title("Select Mode")
app_mode = st.sidebar.radio(
    "Choose the model to run:",
    ("Image Classification", "Object Detection (YOLOv8)")
)

if app_mode == "Image Classification":
    st.title('🐦 or 🤖? Bird vs. Drone Classifier')
else:
    st.title('🐦 or 🤖? Bird vs. Drone Identifier')


st.write("Upload an aerial image to classify it or detect objects within it.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_pil = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Image")
        st.image(image_pil, caption='Your Image', use_column_width=True)

    with col2:
        if app_mode == "Image Classification" and classification_model is not None:
            st.subheader("Classification Result")
            with st.spinner('Classifying...'):
                processed_image = preprocess_image_classification(image_pil)
                prediction = classification_model.predict(processed_image)
                
                confidence = prediction[0][0]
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
                
                results = detection_model(image_pil)
                
                result_image_pil = Image.fromarray(results[0].plot()[..., ::-1]) # Convert BGR to RGB
                
                st.image(result_image_pil, caption='Detection Results', use_column_width=True)
                
                st.write("Detections Found:")
                boxes = results[0].boxes
                for box in boxes:
                    class_name = detection_model.names[int(box.cls)]
                    conf = float(box.conf)
                    st.write(f"- **{class_name}** (Confidence: {conf:.2%})")