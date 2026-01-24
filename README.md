# 🐦 AerialObject - Bird vs Drone Detection & Classification

A deep learning project for detecting and classifying aerial objects (birds and drones) using image classification and object detection models. The project features a Streamlit web application for easy inference.

## 📋 Overview

This project provides two approaches to distinguish between birds and drones in aerial imagery:

1. **Image Classification** - Uses a MobileNetV2-based CNN to classify entire images as either "Bird" or "Drone"
2. **Object Detection** - Uses YOLOv8 to detect and localize birds and drones within images

## 🚀 Features

- **Transfer Learning**: Leverages pre-trained MobileNetV2 for efficient classification
- **YOLOv8 Detection**: State-of-the-art object detection for real-time inference
- **Interactive Web App**: Streamlit-based UI for easy image upload and prediction
- **Training Scripts**: Complete pipelines for training both classification and detection models

## 📁 Project Structure

```
AerialObject/
├── app.py                      # Streamlit web application
├── train_classification.py     # Classification model training script
├── train_detection.py          # YOLOv8 detection model training script
├── run_test.py                 # Batch inference on test images
├── requirements.txt            # Python dependencies
├── yolov8n.pt                  # Pre-trained YOLOv8 nano weights
├── best_classification_model.h5 # Trained classification model (after training)
├── classification_dataset/     # Classification dataset (required for training)
│   ├── train/
│   ├── valid/
│   └── test/
├── object_detection_Dataset/   # Detection dataset (required for training)
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
└── runs/                       # Training outputs (generated)
    └── detect/
        └── yolo_bird_drone_run/
```

## 🛠️ Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/prthmmkhija1/AerialObject.git
   cd AerialObject
   ```

2. **Create a virtual environment** (recommended)

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Dataset Structure

### Classification Dataset

Organize your classification dataset as follows:

```
classification_dataset/
├── train/
│   ├── bird/
│   │   └── *.jpg
│   └── drone/
│       └── *.jpg
├── valid/
│   ├── bird/
│   └── drone/
└── test/
    ├── bird/
    └── drone/
```

### Detection Dataset

Organize your detection dataset in YOLO format:

```
object_detection_Dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   └── images/
└── data.yaml
```

## 🏋️ Training

### Train Classification Model

```bash
python train_classification.py
```

This will:

- Load and augment training images (224x224)
- Fine-tune MobileNetV2 with custom classification head
- Save the best model as `best_classification_model.h5`
- Display confusion matrix and training curves

**Hyperparameters:**

- Image size: 224x224
- Batch size: 32
- Learning rate: 0.0001
- Epochs: 25 (with early stopping)

### Train Detection Model

```bash
python train_detection.py
```

This will:

- Train YOLOv8 on your detection dataset
- Save results to `runs/detect/yolo_bird_drone_run/`
- Validate and report mAP metrics

**Hyperparameters:**

- Image size: 640x640
- Batch size: 16
- Epochs: 50

## 🖥️ Running the Web Application

1. **Ensure trained models are available:**
   - `best_classification_model.h5` (classification)
   - `runs/detect/yolo_bird_drone_run7/weights/best.pt` (detection)

2. **Launch the Streamlit app:**

   ```bash
   streamlit run app.py
   ```

3. **Open your browser** at `http://localhost:8501`

4. **Use the app:**
   - Select mode: "Image Classification" or "Object Detection (YOLOv8)"
   - Upload an image (JPG, JPEG, or PNG)
   - View the prediction results

## 🧪 Batch Testing

Run inference on all test images:

```bash
python run_test.py
```

Results will be saved to the `inference_output/` directory.

## 📦 Requirements

- Python 3.8+
- TensorFlow
- Ultralytics (YOLOv8)
- Streamlit
- OpenCV
- scikit-learn
- Matplotlib
- Seaborn

## 🔧 Model Architecture

### Classification Model

- **Base**: MobileNetV2 (pre-trained on ImageNet, frozen)
- **Head**: GlobalAveragePooling2D → Dropout(0.5) → Dense(128, ReLU) → Dense(1, Sigmoid)
- **Loss**: Binary Cross-Entropy
- **Optimizer**: Adam (lr=0.0001)

### Detection Model

- **Architecture**: YOLOv8n (nano variant)
- **Input Size**: 640x640
- **Output**: Bounding boxes with class labels and confidence scores

## 📈 Evaluation Metrics

- **Classification**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- **Detection**: mAP50, mAP50-95

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: Make sure to prepare your own dataset or obtain appropriate datasets for training the models. The trained model files are not included in this repository due to size constraints.
