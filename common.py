"""Helpers shared by the Streamlit app and the batch inference script.

Keeping the weight lookup and the image normalisation in one place stops the
app and run_test.py from drifting apart, which is how the stale
`yolo_bird_drone_run7` path survived in run_test.py after the app was fixed.
"""
import glob
import os

from PIL import Image

DETECTION_WEIGHTS_GLOB = os.path.join(
    'runs', 'detect', 'yolo_bird_drone_run*', 'weights', 'best.pt'
)

CLASSIFICATION_MODEL_PATH = 'best_classification_model.h5'


def find_detection_weights():
    """Newest yolo_bird_drone_run* checkpoint, or None when training hasn't run."""
    candidates = glob.glob(DETECTION_WEIGHTS_GLOB)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def to_rgb(image):
    """Force three channels.

    Uploads are commonly RGBA (transparent PNGs, screenshots), grayscale, or
    palette-mode. Those reach the classifier as 4- or 1-channel arrays and blow
    up against its (224, 224, 3) input, so normalise before any inference.
    """
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    return image.convert('RGB')
