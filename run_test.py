import glob
import os

from ultralytics import YOLO

from common import find_detection_weights

# Was hardcoded to 'yolo_bird_drone_run7', a run number that only existed on the
# original author's machine, so this script failed on every fresh clone.
model_path = find_detection_weights()

if model_path is None:
    print("Error: no trained detection weights found under runs/detect/")
    print("Run 'python train_detection.py' first.")
    raise SystemExit(1)

print(f"Loading model from: {model_path}")
model = YOLO(model_path)

test_images_dir = os.path.join('object_detection_Dataset', 'test', 'images')
output_dir = 'inference_output'
os.makedirs(output_dir, exist_ok=True)

image_paths = glob.glob(os.path.join(test_images_dir, '*.jpg')) + \
              glob.glob(os.path.join(test_images_dir, '*.png'))

if not image_paths:
    print(f"Error: No images found in {test_images_dir}")
    raise SystemExit(1)

print(f"Found {len(image_paths)} images to process...")

for image_path in image_paths:
    results = model(image_path, verbose=False)

    original_filename = os.path.basename(image_path)
    save_path = os.path.join(output_dir, f"result_{original_filename}")

    results[0].save(filename=save_path)

print(f"--- All {len(image_paths)} test inferences complete! ---")
print(f"Check your '{output_dir}' folder for all the result images.")
