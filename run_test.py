import os
import glob
from ultralytics import YOLO

model_path = os.path.join('runs', 'detect', 'yolo_bird_drone_run7', 'weights', 'best.pt')

if not os.path.exists(model_path):
    print(f"Error: Could not find model at {model_path}")
    print("Please check the 'name=' parameter in your train_detection.py script")
    print("and make sure the 'runs/detect/<name>' folder matches.")
    exit()

print(f"Loading model from: {model_path}")
model = YOLO(model_path)

test_images_dir = os.path.join('object_detection_Dataset', 'test', 'images')
output_dir = 'inference_output'
os.makedirs(output_dir, exist_ok=True)

image_paths = glob.glob(os.path.join(test_images_dir, '*.jpg')) + \
              glob.glob(os.path.join(test_images_dir, '*.png'))

if not image_paths:
    print(f"Error: No images found in {test_images_dir}")
    exit()

print(f"Found {len(image_paths)} images to process...")

for image_path in image_paths:
    results = model(image_path)
    
    original_filename = os.path.basename(image_path)
    save_path = os.path.join(output_dir, f"result_{original_filename}")
    
    results[0].save(filename=save_path)
    
    print(f"Saved prediction for {original_filename} to {save_path}")

print("--- All test inferences complete! ---")
print(f"Check your '{output_dir}' folder for all the result images.")