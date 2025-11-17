import os
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

data_config_path = os.path.join('object_detection_Dataset', 'data.yaml')

print("Starting model training...")
results = model.train(
    data=data_config_path,
    epochs=50, 
    imgsz=640,
    batch=16, 
    name='yolo_bird_drone_run' 
)

print("Training complete.")

print("Validating model...")

best_model_path = results.save_dir / 'weights/best.pt'
model = YOLO(best_model_path)

metrics = model.val() 
print(f"Validation mAP50-95: {metrics.box.map}")
print(f"Validation mAP50: {metrics.box.map50}")

print(f"Training and validation finished. Best model saved to: {best_model_path}")