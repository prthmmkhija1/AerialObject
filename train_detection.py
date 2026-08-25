import os

from ultralytics import YOLO

# data.yaml deliberately has no `path:` key, so Ultralytics resolves the splits
# against the yaml's own directory. Nothing to rewrite at runtime.
DATA = os.path.join('object_detection_Dataset', 'data.yaml')

# The Roboflow export is natively 416x416, so training above that only upscales:
# more compute, no extra detail. Epochs are the lever that actually helps here --
# the first run was still improving when it hit 20.
EPOCHS = int(os.environ.get('YOLO_EPOCHS', 40))
IMGSZ = int(os.environ.get('YOLO_IMGSZ', 416))
BATCH = int(os.environ.get('YOLO_BATCH', 16))
# Ultralytics flagged "slow image access" on the first run; caching decoded
# images (~1.4 GB) removes that. It silently falls back to no cache if RAM is short.
CACHE = os.environ.get('YOLO_CACHE', 'ram')

model = YOLO('yolov8n.pt')

print(f"Starting model training... (epochs={EPOCHS}, imgsz={IMGSZ}, batch={BATCH}, cache={CACHE})")
results = model.train(
    data=DATA,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    cache=CACHE,
    workers=8,
    patience=15,  # stop once val stops improving instead of burning the full 40
    name='yolo_bird_drone_run',
)

print("Training complete.")

# model.train() already validates best.pt on the val split as its final step, so
# re-running model.val() here just repeated ~35s of work and left a stray
# runs/detect/val directory behind. Report the metrics it already produced.
box = getattr(results, 'box', None)
if box is not None:
    print(f"Validation mAP50-95: {box.map}")
    print(f"Validation mAP50: {box.map50}")

print(f"Best model saved to: {results.save_dir / 'weights' / 'best.pt'}")
