import os
import subprocess
import shutil
from pathlib import Path
from ultralytics import YOLO

# 1. Paths
REPO_URL = "https://github.com/wty-yy/Clash-Royale-Dataset.git"
DATASET_DIR = Path("Clash-Royale-Dataset")
WEIGHTS_OUT = Path("models/best.pt")
YOLO_MODEL = "yolov8n.pt"  # Options: yolov8n.pt, yolov8s.pt, etc.

# 2. Clone Dataset (if not already there)
if not DATASET_DIR.exists():
    print("Cloning dataset...")
    subprocess.run(["git", "clone", REPO_URL])

# 3. Ensure output path exists
os.makedirs("models", exist_ok=True)

# 4. Train
print("Starting YOLOv8 training...")
model = YOLO(YOLO_MODEL)
model.train(
    data=DATASET_DIR / "data.yaml",
    epochs=100,
    imgsz=640,
    project="runs",
    name="clash_train",
    exist_ok=True,
)

# 5. Copy final weights to models/
best_weights = Path("runs/detect/clash_train/weights/best.pt")
if best_weights.exists():
    shutil.copy(best_weights, WEIGHTS_OUT)
    print(f"✅ Training complete. Weights copied to: {WEIGHTS_OUT}")
else:
    print("❌ Training failed or best.pt not found.")