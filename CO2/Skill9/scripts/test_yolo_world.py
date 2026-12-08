
from ultralytics import YOLOWorld
from pathlib import Path

# Dataset class names — order must match data.yaml
classes = [
    "bicycles",
    "bridges",
    "buses",
    "chimneys",
    "crosswalks",
    "fire hydrants",
    "motorcycles",
    "stairs",
    "taxis",
    "tractors",
    "traffic lights",
    "vehicles"
]

# Load the existing pretrained model
model = YOLOWorld("models/yolov8s-worldv2.pt")

# Configure the model with our dataset classes
model.set_classes(classes)

print("Model loaded successfully!")
print("\nConfigured classes:")
print(model.names)

# Find one validation image
image_dir = Path("dataset/road-traffic/valid/images")
images = []

for ext in ["*.jpg", "*.jpeg", "*.png"]:
    images.extend(image_dir.glob(ext))

if not images:
    raise FileNotFoundError("No validation images found!")

# Run inference on one image
results = model.predict(
    source=str(images[0]),
    imgsz=416,
    conf=0.20,
    iou=0.45,
    device="cpu",
    verbose=False
)

print("\nTest image:", images[0].name)
print("Detections:", len(results[0].boxes))

for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])
    print(
        f"Class: {classes[class_id]} | "
        f"Confidence: {confidence:.3f}"
    )

# Save annotated prediction
results[0].save(filename="results/test_prediction.jpg")

print("\nPrediction saved to results/test_prediction.jpg")
