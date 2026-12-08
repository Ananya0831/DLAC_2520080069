
import time
import cv2
import numpy as np
import pandas as pd
import psutil
from ultralytics import YOLOWorld

# Load model
model = YOLOWorld("models/yolov8s-worldv2.pt")

# Configure classes
model.set_classes([
    "car", "bus", "truck", "motorcycle",
    "bicycle", "person", "traffic light"
])

# Generate a test image
image = np.random.randint(
    0, 256, (640, 640, 3), dtype=np.uint8
)

# Warm-up
for _ in range(5):
    model.predict(
        image,
        imgsz=640,
        conf=0.20,
        iou=0.45,
        device="cpu",
        verbose=False
    )

# Measure inference latency
latencies = []

for i in range(50):
    start = time.perf_counter()

    model.predict(
        image,
        imgsz=640,
        conf=0.20,
        iou=0.45,
        device="cpu",
        verbose=False
    )

    end = time.perf_counter()

    latencies.append((end - start) * 1000)

print("\n========== LATENCY RESULTS ==========")
print("Average latency:", round(np.mean(latencies), 2), "ms")
print("Minimum latency:", round(np.min(latencies), 2), "ms")
print("Maximum latency:", round(np.max(latencies), 2), "ms")
print("Median latency:", round(np.median(latencies), 2), "ms")
print("CPU RAM usage:", psutil.Process().memory_info().rss / (1024**2), "MB")

pd.DataFrame({"Latency_ms": latencies}).to_csv(
    "results/latency_results.csv", index=False
)

print("\nResults saved successfully!")
