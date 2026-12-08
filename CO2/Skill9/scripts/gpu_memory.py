
import time
import psutil
import os
import numpy as np
import pandas as pd
from ultralytics import YOLOWorld

process = psutil.Process(os.getpid())

print("Loading YOLO-World model...")

model = YOLOWorld("models/yolov8s-worldv2.pt")

model.set_classes([
    "car", "bus", "truck", "motorcycle",
    "bicycle", "person", "traffic light"
])

image = np.random.randint(
    0, 256, (640, 640, 3), dtype=np.uint8
)

# Memory before inference
memory_before = process.memory_info().rss / (1024 ** 2)

# Warm-up
for _ in range(5):
    model.predict(
        image,
        imgsz=640,
        device="cpu",
        verbose=False
    )

# Measure inference memory
memory_samples = []

for _ in range(20):
    model.predict(
        image,
        imgsz=640,
        device="cpu",
        verbose=False
    )

    memory = process.memory_info().rss / (1024 ** 2)
    memory_samples.append(memory)

memory_after = process.memory_info().rss / (1024 ** 2)

print("\n========== MEMORY RESULTS ==========")

print("Memory before inference:",
      round(memory_before, 2), "MB")

print("Memory after inference:",
      round(memory_after, 2), "MB")

print("Average process memory:",
      round(np.mean(memory_samples), 2), "MB")

print("Peak sampled process memory:",
      round(max(memory_samples), 2), "MB")

print("Additional memory:",
      round(memory_after - memory_before, 2), "MB")

pd.DataFrame({
    "Memory_MB": memory_samples
}).to_csv("results/memory_results.csv", index=False)

print("\nResults saved successfully!")
