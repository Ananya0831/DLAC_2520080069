
import time
import numpy as np
import pandas as pd
from ultralytics import YOLOWorld

# Load model
model = YOLOWorld("models/yolov8s-worldv2.pt")

model.set_classes([
    "car", "bus", "truck", "motorcycle",
    "bicycle", "person", "traffic light"
])

# Generate synthetic image
image = np.random.randint(
    0, 256, (640, 640, 3), dtype=np.uint8
)

# Warm-up
for _ in range(5):
    model.predict(
        image,
        imgsz=640,
        device="cpu",
        conf=0.20,
        verbose=False
    )

# Measure throughput
num_images = 50

start = time.perf_counter()

for _ in range(num_images):
    model.predict(
        image,
        imgsz=640,
        device="cpu",
        conf=0.20,
        iou=0.45,
        verbose=False
    )

end = time.perf_counter()

total_time = end - start

fps = num_images / total_time
avg_latency = (total_time / num_images) * 1000

print("\n========== THROUGHPUT RESULTS ==========")
print("Images processed:", num_images)
print("Total time:", round(total_time, 3), "seconds")
print("Average latency:", round(avg_latency, 2), "ms")
print("Throughput:", round(fps, 2), "FPS")

pd.DataFrame([{
    "Images": num_images,
    "Total_Time_sec": total_time,
    "Average_Latency_ms": avg_latency,
    "Throughput_FPS": fps
}]).to_csv("results/throughput_results.csv", index=False)

print("\nResults saved successfully!")
