
from ultralytics import YOLOWorld
from pathlib import Path
import numpy as np
import pandas as pd
import time

# ---------------- CONFIGURATION ----------------

DATASET = Path("dataset/road-traffic")
IMAGE_DIR = DATASET / "test" / "images"
LABEL_DIR = DATASET / "test" / "labels"
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = "models/yolov8s-worldv2.pt"
IMAGE_SIZE = 416
CONF_THRESHOLD = 0.20
IOU_THRESHOLD = 0.50

CLASSES = [
    "bicycles", "bridges", "buses", "chimneys",
    "crosswalks", "fire hydrants", "motorcycles",
    "stairs", "taxis", "tractors", "traffic lights",
    "vehicles"
]

# ---------------- LOAD MODEL ----------------

print("Loading YOLO-World...")
model = YOLOWorld(MODEL_PATH)
model.set_classes(CLASSES)

image_paths = []
for ext in ["*.jpg", "*.jpeg", "*.png"]:
    image_paths.extend(IMAGE_DIR.glob(ext))

image_paths = sorted(image_paths)

if not image_paths:
    raise FileNotFoundError("No validation images found.")

print(f"Validation images: {len(image_paths)}")
print("Running CPU inference...")

# Store predictions and ground truths
all_predictions = []
all_ground_truths = []

start_time = time.time()

# ---------------- INFERENCE ----------------

for index, image_path in enumerate(image_paths, start=1):

    results = model.predict(
        source=str(image_path),
        imgsz=IMAGE_SIZE,
        conf=0.001,
        iou=0.45,
        device="cpu",
        verbose=False
    )

    result = results[0]
    image_predictions = []

    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            image_predictions.append({
                "image": image_path.name,
                "class": class_id,
                "confidence": confidence,
                "box": [x1, y1, x2, y2]
            })

    all_predictions.extend(image_predictions)

    # Read ground-truth labels
    label_path = LABEL_DIR / (image_path.stem + ".txt")

    if label_path.exists():
        with open(label_path, "r") as file:
            for line in file:
                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                # Convert normalized YOLO xywh to pixel xyxy
                img_h, img_w = result.orig_shape

                x1 = (x - w / 2) * img_w
                y1 = (y - h / 2) * img_h
                x2 = (x + w / 2) * img_w
                y2 = (y + h / 2) * img_h

                all_ground_truths.append({
                    "image": image_path.name,
                    "class": class_id,
                    "box": [x1, y1, x2, y2]
                })

    if index % 10 == 0 or index == len(image_paths):
        print(f"Processed {index}/{len(image_paths)} images")

elapsed = time.time() - start_time

print("\nInference completed!")
print(f"Total time: {elapsed:.2f} seconds")
print(f"Average latency: {elapsed / len(image_paths) * 1000:.2f} ms")
print(f"Throughput: {len(image_paths) / elapsed:.2f} FPS")

# ---------------- IOU CALCULATION ----------------

def calculate_iou(box1, box2):
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    intersection = max(0, x_right - x_left) * max(0, y_bottom - y_top)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


# ---------------- AP CALCULATION ----------------

def calculate_ap(tp, scores, total_gt):
    if total_gt == 0:
        return None

    if len(scores) == 0:
        return 0.0

    order = np.argsort(-np.array(scores))
    tp = np.array(tp)[order]

    fp = 1 - tp

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    recall = cumulative_tp / total_gt
    precision = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp, 1e-12
    )

    # 101-point interpolated average precision
    recall_points = np.linspace(0, 1, 101)
    interpolated_precision = []

    for r in recall_points:
        eligible = precision[recall >= r]
        interpolated_precision.append(
            np.max(eligible) if len(eligible) else 0
        )

    return float(np.mean(interpolated_precision))


# ---------------- EVALUATION ----------------

iou_thresholds = np.arange(0.50, 0.96, 0.05)
class_results = []

for class_id, class_name in enumerate(CLASSES):

    class_gt = [
        gt for gt in all_ground_truths
        if gt["class"] == class_id
    ]

    class_pred = [
        pred for pred in all_predictions
        if pred["class"] == class_id
    ]

    total_gt = len(class_gt)

    if total_gt == 0:
        continue

    ap_values = []

    for iou_threshold in iou_thresholds:

        matched = set()
        tp = []
        scores = []

        sorted_predictions = sorted(
            class_pred,
            key=lambda x: x["confidence"],
            reverse=True
        )

        for pred in sorted_predictions:
            scores.append(pred["confidence"])

            candidates = [
                (i, gt) for i, gt in enumerate(class_gt)
                if gt["image"] == pred["image"] and i not in matched
            ]

            best_iou = 0
            best_index = None

            for gt_index, gt in candidates:
                iou = calculate_iou(pred["box"], gt["box"])

                if iou > best_iou:
                    best_iou = iou
                    best_index = gt_index

            if best_index is not None and best_iou >= iou_threshold:
                tp.append(1)
                matched.add(best_index)
            else:
                tp.append(0)

        ap = calculate_ap(tp, scores, total_gt)
        ap_values.append(ap)

    # Precision and recall at confidence 0.20 and IoU 0.50
    matched = set()
    tp_count = 0
    fp_count = 0

    selected_predictions = [
        p for p in class_pred
        if p["confidence"] >= CONF_THRESHOLD
    ]

    for pred in sorted(
        selected_predictions,
        key=lambda x: x["confidence"],
        reverse=True
    ):
        candidates = [
            (i, gt) for i, gt in enumerate(class_gt)
            if gt["image"] == pred["image"] and i not in matched
        ]

        best_iou = 0
        best_index = None

        for gt_index, gt in candidates:
            iou = calculate_iou(pred["box"], gt["box"])

            if iou > best_iou:
                best_iou = iou
                best_index = gt_index

        if best_index is not None and best_iou >= IOU_THRESHOLD:
            tp_count += 1
            matched.add(best_index)
        else:
            fp_count += 1

    fn_count = total_gt - tp_count

    precision = tp_count / (tp_count + fp_count) if tp_count + fp_count else 0
    recall = tp_count / total_gt if total_gt else 0

    class_results.append({
        "Class": class_name,
        "Ground Truth": total_gt,
        "Predictions": len(selected_predictions),
        "Precision": precision,
        "Recall": recall,
        "mAP50": ap_values[0],
        "mAP50-95": np.mean(ap_values)
    })

# ---------------- SAVE RESULTS ----------------

df = pd.DataFrame(class_results)
df.to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

print("\n========== VALIDATION RESULTS ==========")
print(df.to_string(index=False))

if not df.empty:
    print("\nOverall macro metrics:")
    print(f"Precision: {df['Precision'].mean():.4f}")
    print(f"Recall: {df['Recall'].mean():.4f}")
    print(f"mAP@50: {df['mAP50'].mean():.4f}")
    print(f"mAP@50-95: {df['mAP50-95'].mean():.4f}")

print("\nSaved: results/validation_metrics.csv")
print("Evaluation completed!")
