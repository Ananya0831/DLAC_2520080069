
import cv2
import random
from pathlib import Path

DATASET = Path("dataset/road-traffic")
OUTPUT = Path("results/annotation_samples")

OUTPUT.mkdir(parents=True, exist_ok=True)

names = [
    "bicycles", "bridges", "buses", "chimneys",
    "crosswalks", "fire hydrants", "motorcycles",
    "stairs", "taxis", "tractors", "traffic lights",
    "vehicles"
]

image_dir = DATASET / "valid" / "images"
label_dir = DATASET / "valid" / "labels"

images = list(image_dir.glob("*.jpg"))

selected = random.sample(images, min(5, len(images)))

for image_path in selected:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    label_path = label_dir / (image_path.stem + ".txt")

    if not label_path.exists():
        continue

    with open(label_path, "r") as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])

            x1 = int((x - w / 2) * width)
            y1 = int((y - h / 2) * height)
            x2 = int((x + w / 2) * width)
            y2 = int((y + h / 2) * height)

            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            label = names[class_id]

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image, label, (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 2
            )

    output_path = OUTPUT / image_path.name
    cv2.imwrite(str(output_path), image)

    print("Saved:", output_path)

print("\nVisualisation completed!")
