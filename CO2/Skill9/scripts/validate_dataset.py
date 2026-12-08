
from pathlib import Path
from collections import Counter

DATASET = Path("dataset/road-traffic")

splits = ["train", "valid", "test"]

for split in splits:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    print(f"\n========== {split.upper()} ==========")

    if not image_dir.exists() or not label_dir.exists():
        print("Missing image or label directory!")
        continue

    images = list(image_dir.glob("*"))
    images = [
        p for p in images
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    class_counts = Counter()
    invalid_boxes = 0
    total_boxes = 0

    for label_file in labels:
        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()

                if not parts:
                    continue

                if len(parts) != 5:
                    invalid_boxes += 1
                    continue

                try:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:])

                    if not (0 <= cls < 12):
                        invalid_boxes += 1
                        continue

                    if not (
                        0 <= x <= 1 and
                        0 <= y <= 1 and
                        0 < w <= 1 and
                        0 < h <= 1
                    ):
                        invalid_boxes += 1
                        continue

                    class_counts[cls] += 1
                    total_boxes += 1

                except ValueError:
                    invalid_boxes += 1

    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Orphan labels:", len(orphan_labels))
    print("Valid bounding boxes:", total_boxes)
    print("Invalid annotations:", invalid_boxes)
    print("Class distribution:", dict(sorted(class_counts.items())))
