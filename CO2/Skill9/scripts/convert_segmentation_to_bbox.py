
from pathlib import Path

DATASET = Path("dataset/road-traffic")

splits = ["train", "valid", "test"]

for split in splits:

    label_dir = DATASET / split / "labels"

    converted = 0
    unchanged = 0
    invalid = 0

    for file in label_dir.glob("*.txt"):

        output_lines = []

        with open(file, "r") as f:
            for line in f:

                parts = line.strip().split()

                if len(parts) < 5:
                    invalid += 1
                    continue

                try:
                    class_id = int(parts[0])
                    coords = list(map(float, parts[1:]))

                    if len(coords) == 4:
                        output_lines.append(
                            " ".join(parts)
                        )
                        unchanged += 1
                        continue

                    if len(coords) < 6 or len(coords) % 2 != 0:
                        invalid += 1
                        continue

                    xs = coords[0::2]
                    ys = coords[1::2]

                    if not all(
                        0 <= v <= 1 for v in coords
                    ):
                        invalid += 1
                        continue

                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)

                    x_center = (x_min + x_max) / 2
                    y_center = (y_min + y_max) / 2

                    width = x_max - x_min
                    height = y_max - y_min

                    if width <= 0 or height <= 0:
                        invalid += 1
                        continue

                    bbox = [
                        class_id,
                        x_center,
                        y_center,
                        width,
                        height
                    ]

                    output_lines.append(
                        f"{bbox[0]} " +
                        " ".join(f"{v:.8f}" for v in bbox[1:])
                    )

                    converted += 1

                except ValueError:
                    invalid += 1

        with open(file, "w") as f:
            f.write("\n".join(output_lines))

    print(f"\n{split.upper()}")
    print("Converted polygons:", converted)
    print("Existing boxes:", unchanged)
    print("Invalid rows:", invalid)

print("\nConversion completed!")
